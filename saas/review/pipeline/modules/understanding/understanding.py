"""
Understanding modules — the two stages that turn retrieved context + the target
paper into the final artifact. They run in sequence 4 → 5:

    3. Literature Search  (upstream)
              │  ranked_papers, arxiv_metadata
              ▼
    4. Related Understanding  (optional)
              │  summaries
              ▼
    5. Target Understanding  (terminal — mode: review | score)
              │
              ▼
       Review Markdown or Score JSON

The module writes its output to ``ctx.data["result"]``; the file-level
persistence (writing the review ``.md`` or appending to the shared scores JSON)
stays in ``main.run_pipeline`` so the batch-safe write lock lives in one place.

The related-work summarization logic (Stages 7 + 8) and the ICLR review
generation (Stage 9a) live directly in this file — neither is used by any other
module. Section prep and dimensional scoring (Stage 9b) stay in ``stages/``:
``scorer`` is shared with ``eval`` and is mutually coupled with ``section_prep``.
"""
from __future__ import annotations

import os
import logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Literal, TypedDict

import requests

from saas.review.pipeline.modules.understanding import section_prep, scorer
from saas.review.pipeline.modules.sections.sections import extract_sections
from paperlib.arxiv_client import PaperMetadata, download
from saas.review.pipeline.modules.shared.relevance import RelevanceScore
from saas.review.pipeline.modules.shared.ocr import convert_pdf_to_markdown
from saas.review.pipeline.modules.shared.utils import call_tool_json, build_related_work_context
from paperlib.clients import LLMVendor
from saas.review.pipeline.infra import config
from saas.review.pipeline.infra.tools import PLAN_TOOL as _PLAN_TOOL, REVIEW_TOOL as _REVIEW_TOOL
from saas.review.pipeline.modules.base import PipelineContext, PipelineModule

logger = logging.getLogger(__name__)


# ══ Stages 7 + 8 — related-work summarization (was stages/summarizer.py) ══════
_SUMMARY_SYSTEM_PREAMBLE = """\
You are an expert academic paper analyst. You will be given the full text of a \
research paper (the "target paper") and are helping to summarize related work \
for a peer review. Summaries should be accurate, concise, and focused on aspects \
that are most relevant to evaluating the target paper.
"""


class SummarizationPlan(TypedDict):
    arxiv_id: str
    method: Literal["abstract_only", "full_text"]
    focus_areas: list[str]


class PaperSummary(TypedDict):
    arxiv_id: str
    title: str
    summary: str


def plan_summarization(
    paper_markdown: str,
    ranked_papers: list[RelevanceScore],
    vendor: LLMVendor,
    max_full_text: int = None,
) -> list[SummarizationPlan]:
    """Decide summarization method for each ranked paper.
    Assigns 'full_text' to the most relevant papers (up to max_full_text)
    and 'abstract_only' to the rest, specifying focus areas for full_text papers.
    """
    max_full_text = max_full_text if max_full_text is not None else config.MAX_FULL_TEXT_PAPERS

    if not ranked_papers:
        return []

    paper_list = "\n".join(
        f"[{i+1}] arxiv_id={p['arxiv_id']} (score={p['relevance_score']}, "
        f"type={p['relationship_type']})\nTitle: {p['title']}\nReason: {p['relevance_reason']}"
        for i, p in enumerate(ranked_papers)
    )

    user_message = (
        f"For each related paper below, decide whether to use 'abstract_only' or 'full_text' "
        f"summarization. Assign 'full_text' to at most {max_full_text} of the most important "
        f"papers (higher relevance score = higher priority). For 'full_text' papers, specify "
        f"2-4 focus areas (e.g. 'training methodology', 'benchmark results', 'architecture').\n\n"
        + paper_list
    )

    plans_data = call_tool_json(
        vendor, _PLAN_TOOL, _SUMMARY_SYSTEM_PREAMBLE + "\n\n" + paper_markdown,
        user_message, max_tokens=2048,
    ).get("plans", [])
    return [SummarizationPlan(**p) for p in plans_data]


def _summarize_abstract_only(
    meta: PaperMetadata,
    paper_markdown: str,
    vendor: LLMVendor,
) -> str:
    prompt = (
        f"Write a concise summary (150-250 words) of the following related paper as it "
        f"relates to the target paper. Focus on the main contribution, methodology, and "
        f"key results.\n\n"
        f"Title: {meta['title']}\n"
        f"Authors: {', '.join(meta['authors'][:5])}\n"
        f"Abstract: {meta['abstract']}"
    )
    response = vendor.chat(
        system=_SUMMARY_SYSTEM_PREAMBLE + "\n\n" + paper_markdown,
        user=prompt,
        max_tokens=512,
        thinking=False,
    )
    return response.choices[0].message.content.strip()


def _summarize_full_text(
    meta: PaperMetadata,
    related_markdown: str,
    focus_areas: list[str],
    paper_markdown: str,
    vendor: LLMVendor,
) -> str:
    focus_str = "\n".join(f"- {area}" for area in focus_areas) if focus_areas else "- overall contribution"
    prompt = (
        f"Write a detailed summary (400-600 words) of the following related paper as it "
        f"relates to the target paper. Focus especially on:\n{focus_str}\n\n"
        f"Title: {meta['title']}\n"
        f"Authors: {', '.join(meta['authors'][:5])}\n\n"
        f"--- FULL PAPER TEXT ---\n{related_markdown[:40000]}"
    )
    response = vendor.chat(
        system=_SUMMARY_SYSTEM_PREAMBLE + "\n\n" + paper_markdown,
        user=prompt,
        max_tokens=1024,
        thinking=False,
    )
    return response.choices[0].message.content.strip()


def _summarize_one(
    plan: SummarizationPlan,
    meta: PaperMetadata,
    paper_markdown: str,
    cache_dir: Path,
    vendor: LLMVendor,
    ocr_engine,
) -> PaperSummary:
    """Summarize a single related paper. Called concurrently from build_all_summaries."""
    arxiv_id = plan["arxiv_id"]
    if plan["method"] == "full_text":
        paper_id = arxiv_id.replace(".", "_")
        # check if we've already done OCR + markdown conversion for this paper to avoid redundant work
        local_mmd_dir = f"related_mds/{paper_id}.mmd"
        mmd_path = cache_dir / f"{paper_id}.mmd" or Path(local_mmd_dir)
        if mmd_path.exists():
            related_md = mmd_path.read_text(encoding="utf-8")
        else:
            pdf_path = download(arxiv_id, cache_dir)
            related_md, _ = convert_pdf_to_markdown(paper_id, pdf_path, cache_dir, ocr_engine=ocr_engine)
        summary_text = _summarize_full_text(meta, related_md, plan["focus_areas"], paper_markdown, vendor)
    else:
        summary_text = _summarize_abstract_only(meta, paper_markdown, vendor)
    return PaperSummary(arxiv_id=arxiv_id, title=meta["title"], summary=summary_text)


def build_all_summaries(
    paper_markdown: str,
    plans: list[SummarizationPlan],
    metadata_map: dict[str, PaperMetadata],
    cache_dir: Path,
    vendor: LLMVendor,
    ocr_engine=None,
    max_workers: int = None,
) -> dict[str, PaperSummary]:
    """Generate summaries for all planned papers in parallel.

    abstract_only summaries (pure API calls) all run concurrently.
    full_text summaries share the same thread pool; OCR inside them is serialized
    by vLLM's own queue so GPU contention is handled automatically.
    max_workers defaults to config.SUMMARY_WORKERS.
    """
    max_workers = max_workers or config.SUMMARY_WORKERS

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    valid_plans = [(plan, metadata_map[plan["arxiv_id"]]) for plan in plans if plan["arxiv_id"] in metadata_map]
    missing = [p["arxiv_id"] for p in plans if p["arxiv_id"] not in metadata_map]
    for arxiv_id in missing:
        logger.warning("No metadata for %s, skipping.", arxiv_id)

    summaries: dict[str, PaperSummary] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_summarize_one, plan, meta, paper_markdown, cache_dir, vendor, ocr_engine): plan["arxiv_id"]
            for plan, meta in valid_plans
        }
        for fut in as_completed(futures):
            arxiv_id = futures[fut]
            try:
                result = fut.result()
                summaries[arxiv_id] = result
                print(f"  Summarized [{next(p['method'] for p, _ in valid_plans if p['arxiv_id'] == arxiv_id)}]: {result['title'][:70]}")
            except Exception as exc:
                logger.warning("Failed to summarize %s: %s", arxiv_id, exc)

    return summaries


# ══ Stage 9a — ICLR-style review generation (was stages/reviewer.py) ══════════
RATING_LABELS = {
    1: "Very Strong Reject: For instance, a paper with incorrect statements, improper (e.g., offensive) language, unaddressed ethical considerations, incorrect results and/or flawed methodology (e.g., training using a test set).",
    2: "Strong Reject: For instance, a paper with major technical flaws, and/or poor evaluation, limited impact, poor reproducibility and mostly unaddressed ethical considerations.",
    3: "reject, not good enough",
    4: "Borderline reject: Technically solid paper where reasons to reject, e.g., limited evaluation, outweigh reasons to accept, e.g., good evaluation. Please use sparingly.",
    5: "marginally below the acceptance threshold",
    6: "marginally above the acceptance threshold",
    7: "Accept: Technically solid paper, with high impact on at least one sub-area, or moderate-to-high impact on more than one areas, with good-to-excellent evaluation, resources, reproducibility, and no unaddressed ethical considerations.",
    8: "accept, good paper",
    9: "Very Strong Accept: Technically flawless paper with groundbreaking impact on at least one area of AI/ML and excellent impact on multiple areas of AI/ML, with flawless evaluation, resources, and reproducibility, and no unaddressed ethical considerations.",
    10: "strong accept, should be highlighted at the conference"
}

CONFIDENCE_LABELS = {
    1: "Your assessment is an educated guess. The submission is not in your area or the submission was difficult to understand. Math/other details were not carefully checked.",
    2: "You are willing to defend your assessment, but it is quite likely that you did not understand the central parts of the submission or that you are unfamiliar with some pieces of related work. Math/other details were not carefully checked.",
    3: "You are fairly confident in your assessment. It is possible that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work. Math/other details were not carefully checked.",
    4: "You are confident in your assessment, but not absolutely certain. It is unlikely, but not impossible, that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work.",
    5: "You are absolutely certain about your assessment. You are very familiar with the related work and checked the math/other details carefully."
}


_REVIEW_SYSTEM_PREAMBLE = """\
You are a rigorous and fair academic peer reviewer for a top machine learning conference. \
You have deep expertise in the relevant research area. Your reviews are well-reasoned, \
specific, and constructive — pointing to concrete evidence from the paper rather than \
making vague claims. You assess novelty, technical soundness, experimental rigor, \
clarity, and broader impact.
"""


def _build_scoring_rubric() -> str:
    rating_lines = "\n".join(f"  {k}/10 — {v}" for k, v in RATING_LABELS.items())
    confidence_lines = "\n".join(f"  {k}/5 — {v}" for k, v in CONFIDENCE_LABELS.items())
    return f"""\
ICLR 2026 REVIEW CRITERIA:
- Novelty: Does the paper make a new contribution to the field?
- Technical soundness: Are the methods and proofs correct? Are experiments reproducible?
- Significance: Will this work influence future research or applications?
- Clarity: Is the paper well-written and easy to follow?
- Experimental evaluation: Are baselines fair and sufficient? Are ablations convincing?
- Related work: Is prior work appropriately cited and compared against?

RATING SCALE (choose an integer 1–10):
{rating_lines}

CONFIDENCE SCALE (choose an integer 1–5):
{confidence_lines}
"""


_ICLR_CRITERIA = _build_scoring_rubric()


class ILCRReview(TypedDict):
    summary: str
    strengths: list[str]
    weaknesses: list[str]
    questions: list[str]
    limitations_and_societal_impact: str
    rating: int
    confidence: int
    ethics_flag: bool


def generate_review(
    paper_markdown: str,
    summaries: dict[str, PaperSummary],
    vendor: LLMVendor,
    venue: str = "ICLR",
    year: int = 2026,
) -> tuple[ILCRReview, str]:
    """Generate a structured ICLR review and return (review_dict, markdown_string)."""
    related_work_context = build_related_work_context(summaries)

    system_content = _REVIEW_SYSTEM_PREAMBLE + "\n\n" + _ICLR_CRITERIA + "\n\n" + paper_markdown
    if related_work_context:
        system_content += "\n\n" + related_work_context

    user_message = (
        f"Please write a complete {venue} {year} peer review for the paper above. "
        f"Ground your assessment in the related work summaries provided. "
        f"Be specific and cite concrete evidence from the paper. "
        f"Use the submit_review tool."
    )

    # max_tokens/thinking match paperlib.scoring.scorer's equivalent large-context structured
    # call: on a long compacted paper, thinking left on can burn the whole token budget on
    # reasoning and return no tool call at all (observed on research/data/samples/6.md, a
    # ~70KB paper — the model returned empty content 3/3 attempts at the old max_tokens=4096
    # with thinking on, failing outright rather than slowly).
    review_dict: ILCRReview = call_tool_json(
        vendor, _REVIEW_TOOL, system_content, user_message, max_tokens=8192, thinking=False,
    )
    return review_dict, format_review_markdown(review_dict, venue=venue, year=year)


def format_review_markdown(
    review: ILCRReview,
    venue: str = "ICLR",
    year: int = 2026,
) -> str:
    rating = review["rating"]
    confidence = review["confidence"]
    ethics = "Yes — flagged for ethics committee review" if review["ethics_flag"] else "No"

    strengths = "\n".join(f"- {s}" for s in review["strengths"])
    weaknesses = "\n".join(f"- {w}" for w in review["weaknesses"])
    questions = "\n".join(f"{i+1}. {q}" for i, q in enumerate(review["questions"]))

    return f"""\
# {venue} {year} Paper Review

## Summary
{review['summary']}

## Strengths
{strengths}

## Weaknesses
{weaknesses}

## Questions for Authors
{questions}

## Limitations and Societal Impact
{review['limitations_and_societal_impact']}

## Rating
**{rating}/10 — {RATING_LABELS.get(rating, '')}**

## Confidence
**{confidence}/5** — {CONFIDENCE_LABELS.get(confidence, '')}

## Ethics Review Flag
{ethics}
"""


# ── Module 4 ─────────────────────────────────────────────────────────────────
class RelatedUnderstandingModule(PipelineModule):
    name = "Module 4 · Related Paper Understanding (optional)"

    def run(self, ctx: PipelineContext) -> None:
        paper_md = ctx.data["paper_md"]
        ranked = ctx.data["ranked_papers"]
        metadata_map = ctx.data["arxiv_metadata"]

        # Stage 7 — summarization plan
        self._banner("planning summarization strategy")
        max_ft = 0 if ctx.skip_ocr_related else config.MAX_FULL_TEXT_PAPERS
        plans = self.stage(
            ctx, "summarization_plan",
            lambda: plan_summarization(
                paper_md, ranked or [], vendor=ctx.vendor("plan"), max_full_text=max_ft
            ),
            label="Stage 7 · plan",
        )
        n_full = sum(1 for p in plans if p["method"] == "full_text")
        print(f"  {n_full} full-text, {len(plans) - n_full} abstract-only")

        self._predownload_pdfs(ctx, plans)

        # Stage 8 — summaries
        print("\n[Stage 8] generating related-work summaries")
        summaries = self.stage(
            ctx, "summaries",
            lambda: build_all_summaries(
                paper_md, plans or [], metadata_map or {}, cache_dir=ctx.cache.dir / "related",
                vendor=ctx.vendor("summary"), ocr_engine=ctx.ocr_engine,
            ),
            label="Stage 8 · summaries",
        )
        print(f"  summarized {len(summaries)} papers")

        ctx.data["summaries"] = summaries

    @staticmethod
    def _predownload_pdfs(ctx: PipelineContext, plans: list) -> None:
        """Ensure a local PDF exists for each ranked paper (used for full-text
        summaries / OCR). Mirrors the old inline loop in ``run_pipeline``."""
        rank_pad = max(2, len(str(len(plans))))
        for rank, plan in enumerate(plans, 1):
            arxiv_id = plan["arxiv_id"]
            pid = arxiv_id.replace(".", "_")
            filename = f"r{rank:0{rank_pad}d}_{pid}.pdf"
            local_dir = f"related_pdfs/{ctx.paper_id}/{filename}"
            if not Path(local_dir).exists():
                pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
                print(f"  Downloading rank-{rank} PDF for {arxiv_id}...")
                response = requests.get(pdf_url)
                os.makedirs(os.path.dirname(local_dir), exist_ok=True)
                with open(local_dir, "wb") as f:
                    f.write(response.content)


# ── Module 5 (terminal) ──────────────────────────────────────────────────────
class TargetUnderstandingModule(PipelineModule):
    name = "Module 5 · Target Paper Understanding"

    def run(self, ctx: PipelineContext) -> None:
        if ctx.score_dimensions:
            self._run_score(ctx)
        else:
            self._run_review(ctx)

    def _run_review(self, ctx: PipelineContext) -> None:
        self._banner(f"review mode — generating {ctx.venue} 2026 review")
        output_md = self.stage(
            ctx, "review",
            lambda: generate_review(
                ctx.data["paper_md"], ctx.data.get("summaries", {}),
                vendor=ctx.vendor("review"), venue=ctx.venue, year=2026,
            )[1],
            label="Stage 9a · review",
        )
        print(f"\n[Stage 9a] review generated — {len(output_md.splitlines())} lines")
        ctx.data["result"] = {"mode": "review", "output_md": output_md}

    def _run_score(self, ctx: PipelineContext) -> None:
        # Target-paper note: reuse Module 2's deterministic section split (paper_structure)
        # and compute the per-section × per-dimension reading plan. Caching of the plan lives
        # inside section_prep.prepare_paper_sections (section_selections stage). Section
        # summaries, when a dimension's plan needs one, are produced on demand by the scorer.
        self._banner("score mode — preparing target-paper note (sections + plan)")
        paper_sections = ctx.data.get("paper_structure") or extract_sections(ctx.data["paper_md"])
        paper_sections, selections = section_prep.prepare_paper_sections(
            paper_sections, vendor=ctx.vendor("score"),
            cache=ctx.cache, force_rerun=ctx.force_rerun,
        )
        print(f"  prepared {len(paper_sections.get('sections', []))} sections")

        print("\n[Stage 9b] scoring paper on 7 quality dimensions")
        json_path = Path(ctx.output_path) if ctx.output_path else Path("out/ai_results.json")
        cost_log_path = json_path.with_name("ai_costs.jsonl")
        scores = self.stage(
            ctx, "dimension_scores",
            lambda: scorer.score_paper(
                paper_sections or {}, ctx.data.get("summaries", {}), vendor=ctx.vendor("score"),
                selections=selections, cost_log_path=cost_log_path, paper_id=ctx.cache_key,
            ),
            label="Stage 9b · scores",
        )
        for dim in scorer.DIMENSIONS:
            print(f"  {scorer.DIMENSION_LABELS[dim]}: {scores[dim]['score']}/10")
        ctx.data["result"] = {"mode": "score", "scores": scores}
