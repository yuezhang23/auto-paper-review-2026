"""
Stage 6: Evaluate the relevance of candidate papers to the target paper.

All candidates are evaluated in a single API call to minimize round trips.
"""
from __future__ import annotations

from typing import NotRequired, Sequence, TypedDict

from review_pipeline.infra import config
from review_pipeline.modules.shared.arxiv_client import PaperMetadata
from review_pipeline.infra.clients import LLMVendor
from review_pipeline.infra.tools import RELEVANCE_TOOL as _RELEVANCE_TOOL
from review_pipeline.modules.shared.utils import call_tool_json

_SYSTEM_PREAMBLE = """\
You are an expert academic paper reviewer. You will be given the full text of a research paper \
(the "target paper") and a list of candidate related papers (title + abstract only). Your task \
is to score each candidate's relevance to the target paper for the purpose of grounding a peer review."""


class RelevanceScore(TypedDict):
    """One ranked candidate.

    The first five keys are the model's judgement. The rest are **facts carried forward** from
    the ``PaperMetadata`` this function already holds — they used to be dropped here, and
    everything downstream then had to re-fetch them or do without.

    Dropping ``published`` in particular was not cosmetic: it is what
    ``p01_e2_novelty_gate.evidence._published_after`` filters on, so the novelty gate's date
    filter has been a **no-op on every retrieved candidate** since it was written, and
    ``mark_baselines`` — which matches against title *and abstract* — has only ever seen the
    title. They are ``NotRequired`` so that ``ranked_papers.json`` files cached before this
    change still satisfy the type.
    """
    arxiv_id: str
    title: str
    relevance_score: int
    relevance_reason: str
    relationship_type: str
    published: NotRequired[str]
    abstract: NotRequired[str]
    source: NotRequired[str]          # "cited" | "tavily" | "" when unknown


def evaluate_relevance(
    paper_markdown: str,
    candidates: dict[str, PaperMetadata],
    vendor: LLMVendor | None = None,
    top_k: int = None,
    target_metadata: PaperMetadata | None = None,
    cited_ids: Sequence[str] | None = None,
) -> list[RelevanceScore]:
    """Score each candidate paper and return the top_k most relevant.

    Uses a single API call with all candidates in one user message.
    Returns list sorted by relevance_score descending.

    ``target_metadata`` (optional): the target paper's fetched metadata. When
    provided, an authoritative title/abstract block is prepended to the system
    prompt and scoring is steered to weight methodological similarity to the
    target's approach.
    """
    top_k = top_k or config.TOP_K_PAPERS
    vendor = vendor or LLMVendor.for_stage("relevance")

    if not candidates:
        return []

    system_prompt = _SYSTEM_PREAMBLE
    scoring_hint = ""
    if target_metadata:
        meta_block_parts = []
        if target_metadata.get("title"):
            meta_block_parts.append(f"Title: {target_metadata['title']}")
        if target_metadata.get("abstract"):
            meta_block_parts.append(f"Abstract: {target_metadata['abstract']}")
        if meta_block_parts:
            system_prompt += (
                "\n\n=== TARGET PAPER METADATA (authoritative) ===\n"
                + "\n".join(meta_block_parts)
            )
        scoring_hint = (
            "Weight methodological similarity heavily: a candidate that uses the same or a "
            "closely related core method/approach as the target paper is more relevant than "
            "one that merely shares the topic. "
        )

    candidate_lines = []
    for i, (arxiv_id, meta) in enumerate(candidates.items(), 1):
        authors_str = ", ".join(meta["authors"][:3])
        if len(meta["authors"]) > 3:
            authors_str += " et al."
        candidate_lines.append(
            f"[{i}] arxiv_id={arxiv_id}\n"
            f"Title: {meta['title']}\n"
            f"Authors: {authors_str} ({meta['published']})\n"
            f"Abstract: {meta['abstract']}\n"
        )

    user_message = (
        "Score each of the following candidate papers for relevance to the target paper "
        "above. " + scoring_hint + "Use the submit_relevance_scores tool.\n\n"
        + "\n".join(candidate_lines)
    )

    # All candidates are scored in one call, so the output grows with the number
    # of candidates (~120 tokens each). Use the model's max so a full search
    # yield (~50-60 papers) doesn't truncate the tool-call JSON mid-string.
    raw_scores: list[dict] = call_tool_json(
        vendor, _RELEVANCE_TOOL, system_prompt + "\n\n" + paper_markdown,
        user_message, max_tokens=8192,
    ).get("scores", [])

    cited = set(cited_ids or ())
    results: list[RelevanceScore] = []
    for s in raw_scores:
        arxiv_id = s["arxiv_id"]
        meta = candidates.get(arxiv_id, {})
        results.append(
            RelevanceScore(
                arxiv_id=arxiv_id,
                title=meta.get("title", ""),
                relevance_score=s["relevance_score"],
                relevance_reason=s["relevance_reason"],
                relationship_type=s["relationship_type"],
                # Carried forward, not re-derived — ``meta`` is right here.
                published=meta.get("published", ""),
                abstract=meta.get("abstract", ""),
                source=("cited" if arxiv_id in cited else "tavily") if cited else "",
            )
        )

    results.sort(key=lambda x: x["relevance_score"], reverse=True)
    return results[:top_k]
