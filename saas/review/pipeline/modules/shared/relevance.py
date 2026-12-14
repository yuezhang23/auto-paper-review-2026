"""
Stage 6: Evaluate the relevance of candidate papers to the target paper.

All candidates are evaluated in a single API call to minimize round trips.
"""
from __future__ import annotations

from typing import TypedDict

from saas.review.pipeline.infra import config
from saas.review.pipeline.modules.shared.arxiv_client import PaperMetadata
from saas.review.pipeline.infra.clients import LLMVendor
from saas.review.pipeline.infra.tools import RELEVANCE_TOOL as _RELEVANCE_TOOL
from saas.review.pipeline.modules.shared.utils import call_tool_json

_SYSTEM_PREAMBLE = """\
You are an expert academic paper reviewer. You will be given the full text of a research paper \
(the "target paper") and a list of candidate related papers (title + abstract only). Your task \
is to score each candidate's relevance to the target paper for the purpose of grounding a peer review."""


class RelevanceScore(TypedDict):
    arxiv_id: str
    title: str
    relevance_score: int
    relevance_reason: str
    relationship_type: str


def evaluate_relevance(
    paper_markdown: str,
    candidates: dict[str, PaperMetadata],
    vendor: LLMVendor | None = None,
    top_k: int = None,
    target_metadata: PaperMetadata | None = None,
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
            )
        )

    results.sort(key=lambda x: x["relevance_score"], reverse=True)
    return results[:top_k]
