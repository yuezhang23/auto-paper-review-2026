"""
Stage 2 (Module 2): Classify the target paper.

Given the paper markdown, produce a compact structured classification —
research area, core problem, main method, contribution type, and keywords —
via the OpenAI-compatible ``LLMVendor`` with function calling. The result is
used downstream to focus literature-search query generation.

This module is deliberately thin (one LLM call, structured output) and mirrors
the shape of the other stage modules (``query_gen``, ``relevance``, …).
"""
from __future__ import annotations

from typing import TypedDict

from review_pipeline.infra.clients import LLMVendor
from review_pipeline.infra.tools import CLASSIFY_TOOL as _CLASSIFY_TOOL
from review_pipeline.stages.utils import call_tool_json

_SYSTEM_PREAMBLE = """\
You are an expert academic paper analyst. You will be given the full text of a
research paper (converted from PDF to Markdown). Classify the paper concisely so
that a downstream literature search can be focused. Base every field strictly on
the paper's own content; do not speculate beyond what is written.
"""


class PaperClassification(TypedDict):
    primary_area: str
    problem: str
    method: str
    paper_type: str
    keywords: list[str]


def classify_paper(
    paper_markdown: str,
    vendor: LLMVendor | None = None,
) -> PaperClassification:
    """Classify the paper's area, problem, method, type, and keywords.

    Returns a :class:`PaperClassification` dict. Defaults the vendor to the
    ``classification`` stage (falling back to the pipeline default vendor).
    """
    vendor = vendor or LLMVendor.for_stage("classification")

    user_message = (
        "Classify the paper above. Identify its primary research area, the core "
        "problem it tackles, the main method it proposes, its contribution type, "
        "and 5-10 salient technical keywords."
    )

    data = call_tool_json(
        vendor, _CLASSIFY_TOOL, _SYSTEM_PREAMBLE + "\n\n" + paper_markdown,
        user_message, max_tokens=512,
    )
    return {
        "primary_area": data.get("primary_area", ""),
        "problem": data.get("problem", ""),
        "method": data.get("method", ""),
        "paper_type": data.get("paper_type", ""),
        "keywords": data.get("keywords", []),
    }


def classification_summary(classification: PaperClassification | None) -> str:
    """Render a classification as a short prose blurb for prompt context.

    Returns an empty string for a falsy/missing classification so callers can
    unconditionally concatenate it.
    """
    if not classification:
        return ""
    kws = ", ".join(classification.get("keywords", []) or [])
    lines = [
        "Editor's classification of this paper:",
        f"- Research area: {classification.get('primary_area', '')}",
        f"- Core problem: {classification.get('problem', '')}",
        f"- Proposed method: {classification.get('method', '')}",
        f"- Contribution type: {classification.get('paper_type', '')}",
    ]
    if kws:
        lines.append(f"- Keywords: {kws}")
    return "\n".join(lines)
