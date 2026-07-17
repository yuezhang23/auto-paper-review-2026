"""
Module 2 — Section Parsing.

Turns the paper markdown (``paper_md`` from Module 1) into a JSON representation of its
**major sections**, so the structure is available early on the pipeline blackboard and as a
cached artifact (stage ``paper_structure``) for any downstream module to consume.

The heavy lifting is the deterministic splitter that lives alongside this module in
``paper_prep.py`` (``_split_major_sections``): it extracts major sections by the markdown header
identifier (``##`` by the DeepSeek-OCR convention), with paper-oriented titles cleaned from the
headers and the paper-specific handling of appendix letters, dotted subsections, ``#``-title
front matter and heading-less papers. No LLM call is made here — the per-section summary machinery
stays in the scorer path (``understanding.section_prep``).

Output shape (``ctx.data["paper_structure"]`` / ``paper_structure.json``)::

    {"sections": [{"title": "Introduction", "raw": "## 1 INTRODUCTION\\n..."}, ...]}
"""
from __future__ import annotations

import re

from review_pipeline.modules.base import PipelineContext, PipelineModule
from review_pipeline.modules.sections.paper_prep import _split_major_sections


def extract_sections(paper_md: str) -> dict:
    """Split ``paper_md`` into major sections as a JSON-serializable dict.

    Returns ``{"sections": [{"title", "raw"}, ...]}`` — a deterministic split (no LLM),
    reusing the paper-tuned splitter from ``paper_prep``.
    """
    return {"sections": _split_major_sections(paper_md)}


# ── Query-context selection ──────────────────────────────────────────────────
# Feeding a paper's whole text to the literature-search query generator wastes context on
# material that says nothing about the paper's problem / method / benchmarks: the reference
# list and the appendices/supplementary sections. These helpers pick the query-relevant
# sections out of a ``paper_structure`` so Module 3 can ground its queries on the core content.

# Leading section label to strip for matching: "1", "3.2", "A", "A.", "IV" + a separator.
_LEADING_LABEL_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*|[a-z](?:\.\d+)*|[ivxlcdm]+)[.):]?\s+", re.IGNORECASE
)
# Sections dropped even when they sit before References (they carry no query signal).
_QUERY_DENY_SUBSTRINGS = (
    "acknowledg", "broader impact", "ethics", "impact statement",
    "reproducibility statement", "checklist",
)


def _normalize_title(title: str) -> str:
    """Lowercase, drop a leading section label ('1', '3.2', 'A.', roman), collapse whitespace —
    so 'A RELATED WORK' / '2 Related Works' compare cleanly."""
    t = (title or "").replace("*", "").replace("`", "").strip().lower()
    t = _LEADING_LABEL_RE.sub("", t, count=1)
    return re.sub(r"\s+", " ", t).strip(" .:-")


def select_query_sections(paper_structure: dict | None) -> tuple[list[dict], list[str]]:
    """Split a ``paper_structure`` into (kept, dropped_titles) for query generation.

    Keeps the sections that inform "find related work" (problem, method, related work,
    benchmarks) and drops the rest: everything from the References section onward (the reference
    list and all appendices — including lettered ones a title-keyword filter would miss), plus a
    small deny-list (acknowledgments / ethics / broader-impact / reproducibility / checklist).
    """
    sections = (paper_structure or {}).get("sections", []) or []
    # Truncate at the first References/Bibliography section — drop it and everything after.
    cut = len(sections)
    for i, sec in enumerate(sections):
        norm = _normalize_title(sec.get("title", ""))
        if norm.startswith("reference") or norm.startswith("bibliograph"):
            cut = i
            break
    kept: list[dict] = []
    dropped: list[str] = [s.get("title", "") for s in sections[cut:]]
    for sec in sections[:cut]:
        norm = _normalize_title(sec.get("title", ""))
        if any(bad in norm for bad in _QUERY_DENY_SUBSTRINGS):
            dropped.append(sec.get("title", ""))
        else:
            kept.append(sec)
    return kept, dropped


def build_query_context(paper_structure: dict | None, fallback_md: str | None = None) -> str:
    """Assemble the focused query context from ``paper_structure``'s query-relevant sections.

    Joins the kept sections' ``raw`` (which already includes their ``##`` headers). Falls back to
    ``fallback_md`` (the full paper markdown) when there is no usable structure or the kept text is
    trivially short — keeping behavior backward-compatible for heading-less papers.
    """
    kept, _ = select_query_sections(paper_structure)
    context = "\n\n".join(s.get("raw", "") for s in kept).strip()
    if len(context) < 200:  # nothing meaningful kept — use the full text
        return (fallback_md or context).strip()
    return context


class SectionParseModule(PipelineModule):
    name = "Module 2 · Section Parsing"

    def run(self, ctx: PipelineContext) -> None:
        paper_md = ctx.data["paper_md"]
        self._banner("parsing markdown into major sections")
        structure = self.stage(
            ctx,
            "paper_structure",
            lambda: extract_sections(paper_md),
            label="Module 2 · sections",
        )
        print(f"  [Module 2] {len(structure.get('sections', []))} major sections")
        ctx.data["paper_structure"] = structure
