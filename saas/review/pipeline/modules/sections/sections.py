"""
Module 2 — Section Parsing.

Turns the paper markdown (``paper_md`` from Module 1) into a JSON representation of its
**major sections**, so the structure is available early on the pipeline blackboard and as a
cached artifact (stage ``paper_structure``) for any downstream module to consume.

The heavy lifting is the deterministic splitter that lives alongside this module in
``paper_prep.py`` (``_split_major_sections``): it extracts major sections by the markdown header
identifier (``##`` by the DeepSeek-OCR convention), with paper-oriented titles cleaned from the
headers and the paper-specific handling of appendix letters, dotted subsections, ``#``-title
front matter and heading-less papers. Each section also carries a ``subheadings`` list — its
secondary-layer heading titles — so the section's internal scaffold is legible at a glance. No
LLM call is made here.

Output shape (``ctx.data["paper_structure"]`` / ``paper_structure.json``)::

    {"sections": [{"title": "Introduction",
                   "raw": "## 1 INTRODUCTION\\n...",
                   "subheadings": ["1.1 Motivation", "1.2 Contributions"]}, ...]}
"""
from __future__ import annotations

import re

from saas.review.pipeline.modules.base import PipelineContext, PipelineModule
from saas.review.pipeline.modules.sections.paper_prep import _split_major_sections


def extract_sections(paper_md: str) -> dict:
    """Split ``paper_md`` into major sections as a JSON-serializable dict.

    Returns ``{"sections": [{"title", "raw", "subheadings"}, ...]}`` — a deterministic split
    (no LLM), reusing the paper-tuned splitter from ``paper_prep``. ``subheadings`` lists each
    section's secondary-layer heading titles (its internal scaffold).
    """
    return {"sections": _split_major_sections(paper_md)}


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
