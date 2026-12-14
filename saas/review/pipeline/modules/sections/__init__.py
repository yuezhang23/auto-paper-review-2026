"""Module 2 — Section Parsing (package).

The query-relevant-section helper ``select_query_sections`` moved to
``saas.review.pipeline.modules.literature.query_design`` — Module 3 owns query grounding.
"""
from saas.review.pipeline.modules.sections.sections import (
    SectionParseModule,
    extract_sections,
)

__all__ = [
    "SectionParseModule",
    "extract_sections",
]
