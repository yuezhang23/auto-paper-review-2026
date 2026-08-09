"""
Deterministic section splitting for a paper's markdown.

Turns paper markdown into a JSON representation of its **major sections**. The heavy lifting is
the splitter in ``paper_prep.py`` (``_split_major_sections``): it extracts major sections by the
markdown header identifier (``##`` by the converter's convention), with paper-oriented titles
cleaned from the headers and the paper-specific handling of appendix letters, dotted
subsections, ``#``-title front matter and heading-less papers. Each section also carries a
``subheadings`` list — its secondary-layer heading titles — so the section's internal scaffold
is legible at a glance. **No LLM call is made here**, which is why every consumer in the repo
can afford to call it on every paper.

Output shape::

    {"sections": [{"title": "Introduction",
                   "raw": "## 1 INTRODUCTION\\n...",
                   "subheadings": ["1.1 Motivation", "1.2 Contributions"]}, ...]}

:func:`normalize_heading` lives here rather than in ``titlematch`` because it normalizes a
**section heading** ("2 Related Works" → "related works"), not a paper title. ``titlematch``
answers "are these two works the same"; this answers "which section is this".
"""
from __future__ import annotations

import re

from paperlib.paper_prep import _split_major_sections

# Leading section label to strip for matching: "1", "3.2", "A", "A.", "IV" + a separator.
_LEADING_LABEL_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*|[a-z](?:\.\d+)*|[ivxlcdm]+)[.):]?\s+", re.IGNORECASE
)


def extract_sections(paper_md: str) -> dict:
    """Split ``paper_md`` into major sections as a JSON-serializable dict.

    Returns ``{"sections": [{"title", "raw", "subheadings"}, ...]}`` — a deterministic split
    (no LLM). ``subheadings`` lists each section's secondary-layer heading titles (its internal
    scaffold).
    """
    return {"sections": _split_major_sections(paper_md)}


def normalize_heading(title: str) -> str:
    """Lowercase, drop a leading section label ('1', '3.2', 'A.', roman), collapse whitespace —
    so 'A RELATED WORK' / '2 Related Works' compare cleanly."""
    t = (title or "").replace("*", "").replace("`", "").strip().lower()
    t = _LEADING_LABEL_RE.sub("", t, count=1)
    return re.sub(r"\s+", " ", t).strip(" .:-")
