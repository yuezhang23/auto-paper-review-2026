"""
Paper preparation stage — split a paper's markdown into MAJOR sections and expose each
section's internal scaffold (its secondary-layer headings).

``_split_major_sections`` is the deterministic splitter behind **the section splitter** — it is called by
``sections.extract_sections`` to build the cached ``paper_structure`` stage, a JSON object of
the form::

    {"sections": [{"title": str, "raw": str, "subheadings": [str, ...]}, ...]}

That same ``paper_structure`` is reused downstream as the scorer's ``paper_sections`` (dimension scoring),
where ``scorer.section_control`` decides — per section, per dimension — whether each dimension
agent sees the section's raw text, an on-demand summary of it, or nothing. ``subheadings`` lists
the section's secondary-layer heading titles (subsections and folded appendix blocks) so the
section's outline is legible without reading its full text.

The split is fully deterministic Python — no LLM call is made in this stage.

This project's markdown follows a fixed convention: the paper **title**
is the single level-1 heading (``#``) and **major section** names are level-2 headings
(``##``). So splitting happens at ``##`` boundaries — the ``#`` title and everything before
the first ``##`` become "Front Matter". Two wrinkles in converter output are handled: appendix
subsections are sometimes emitted at ``##`` too (``## B.1``, ``## C.2``, ``## D.1``) and inline
blocks occasionally are (``## Algorithm 1``, ``## QA Example``). Both are folded into their
parent via a dotted-number guard + an enumerator/keyword check, so the granularity matches the
canonical rows in ``selection_strategy.md`` — a typical paper yields ~10-20 sections, not one
per heading.
"""

from __future__ import annotations

import re

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
# Leading "1", "4", "A", "B" … but NOT dotted ("3.1") nor multi-letter run ("Algorithm").
_TOP_TOKEN_RE = re.compile(r"^(?:\d+|[A-Z])\b(?!\.)")
# Subsection numbering: "3.1", "B.4.3", "C.2", "D.1", "E.1.2" — always a subsection, never
# a major section, even when emitted at ## by the converter, or when its text contains a major keyword.
_SUB_NUMBER_RE = re.compile(r"^(?:\d+|[A-Za-z])\.\d")
# Markdown level at which major sections live by project convention (## = title's children).
_MAJOR_HEADING_LEVEL = 2
# Known major-section names (matched against the cleaned, lowercased heading text).
_MAJOR_KEYWORDS = (
    "abstract", "introduction", "related work", "prior work", "background",
    "preliminaries", "method", "approach", "methodology", "experiment", "result",
    "ablation", "discussion", "analysis", "limitation", "conclusion", "references",
    "bibliography", "acknowledg", "appendix", "broader impact", "ethic",
)

_PAGE_NUM_TAIL_RE = re.compile(r"\s+\d{1,3}\s*$")  # strip trailing TOC page numbers


def _clean_title(text: str) -> str:
    """Strip markdown emphasis and trailing TOC page numbers from a heading title."""
    t = text.replace("*", "").replace("`", "").strip()
    t = _PAGE_NUM_TAIL_RE.sub("", t).strip()
    return t


def _is_major_heading(level: int, title: str, major_level: int) -> bool:
    """A heading at the major level (## by convention; the # title is excluded) that is a real
    section: not a dotted subsection (3.1, B.2.1) and either enumerated (1, A, B…) or named by
    a known major keyword. Other levels and one-off ## blocks (Algorithm N, QA Example) fold in.
    """
    if level != major_level:
        return False
    if _SUB_NUMBER_RE.match(title):
        return False
    if _TOP_TOKEN_RE.match(title):
        return True
    low = title.lower()
    return any(kw in low for kw in _MAJOR_KEYWORDS)


def _section_subheadings(raw: str) -> list[str]:
    """List a major section's secondary-layer heading titles — every heading line in ``raw``
    after the section's own leading heading. This surfaces the section's internal scaffold
    (numbered subsections like ``### 3.1``, plus folded appendix blocks such as ``## B.1``)
    so its outline is legible without reading the full text. Order is preserved."""
    titles: list[str] = []
    seen_own = False
    for ln in raw.splitlines():
        m = _HEADING_RE.match(ln)
        if not m:
            continue
        if not seen_own:  # the section's own major heading (or the # title in Front Matter)
            seen_own = True
            continue
        t = _clean_title(m.group(2))
        if t:
            titles.append(t)
    return titles


def _split_major_sections(paper_md: str) -> list[dict]:
    """Split markdown into major sections [{title, raw, subheadings}], folding subsections
    into parents while recording their headings as the parent's ``subheadings`` scaffold.

    Major sections are level-2 (``##``) headings per the project convention — the ``#`` title
    and anything before the first major section become "Front Matter". Falls back to level-1 for
    documents that contain no ``##`` headings; a paper with no headings becomes "Full Paper".
    """
    lines = paper_md.splitlines(keepends=True)

    # Honor the ## convention when present; gracefully handle docs that only use #.
    levels = {len(m.group(1)) for ln in lines if (m := _HEADING_RE.match(ln))}
    major_level = _MAJOR_HEADING_LEVEL if _MAJOR_HEADING_LEVEL in levels else (min(levels) if levels else _MAJOR_HEADING_LEVEL)

    sections: list[dict] = []
    cur_title: str | None = None
    cur_buf: list[str] = []

    def flush():
        if cur_buf:
            title = cur_title if cur_title is not None else "Front Matter"
            raw = "".join(cur_buf).strip()
            if raw:
                sections.append({
                    "title": title,
                    "raw": raw,
                    "subheadings": _section_subheadings(raw),
                })

    for line in lines:
        m = _HEADING_RE.match(line)
        if m:
            title = _clean_title(m.group(2))
            if title and _is_major_heading(len(m.group(1)), title, major_level):
                flush()
                cur_title = title
                cur_buf = [line]
                continue
        cur_buf.append(line)
    flush()

    if not sections:
        return [{"title": "Full Paper", "raw": paper_md.strip(), "subheadings": []}]
    return sections


