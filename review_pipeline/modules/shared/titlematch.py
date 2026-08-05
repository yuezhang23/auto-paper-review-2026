"""Comparing titles across OCR noise — the primitives, with no opinion about what they mean.

Deliberately **not** part of :mod:`review_pipeline.modules.shared.textmatch`. That module
answers "was this span copied out of that document", carries an offset index map, and is tuned
for quote verification in the Stage 9b ledger. This one answers "are these two titles the same
work" and returns a ratio. Same word — matching — but different questions, different failure
modes, and a single module trying to be both would need two thresholds and two normalizers.

Everything here is deterministic and free: no API calls, no model, no state. It exists as
shared code because three callers need byte-identical answers — Module 3 excludes a
self-retrieval with it, ``eval/retrieval_overlap`` reports the same self-retrieval with it, and
:mod:`review_pipeline.modules.literature.citation_match` decides whether a retrieved paper is
already cited. When those three disagree, the eval reports hits the pipeline believes it
removed, which is worse than either behaviour on its own.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

#: A title shorter than this (after :func:`alnum`) is not compared by coverage — below roughly
#: this length the matching-block heuristic starts finding spurious overlap between unrelated
#: titles, because short strings share common letter runs.
MIN_COMPARABLE_CHARS = 15

#: Coverage at or above this counts as the same work. 0.90 is the value
#: ``eval/retrieval_overlap`` has always used for its title match and self-detection.
SAME_TITLE_RATIO = 0.90


def alnum(s: str) -> str:
    """Collapse to lowercase alphanumerics.

    Uniformly absorbs OCR hyphenation (``learning- based``), spacing and punctuation, so a title
    printed in a reference entry compares cleanly against the same title from an API. Dropping
    word boundaries is the point: it is what makes ``Long-Context`` and ``long context`` equal.
    """
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def deocr(s: str) -> str:
    """Lowercase and repair OCR word-break hyphenation, **keeping** word boundaries.

    The counterpart to :func:`alnum` for the cases that need to match on whole words — author
    surnames, ``et al`` — where collapsing spaces would let a surname match inside a longer word.
    """
    return re.sub(r"\s+", " ", (s or "").replace("- ", "").lower())


def coverage(needle: str, haystack: str) -> float:
    """Fraction of ``needle`` covered by matching blocks against ``haystack``.

    1.0 on containment, degrading gracefully with small OCR errors, and robust to the author and
    venue text surrounding a title inside a reference entry — which is why this is a coverage
    ratio rather than a similarity ratio. ``SequenceMatcher.ratio()`` would punish a title for
    the reference entry being long, which is exactly the normal case.

    Both arguments are expected to be :func:`alnum`-normalized already; this does not normalize,
    so callers can normalize once and compare against many.
    """
    if not needle:
        return 0.0
    sm = SequenceMatcher(None, needle, haystack, autojunk=False)
    return sum(b.size for b in sm.get_matching_blocks()) / len(needle)


def same_title(a: str, b: str, *, ratio: float = SAME_TITLE_RATIO) -> bool:
    """Do these two raw titles name the same work?

    Symmetric by construction: coverage is directional, so the shorter string is always the
    needle. Without that, a truncated search-result title ("Enhancing Zeroth-order Fine-tun…")
    would score near 1.0 against the full title in one direction and far below the threshold in
    the other, and which one you got would depend on argument order.
    """
    x, y = alnum(a), alnum(b)
    if not x or not y:
        return False
    shorter, longer = sorted((x, y), key=len)
    if len(shorter) < MIN_COMPARABLE_CHARS:
        return shorter == longer
    return coverage(shorter, longer) >= ratio


def target_title(paper_md: str) -> str:
    """The paper's own title: the first level-1 heading, else the first non-empty line."""
    match = re.search(r"^#\s+(.+)$", paper_md or "", re.MULTILINE)
    if match:
        return match.group(1).strip()
    for line in (paper_md or "").splitlines():
        if line.strip():
            return line.strip()
    return ""
