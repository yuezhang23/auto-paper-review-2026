"""Locating a quoted span in the text it was supposedly copied from.

Both judges are asked to quote verbatim, and both must be checked — an unverifiable quote
is either a paraphrase (which must not be highlighted) or a formatting artifact (which
should be). Telling those apart is the whole job of this module.

Empirically the artifacts dominate. Models reliably reproduce the *words* while dropping
markdown emphasis, straightening smart quotes, and flattening a bullet list into prose.
Comparing raw strings scores those as failures and throws away real, correctly-matched
evidence. So normalization removes exactly the presentational noise and nothing else:

- Unicode NFKC, smart quotes and dashes folded to ASCII.
- Markdown emphasis and code markers (``*_`~``) dropped.
- Leading list markers (``- ``, ``* ``, ``1. ``) treated as whitespace — but an
  *interior* hyphen is kept, because "n-gram" is a word, not a bullet.
- Whitespace collapsed, case folded.
- **Space after a hyphen dropped.** Our OCR'd markdown is full of ``long- range``,
  ``top- down``, ``spatio- temporal`` — line-break hyphenation the converter did not close
  up. Models silently repair these when they quote, so without this rule a perfectly
  faithful quote of an abstract fails verification. Applied to both sides, so it can only
  ever match text that differs by that one artifact.

Every dropped character is tracked in an index map, so a match found in normalized space
maps back to real offsets in the original text and the renderer highlights the true
characters.
"""
from __future__ import annotations

import difflib
import re
import unicodedata

#: Presentational characters removed before comparison.
_DROP_CHARS = set("*_`~#")

#: Punctuation folded to a canonical ASCII form (1:1, so offsets are unaffected).
#: Single and double quotes fold to the SAME character on purpose: models freely swap
#: "..." for '...' when re-emitting a quoted span, and that is presentation, not content.
_TRANSLATE = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": "'", "”": "'", "„": "'", "‟": "'", '"': "'",
    "–": "-", "—": "-", "−": "-", "‐": "-", "‑": "-",
    " ": " ", "…": ".",
})

_LIST_MARKER_RE = re.compile(r"^[ \t]*(?:[-*•‣▪]|\d+[.)])[ \t]+", re.MULTILINE)

#: Minimum fraction of a quote that must be found for a fuzzy match to count. Below this
#: we treat the quote as a paraphrase and refuse to highlight it.
MATCH_RATIO = 0.90


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """``(normalized_text, index_map)`` where ``index_map[i]`` is the original offset."""
    if not text:
        return "", []

    # NFKC can change length, so normalize per character to keep the mapping exact.
    folded = text.translate(_TRANSLATE)

    # Blank out list markers so a leading bullet does not survive as a stray hyphen,
    # without disturbing offsets (they become spaces, which the collapse below eats).
    spans = [m.span() for m in _LIST_MARKER_RE.finditer(folded)]
    is_marker = bytearray(len(folded))
    for start, end in spans:
        for i in range(start, end):
            is_marker[i] = 1

    out: list[str] = []
    index_map: list[int] = []
    pending_space = False
    for i, ch in enumerate(folded):
        if is_marker[i] or ch.isspace():
            pending_space = bool(out)  # never lead with a space
            continue
        if ch in _DROP_CHARS:
            continue
        nfkc = unicodedata.normalize("NFKC", ch)
        if not nfkc:
            continue
        if pending_space:
            # A space directly after a hyphen is OCR line-break hyphenation, not a word
            # boundary — close it up rather than emitting the space.
            if not (out and out[-1] == "-"):
                out.append(" ")
                index_map.append(i)
            pending_space = False
        for sub in nfkc.lower():
            out.append(sub)
            index_map.append(i)
    return "".join(out), index_map


def normalize(text: str) -> str:
    return normalize_with_map(text)[0]


def locate(span: str, haystack: str, *, ratio: float = MATCH_RATIO) -> tuple[bool, int | None, int | None]:
    """Find ``span`` inside ``haystack``; return ``(found, start, end)`` in original offsets.

    Exact match in normalized space first, then the longest common block as a fallback —
    accepted only when it covers at least ``ratio`` of the quote, which is what keeps a
    paraphrase from being highlighted.
    """
    if not span or not span.strip() or not haystack:
        return False, None, None

    norm_span = normalize(span)
    norm_hay, index_map = normalize_with_map(haystack)
    if not norm_span or not norm_hay:
        return False, None, None

    pos = norm_hay.find(norm_span)
    if pos != -1:
        length = len(norm_span)
    else:
        match = difflib.SequenceMatcher(None, norm_span, norm_hay, autojunk=False)
        block = match.find_longest_match(0, len(norm_span), 0, len(norm_hay))
        if block.size / len(norm_span) < ratio:
            return False, None, None
        pos, length = block.b, block.size

    end_index = min(pos + length, len(index_map)) - 1
    if pos >= len(index_map) or end_index < pos:
        return False, None, None
    return True, index_map[pos], index_map[end_index] + 1


def contains(span: str, haystack: str, *, ratio: float = MATCH_RATIO) -> bool:
    return locate(span, haystack, ratio=ratio)[0]
