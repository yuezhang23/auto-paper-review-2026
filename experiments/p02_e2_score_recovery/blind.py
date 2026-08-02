"""Removing every number from a review, so a judge cannot copy the answer.

Blinding has to be thorough and it has to be *lossless in meaning*. Deleting a digit outright
turns "outperforms by 3.2 points" into "outperforms by points", which reads as a truncation
artifact and invites the judge to distrust the text. Every numeric span is therefore replaced
by a typed placeholder that preserves the sentence's shape while carrying no magnitude.

The one thing that must not survive is the review's own scorecard — the ``Rating:`` and
``Confidence:`` lines and any per-dimension score list. Those are removed as whole lines
rather than masked, because a masked ``Rating: [NUM]`` still tells the judge a rating existed
at that position and biases where it looks.
"""
from __future__ import annotations

import re

#: Lines that state a score directly. Dropped whole, not masked.
_SCORE_LINE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*)?"
    r"(rating|confidence|soundness|presentation|contribution|score|overall)"
    r"(?:\*\*)?\s*[:=]\s*.*$",
    re.IGNORECASE,
)

#: Number words ("rates it a seven") are left alone deliberately. They are vanishingly rare
#: in generated reviews, and a substitution list long enough to catch them would also mangle
#: ordinary prose — "the second baseline", "three of the five datasets". The leak check below
#: is digit-based for the same reason: it must not fire on text a reader would call unnumbered.
_PERCENT = re.compile(r"\b\d+(?:\.\d+)?\s*%")
_SECTION = re.compile(r"\b((?:section|sec\.|table|tab\.|figure|fig\.|eq\.|equation|appendix)\s*)"
                      r"[A-Za-z]?\.?\d+(?:\.\d+)*", re.IGNORECASE)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")


def strip_numbers(text: str) -> str:
    """Replace every numeric span with a typed placeholder and drop scorecard lines."""
    kept = [ln for ln in (text or "").splitlines() if not _SCORE_LINE.match(ln)]
    out = "\n".join(kept)
    # Order matters: the more specific patterns claim their digits before the generic one.
    out = _PERCENT.sub("[PCT]", out)
    out = _SECTION.sub(r"\1[REF]", out)
    out = _YEAR.sub("[YEAR]", out)
    out = _NUMBER.sub("[NUM]", out)
    return out


def blind_review(review: dict) -> str:
    """A review rendered for the blind judge: prose only, no numbers, no scorecard."""
    parts: list[tuple[str, object]] = [
        ("Summary", review.get("summary") or ""),
        ("Strengths", review.get("strengths") or []),
        ("Weaknesses", review.get("weaknesses") or []),
        ("Questions", review.get("questions") or []),
        ("Limitations and societal impact", review.get("limitations_and_societal_impact") or ""),
    ]
    blocks = []
    for heading, body in parts:
        if isinstance(body, list):
            if not body:
                continue
            rendered = "\n".join(f"- {item}" for item in body)
        else:
            if not str(body).strip():
                continue
            rendered = str(body)
        blocks.append(f"## {heading}\n{rendered}")
    return strip_numbers("\n\n".join(blocks))


def leaks_a_number(text: str) -> bool:
    """Did any digit survive blinding? Checked before every judge call.

    A leak is a silent invalidation of the whole measure — the judge would be copying rather
    than inferring — so this is enforced at the call site rather than trusted.
    """
    return bool(re.search(r"\d", text or ""))
