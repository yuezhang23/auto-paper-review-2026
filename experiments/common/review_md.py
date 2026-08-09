"""Parse a review back out of its rendered markdown.

Review-generating arms cached only the rendered markdown, never the structured dict, so the
only way back to fields is to parse the fixed ``## Summary`` / ``## Strengths`` / … skeleton
they emit. The generator that wrote them is gone; this parser stays because the **artifacts**
remain — ``experiments/results/`` holds review markdown that the dashboard still renders, and
a reader of an old result should not need a deleted module to make sense of it.

Returns ``None`` rather than a half-filled record when the skeleton is not recognizable, so a
caller can tell "not a review" from "an empty review".
"""
from __future__ import annotations

import re
from typing import Any, TypedDict


class ILCRReviewLike(TypedDict, total=False):
    """The review shape the archived markdown was rendered from."""
    summary: str
    strengths: list[str]
    weaknesses: list[str]
    questions: list[str]
    limitations_and_societal_impact: str
    rating: int
    confidence: int
    ethics_flag: bool


_HEADINGS = {
    "summary": "Summary",
    "strengths": "Strengths",
    "weaknesses": "Weaknesses",
    "questions": "Questions for Authors",
    "limitations_and_societal_impact": "Limitations and Societal Impact",
    "rating": "Rating",
    "confidence": "Confidence",
    "ethics": "Ethics Review Flag",
}
_SECTION_RE = re.compile(r"^##\s+(?P<title>.+?)\s*$", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(?P<body>.*)$")
_RATING_RE = re.compile(r"\*\*\s*(\d+)\s*/\s*10")
_CONFIDENCE_RE = re.compile(r"\*\*\s*(\d+)\s*/\s*5")


def _split_sections(md: str) -> dict[str, str]:
    """``{normalized heading: body}`` for every ``##`` section, in document order."""
    matches = list(_SECTION_RE.finditer(md))
    out: dict[str, str] = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md)
        out[m.group("title").strip().lower()] = md[m.end():end].strip()
    return out


def _parse_list(body: str) -> list[str]:
    """Bullets or numbered items; a bullet-free block becomes one item per paragraph.

    Continuation lines are folded into the item they belong to, so a multi-line weakness
    survives intact.
    """
    items: list[str] = []
    current: list[str] = []
    saw_bullet = False
    for line in body.splitlines():
        m = _BULLET_RE.match(line)
        if m:
            saw_bullet = True
            if current:
                items.append(" ".join(current).strip())
            current = [m.group("body").strip()]
        elif line.strip():
            current.append(line.strip())
        else:
            if current:
                items.append(" ".join(current).strip())
                current = []
    if current:
        items.append(" ".join(current).strip())

    if not saw_bullet:
        items = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    return [i for i in items if i and i != "_(none)_"]


def parse_review_markdown(md: str) -> ILCRReviewLike | None:
    """Recover the structured review, or ``None`` if this is not a Stage-9a review."""
    if not md or not md.strip():
        return None
    sections = _split_sections(md)
    if not sections:
        return None

    def body(key: str) -> str:
        return sections.get(_HEADINGS[key].lower(), "")

    summary = body("summary")
    strengths = _parse_list(body("strengths"))
    weaknesses = _parse_list(body("weaknesses"))
    if not summary and not strengths and not weaknesses:
        return None

    rating_txt, conf_txt = body("rating"), body("confidence")
    rating_m, conf_m = _RATING_RE.search(rating_txt), _CONFIDENCE_RE.search(conf_txt)
    ethics_txt = body("ethics").strip().lower()

    return ILCRReviewLike(
        summary=summary,
        strengths=strengths,
        weaknesses=weaknesses,
        questions=_parse_list(body("questions")),
        limitations_and_societal_impact=body("limitations_and_societal_impact"),
        rating=int(rating_m.group(1)) if rating_m else 0,
        confidence=int(conf_m.group(1)) if conf_m else 0,
        # format_review_markdown writes "Yes — flagged for ethics committee review" / "No".
        ethics_flag=ethics_txt.startswith("yes"),
    )
