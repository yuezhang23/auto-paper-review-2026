"""Parse a Stage-9a review back out of its rendered markdown.

The baseline caches only the markdown string for stage ``review`` (``_TEXT_STAGES`` in
``infra/cache.py``; ``understanding.TargetUnderstandingModule._run_review`` keeps ``[1]`` of
the ``generate_review`` tuple and discards the dict). Rather than change the baseline, we
parse the fixed skeleton that ``understanding.format_review_markdown`` emits.

The parser is pinned by a round-trip test: ``parse(format_review_markdown(fixture))`` must
reproduce the fixture. If the baseline ever changes its headings, that test fails loudly
instead of the coverage numbers silently degrading.
"""
from __future__ import annotations

import re
from typing import Any, TypedDict


class ILCRReviewLike(TypedDict, total=False):
    """Mirrors ``review_pipeline.modules.understanding.summarize_and_review.ILCRReview``."""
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


def render_review_markdown(review: ILCRReviewLike, *, venue: str = "ICLR", year: int = 2026) -> str:
    """Render through the baseline's own formatter, so every arm looks identical.

    Imported lazily: ``review_pipeline.modules.understanding`` pulls in the API SDKs
    (``anthropic``, ``claude_agent_sdk``, ``openai``, ``tavily``), which rendering never needs.
    """
    from review_pipeline.modules.understanding.summarize_and_review import format_review_markdown
    return format_review_markdown(review, venue=venue, year=year)


def review_text_for_judge(review: ILCRReviewLike) -> str:
    """The critical content only — what the strict coverage protocol compares.

    Rating/confidence boilerplate is excluded: it carries no concern and would only give
    the judge surface text to latch onto.
    """
    parts: list[str] = []
    if review.get("summary"):
        parts.append("Summary:\n" + review["summary"].strip())
    for key, title in (("weaknesses", "Weaknesses"), ("questions", "Questions")):
        items = review.get(key) or []
        if items:
            body = "\n".join(f"- {i}" for i in items)
            parts.append(f"{title}:\n{body}")
    lim = (review.get("limitations_and_societal_impact") or "").strip()
    if lim:
        parts.append("Limitations and Societal Impact:\n" + lim)
    return "\n\n".join(parts)


def ai_concern_items(review: ILCRReviewLike) -> list[tuple[str, str]]:
    """``[("A1", text), ...]`` — the AI's own concerns, for the reverse-direction judge."""
    items: list[tuple[str, str]] = []
    for text in (review.get("weaknesses") or []):
        items.append((f"A{len(items) + 1}", text))
    for text in (review.get("questions") or []):
        items.append((f"A{len(items) + 1}", text))
    return items


def review_full_text(review: ILCRReviewLike) -> str:
    """Everything except the scores — used for ROUGE/semantic similarity against humans."""
    parts = [review.get("summary", "")]
    for key in ("strengths", "weaknesses", "questions"):
        parts.extend(review.get(key) or [])
    parts.append(review.get("limitations_and_societal_impact", ""))
    return "\n".join(p.strip() for p in parts if p and str(p).strip())
