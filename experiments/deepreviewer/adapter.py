"""Map DeepReviewer's output into our ``ILCRReview`` shape.

Every fallback appends to ``mapping_notes``, which is stored per paper and summarised in the
comparison report. That matters more than it sounds: the difference between "the model said
nothing about limitations" and "we defaulted the field" is exactly the kind of thing that
silently turns a baseline comparison into a fiction.

``rating_raw`` keeps the unrounded float so MAE against the human average is not distorted
by rounding, while ``ILCRReview.rating`` stays the integer the rest of the layer expects.
"""
from __future__ import annotations

import re
from typing import Any, Sequence

from experiments.common.review_md import ILCRReviewLike

_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$")
_ETHICS_CUES = ("ethic", "harm", "consent", "privacy", "dual use", "misuse", "irb")


def _split_items(text: str | None) -> list[str]:
    """Bullets if present, else paragraphs, else the whole thing as one item."""
    if not text or not text.strip():
        return []
    lines = text.splitlines()
    if any(_BULLET_RE.match(ln) for ln in lines):
        items, current = [], []
        for ln in lines:
            m = _BULLET_RE.match(ln)
            if m:
                if current:
                    items.append(" ".join(current).strip())
                current = [m.group(1).strip()]
            elif ln.strip():
                current.append(ln.strip())
        if current:
            items.append(" ".join(current).strip())
        return [i for i in items if i]
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return paras or [text.strip()]


def _dedupe(items: Sequence[str], threshold: float = 0.85) -> list[str]:
    """Collapse near-duplicates when unioning across simulated reviewers."""
    import difflib
    kept: list[str] = []
    for item in items:
        if not any(difflib.SequenceMatcher(None, item.lower(), k.lower()).ratio() > threshold
                   for k in kept):
            kept.append(item)
    return kept


def aggregate_reviewer_ratings(parsed: dict) -> tuple[float | None, float | None]:
    """``(rating, confidence)`` — meta-review first, else the mean across reviewers."""
    meta = parsed.get("meta_review") or {}
    ratings = [r.get("rating") for r in (parsed.get("reviews") or [])
               if isinstance(r.get("rating"), (int, float))]
    rating = meta.get("rating")
    if not isinstance(rating, (int, float)):
        rating = sum(ratings) / len(ratings) if ratings else None
    # DeepReviewer emits soundness/presentation/contribution but no reviewer confidence;
    # there is nothing honest to derive one from, so it stays None and is noted.
    return rating, None


def to_ilcr_review(parsed: dict) -> tuple[ILCRReviewLike, list[str]]:
    notes: list[str] = []
    meta = parsed.get("meta_review") or {}
    reviews = parsed.get("reviews") or []

    def field(name: str) -> str | None:
        value = meta.get(name)
        if value and str(value).strip():
            return str(value)
        return None

    summary = field("summary")
    if summary is None:
        summary = next((r.get("summary") for r in reviews if r.get("summary")), "")
        notes.append("summary taken from reviewer 1 (no meta-review summary)")

    def listy(name: str) -> list[str]:
        text = field(name)
        if text:
            return _split_items(text)
        union = [i for r in reviews for i in _split_items(r.get(name))]
        if union:
            notes.append(f"{name} unioned across {len(reviews)} reviewers "
                         f"(no meta-review {name})")
        return _dedupe(union)

    strengths, weaknesses, questions = listy("strengths"), listy("weaknesses"), listy("questions")

    rating_raw, confidence = aggregate_reviewer_ratings(parsed)
    if rating_raw is None:
        rating_raw = 5.0
        notes.append("no rating anywhere in the generation; defaulted to 5")
    if confidence is None:
        confidence = 3
        notes.append("DeepReviewer emits no reviewer confidence; defaulted to 3")

    limitations = field("suggestions") or ""
    if not limitations:
        notes.append("no limitations/societal-impact field in the output; left empty "
                     "rather than fabricated")

    blob = " ".join([summary or "", " ".join(weaknesses)]).lower()
    ethics = any(cue in blob for cue in _ETHICS_CUES)
    if ethics:
        notes.append("ethics_flag set by keyword heuristic, not by the model")

    review = ILCRReviewLike(
        summary=summary or "",
        strengths=strengths,
        weaknesses=weaknesses,
        questions=questions,
        limitations_and_societal_impact=limitations,
        rating=int(round(float(rating_raw))),
        confidence=int(round(float(confidence))),
        ethics_flag=ethics,
    )
    return review, notes


def adapt_paper(paper: dict) -> dict:
    """One entry of the notebook envelope → the payload ``StructuredJsonArm`` reads."""
    if paper.get("status") != "ok":
        return {"review": None, "status": paper.get("status"),
                "mapping_notes": [f"generation status was {paper.get('status')!r}"]}
    review, notes = to_ilcr_review(paper.get("parsed") or {})
    rating_raw, _ = aggregate_reviewer_ratings(paper.get("parsed") or {})
    return {
        "review": review,
        "status": "ok",
        "rating_raw": rating_raw,
        "decision": (paper.get("parsed") or {}).get("decision"),
        "n_simulated_reviewers": len((paper.get("parsed") or {}).get("reviews") or []),
        "input_truncated": paper.get("input_truncated"),
        "orig_input_tokens": paper.get("orig_input_tokens"),
        "mapping_notes": notes,
    }
