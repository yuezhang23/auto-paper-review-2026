"""Loading a candidate review for one paper, whatever produced it.

The alignment engine compares "some candidate review" against the human committee. That
candidate can be our Stage 9a prose, a Co-Reviewer chain output, an open-weight model's
generation, or — importantly — **a held-out human reviewer**.

That last one is the calibration anchor. A coverage number like 37% is uninterpretable on
its own; measured against what one real reviewer covers of their colleagues' concerns, it
becomes a ratio you can reason about. It costs one extra judged arm and is worth more than
any other single number here.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, Sequence

from experiments.common.corpus import DIMENSIONS, PaperRecord
from experiments.common.review_md import ILCRReviewLike, parse_review_markdown

Status = Literal["ok", "missing", "unparsed"]


@dataclass(frozen=True)
class ArmReview:
    arm: str
    stem: str
    status: Status
    review_md: str = ""
    structured: ILCRReviewLike | None = None
    dimension_scores: dict[str, int] | None = None
    rating: float | None = None
    confidence: float | None = None
    source_path: Path | None = None
    #: Reviewer labels folded into this candidate — set for the human-holdout arm so the
    #: renderer can say which humans it represents.
    from_reviewers: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status == "ok"


class ArmLoader(Protocol):
    name: str

    def load(self, paper: PaperRecord) -> ArmReview: ...

    def describe(self) -> dict: ...


def _coerce_dimension_scores(payload: Any) -> dict[str, int] | None:
    """Accept both the nested ``{dim: {rationale, score}}`` and legacy flat ``{dim: int}``."""
    if not isinstance(payload, dict):
        return None
    out: dict[str, int] = {}
    for dim in DIMENSIONS:
        entry = payload.get(dim)
        if isinstance(entry, dict):
            entry = entry.get("score")
        if entry is None:
            return None
        try:
            out[dim] = int(entry)
        except (TypeError, ValueError):
            return None
    return out


@dataclass
class PipelineReviewArm:
    """Stage-9a prose written as ``<reviews_dir>/<stem>.md``.

    ``scores_json`` optionally supplies ``{stem: DimensionScores}`` (the shape
    ``main._append_scores_json`` writes) so the renderer can show dimension deltas.
    """

    name: str
    reviews_dir: Path
    scores_json: Path | None = None
    _scores: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.reviews_dir = Path(self.reviews_dir)
        if self.scores_json and Path(self.scores_json).exists():
            self._scores = json.loads(Path(self.scores_json).read_text(encoding="utf-8"))

    def load(self, paper: PaperRecord) -> ArmReview:
        path = self.reviews_dir / f"{paper.stem}.md"
        if not path.exists():
            return ArmReview(self.name, paper.stem, "missing")
        md = path.read_text(encoding="utf-8")
        structured = parse_review_markdown(md)
        if structured is None:
            return ArmReview(self.name, paper.stem, "unparsed", review_md=md, source_path=path)
        return ArmReview(
            arm=self.name, stem=paper.stem, status="ok", review_md=md, structured=structured,
            dimension_scores=_coerce_dimension_scores(self._scores.get(paper.stem)),
            rating=float(structured.get("rating") or 0) or None,
            confidence=float(structured.get("confidence") or 0) or None,
            source_path=path,
        )

    def describe(self) -> dict:
        return {"kind": "pipeline_review_md", "reviews_dir": str(self.reviews_dir),
                "scores_json": str(self.scores_json) if self.scores_json else None}


@dataclass
class StructuredJsonArm:
    """One JSON per paper holding a structured review.

    Accepts either a bare ``ILCRReview`` object or a wrapper with a ``"review"`` key plus
    optional ``"dimension_scores"`` / ``"notes"`` — the shape the Co-Reviewer chain and the
    DeepReviewer adapter both write.
    """

    name: str
    reviews_dir: Path

    def __post_init__(self) -> None:
        self.reviews_dir = Path(self.reviews_dir)

    def load(self, paper: PaperRecord) -> ArmReview:
        path = self.reviews_dir / f"{paper.stem}.json"
        if not path.exists():
            return ArmReview(self.name, paper.stem, "missing")
        payload = json.loads(path.read_text(encoding="utf-8"))
        review = payload.get("review", payload) if isinstance(payload, dict) else None
        if not isinstance(review, dict) or "summary" not in review:
            return ArmReview(self.name, paper.stem, "unparsed", source_path=path)
        from experiments.common.review_md import render_review_markdown
        try:
            md = render_review_markdown(review)
        except Exception:
            md = ""
        return ArmReview(
            arm=self.name, stem=paper.stem, status="ok", review_md=md, structured=review,
            dimension_scores=_coerce_dimension_scores(payload.get("dimension_scores")),
            rating=_as_float(payload.get("rating_raw") or review.get("rating")),
            confidence=_as_float(review.get("confidence")),
            source_path=path,
            notes=tuple(payload.get("mapping_notes", []) or []),
        )

    def describe(self) -> dict:
        return {"kind": "structured_json", "reviews_dir": str(self.reviews_dir)}


@dataclass
class HumanHoldoutArm:
    """One human reviewer, treated as a candidate review.

    Gives the human-vs-human coverage ceiling. ``which="last"`` holds out the final
    reviewer; ``which="lowest_confidence"`` holds out the least confident one, which is the
    more conservative anchor. The held-out reviewer must also be excluded when the canonical
    issue list is built, or the arm trivially scores 100% — :meth:`held_out_label` is what
    the issue builder uses to do that.
    """

    name: str = "human_holdout"
    which: str = "last"

    def held_out_label(self, paper: PaperRecord) -> str | None:
        reviews = paper.human_reviews
        if len(reviews) < 2:  # need at least one left to form the reference committee
            return None
        if self.which == "lowest_confidence":
            scored = [r for r in reviews if r.confidence is not None]
            if scored:
                return min(scored, key=lambda r: r.confidence).label
        return reviews[-1].label

    def load(self, paper: PaperRecord) -> ArmReview:
        label = self.held_out_label(paper)
        if label is None:
            return ArmReview(self.name, paper.stem, "missing")
        review = next(r for r in paper.human_reviews if r.label == label)
        structured = ILCRReviewLike(
            summary=review.summary,
            strengths=_split_lines(review.strengths),
            weaknesses=_split_lines(review.weaknesses),
            questions=_split_lines(review.questions),
            limitations_and_societal_impact="",
            rating=int(review.rating) if review.rating is not None else 0,
            confidence=int(review.confidence) if review.confidence is not None else 0,
            ethics_flag=False,
        )
        return ArmReview(
            arm=self.name, stem=paper.stem, status="ok",
            review_md=review.text(), structured=structured,
            rating=review.rating, confidence=review.confidence,
            from_reviewers=(label,),
        )

    def describe(self) -> dict:
        return {"kind": "human_holdout", "which": self.which}


def _as_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _split_lines(text: str) -> list[str]:
    """Split a free-text human field into items on bullets/numbering, else on blank lines."""
    import re
    if not text or not text.strip():
        return []
    lines = text.splitlines()
    if any(re.match(r"^\s*(?:[-*•]|\d+[.)])\s+", ln) for ln in lines):
        items, current = [], []
        for ln in lines:
            m = re.match(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$", ln)
            if m:
                if current:
                    items.append(" ".join(current).strip())
                current = [m.group(1).strip()]
            elif ln.strip():
                current.append(ln.strip())
        if current:
            items.append(" ".join(current).strip())
        return [i for i in items if i]
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def load_arm_reviews(loader: ArmLoader, papers: Sequence[PaperRecord]) -> dict[str, ArmReview]:
    return {p.stem: loader.load(p) for p in papers}


def loader_for(arm) -> ArmLoader | None:
    """The loader a registry :class:`~experiments.registry.Arm` declares, or ``None``.

    Takes the arm structurally rather than importing the registry, which keeps ``common``
    free of any dependency on what happens to be registered. Every use-case-2 harness goes
    through this one function, so adding an arm kind is a change in exactly one place.
    """
    if getattr(arm, "kind", None) == "human_holdout":
        return HumanHoldoutArm(name=arm.arm_id)
    if arm.reviews_dir is None:
        return None
    if arm.kind == "structured_json":
        return StructuredJsonArm(name=arm.arm_id, reviews_dir=Path(arm.reviews_dir))
    return PipelineReviewArm(name=arm.arm_id, reviews_dir=Path(arm.reviews_dir))
