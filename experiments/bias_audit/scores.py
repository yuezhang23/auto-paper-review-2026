"""Getting 7-dimension scores for an arm's reviews, comparably to the human side.

The default path deliberately reuses ``review_pipeline/eval/review_scoring.py``'s
``align_reviews_to_dimensions`` — the *same* function, prompt, tool schema and scale that
produced ``data/human_ds.json``. An AI review is wrapped as a one-element ``official_values``
list and put through that same aligner.

That symmetry is the point. Comparing Stage-9b agent scores against human_ds scores would
confound "the AI is biased" with "the two score sets were produced by different machinery
on different inputs". Running both sides through one function removes that confound, and
costs 1 cheap call per paper instead of the 7-agent Stage-9b path (~$30 for this corpus).

``--score-source stage9b`` keeps the heavyweight path available for completeness.
"""
from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
from typing import Sequence

from experiments.common.corpus import DIMENSIONS, Corpus, PaperRecord
from experiments.common.envelope import write_json_atomic
from experiments.common.review_md import ILCRReviewLike


def review_to_official_value(review: ILCRReviewLike, *, review_id: str = "ai") -> dict:
    """Shape an ``ILCRReview`` like one entry of ``metadata_300``'s ``official_values``."""
    return {
        "review_id": review_id,
        "summary": review.get("summary", ""),
        "strengths": "\n".join(f"- {s}" for s in (review.get("strengths") or [])),
        "weaknesses": "\n".join(f"- {w}" for w in (review.get("weaknesses") or [])),
        "questions": "\n".join(f"- {q}" for q in (review.get("questions") or [])),
        "rating": review.get("rating"),
        "confidence": review.get("confidence"),
        "soundness": None, "presentation": None, "contribution": None,
    }


def _flatten(scores: dict) -> dict[str, int] | None:
    """``{dim: {rationale, score}}`` (or flat) → ``{dim: int}``."""
    if not isinstance(scores, dict):
        return None
    out = {}
    for dim in DIMENSIONS:
        entry = scores.get(dim)
        if isinstance(entry, dict):
            entry = entry.get("score")
        if entry is None:
            return None
        try:
            out[dim] = int(entry)
        except (TypeError, ValueError):
            return None
    return out


def align_one(reviews: Sequence[dict], client, *, paper_title: str | None = None) -> dict | None:
    """Delegate to the baseline eval aligner (imported lazily — it pulls in infra)."""
    from review_pipeline.eval.review_scoring import align_reviews_to_dimensions
    try:
        return align_reviews_to_dimensions(list(reviews), client, paper_title)
    except Exception as exc:  # noqa: BLE001
        print(f"    alignment failed: {type(exc).__name__}: {exc}")
        return None


def score_arm_reviews(corpus: Corpus, reviews_by_stem: dict[str, ILCRReviewLike], client,
                      *, cache_path: Path | None = None, workers: int = 6,
                      force: bool = False) -> dict[str, dict]:
    """``{stem: {dim: int, 'rating': int}}`` for one arm, cached and resumable."""
    cached: dict[str, dict] = {}
    if cache_path and Path(cache_path).exists() and not force:
        try:
            cached = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cached = {}

    todo = [p for p in corpus if p.stem in reviews_by_stem and p.stem not in cached]
    out = dict(cached)

    def work(paper: PaperRecord):
        review = reviews_by_stem[paper.stem]
        aligned = align_one([review_to_official_value(review)], client, paper_title=paper.title)
        flat = _flatten(aligned or {})
        if flat is None:
            return paper.stem, None
        flat["rating"] = review.get("rating")
        return paper.stem, flat

    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for future in concurrent.futures.as_completed([pool.submit(work, p) for p in todo]):
                stem, flat = future.result()
                if flat is not None:
                    out[stem] = flat
                    print(f"  [{stem}] scored: " + ", ".join(
                        f"{d.split('_')[0]}={flat[d]}" for d in DIMENSIONS))
                if cache_path:
                    write_json_atomic(Path(cache_path), out)
    return out


def score_human_reviews(corpus: Corpus, client, *, cache_path: Path | None = None,
                        workers: int = 6, force: bool = False) -> dict[str, dict]:
    """Recompute human dimension scores with the *current* vendor.

    ``data/human_ds.json`` carries no manifest, so the model that produced it is unknown.
    Recomputing removes that confound from the AI-vs-human gap and incidentally fills the
    one corpus paper missing from it. Nothing under ``review_pipeline/data/`` is modified —
    the result is written into the run directory and passed back as an overlay.
    """
    cached: dict[str, dict] = {}
    if cache_path and Path(cache_path).exists() and not force:
        try:
            cached = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cached = {}

    todo = [p for p in corpus if p.stem not in cached and p.human_reviews]
    out = dict(cached)

    def work(paper: PaperRecord):
        official = [{
            "review_id": r.review_id, "summary": r.summary, "strengths": r.strengths,
            "weaknesses": r.weaknesses, "questions": r.questions, "rating": r.rating,
            "confidence": r.confidence, "soundness": r.soundness,
            "presentation": r.presentation, "contribution": r.contribution,
        } for r in paper.human_reviews]
        return paper.stem, align_one(official, client, paper_title=paper.title)

    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for future in concurrent.futures.as_completed([pool.submit(work, p) for p in todo]):
                stem, aligned = future.result()
                if aligned:
                    out[stem] = aligned
                    print(f"  [{stem}] human dimensions recomputed")
                if cache_path:
                    write_json_atomic(Path(cache_path), out)
    return out


def human_scores_from_corpus(corpus: Corpus, overlay: dict[str, dict] | None = None
                             ) -> dict[str, dict]:
    """``{stem: {dim: int, 'rating': human average}}`` from human_ds.json (+ optional overlay)."""
    out: dict[str, dict] = {}
    for paper in corpus:
        flat = _flatten((overlay or {}).get(paper.stem) or paper.human_dims or {})
        if flat is None:
            continue
        flat["rating"] = paper.average_rating
        out[paper.stem] = flat
    return out


def load_arm_reviews(reviews_dir: Path, corpus: Corpus) -> dict[str, ILCRReviewLike]:
    """Structured reviews from a directory of ``<stem>.json`` or ``<stem>.md``."""
    from experiments.common.review_md import parse_review_markdown

    reviews_dir = Path(reviews_dir)
    out: dict[str, ILCRReviewLike] = {}
    for paper in corpus:
        as_json = reviews_dir / f"{paper.stem}.json"
        as_md = reviews_dir / f"{paper.stem}.md"
        if as_json.exists():
            payload = json.loads(as_json.read_text(encoding="utf-8"))
            review = payload.get("review", payload)
            if isinstance(review, dict) and "summary" in review:
                out[paper.stem] = review
        elif as_md.exists():
            parsed = parse_review_markdown(as_md.read_text(encoding="utf-8"))
            if parsed:
                out[paper.stem] = parsed
    return out
