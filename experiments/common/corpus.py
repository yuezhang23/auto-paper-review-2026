"""The corpus: paper markdown joined to human reviews and ground-truth decisions.

This is the single join point for every experiment. The key is always
``Path(entry["pdf_name"]).stem`` — a bare integer string like ``"505"`` — matching what
``review_pipeline/eval/*`` already uses. ``paper_id`` in the metadata is the OpenReview
forum id and is *not* used as a key.

``--samples-dir`` is the scale knob: it currently points at the 22 papers in
``review_pipeline/data/samples/``; pointing it at a 300-file directory changes nothing else.

Run ``python -m experiments.common.corpus --describe`` for a summary of what is loaded.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Sequence

from experiments.common import REPO_ROOT

SAMPLES_DIR = REPO_ROOT / "review_pipeline" / "data" / "samples"
METADATA_PATH = REPO_ROOT / "review_pipeline" / "data" / "metadata_300.json"
HUMAN_DS_PATH = REPO_ROOT / "review_pipeline" / "data" / "human_ds.json"

# The 7 quality dimensions, duplicated here as a plain literal rather than imported from
# review_pipeline.infra.tools — importing infra pulls in config.py, which loads a
# HuggingFace tokenizer at import time. `dimensions()` below cross-checks the two lists
# whenever the pipeline is available anyway, so drift cannot go unnoticed.
DIMENSIONS: tuple[str, ...] = (
    "originality",
    "importance_of_research_question",
    "claims_well_supported",
    "soundness_of_experiments",
    "clarity_of_writing",
    "value_to_research_community",
    "contextualization_relative_to_prior_work",
)

DIMENSION_LABELS: dict[str, str] = {
    "originality": "Originality",
    "importance_of_research_question": "Importance of Research Question",
    "claims_well_supported": "Claims Well Supported",
    "soundness_of_experiments": "Soundness of Experiments",
    "clarity_of_writing": "Clarity of Writing",
    "value_to_research_community": "Value to Research Community",
    "contextualization_relative_to_prior_work": "Contextualization Relative to Prior Work",
}

# Headings that start the non-body tail of a paper. Matched case-insensitively against a
# markdown heading line, tolerating a leading section number ("## 7 REFERENCES").
_TAIL_HEADING_RE = re.compile(
    r"^\s{0,3}#{1,4}\s*(?:[A-Z]|\d+)?[.\s]*"
    r"(references|bibliography|appendix|appendices|acknowledgements?|acknowledgments?)\b",
    re.IGNORECASE | re.MULTILINE,
)
_ABSTRACT_RE = re.compile(r"^\s{0,3}#{1,4}\s*(?:\d+[.\s]*)?abstract\b", re.IGNORECASE | re.MULTILINE)
_ANY_HEADING_RE = re.compile(r"^\s{0,3}#{1,4}\s+\S", re.MULTILINE)


@dataclass(frozen=True)
class HumanReview:
    """One non-empty entry of ``official_values``, with a display label attached.

    ``label`` is assigned by position among the *non-empty* entries (``R1``…``Rn``), so it
    is stable for a given metadata file and dense even though every paper carries exactly
    one empty ``{}`` placeholder.
    """

    label: str
    review_id: str
    summary: str
    strengths: str
    weaknesses: str
    questions: str
    rating: float | None
    confidence: float | None
    soundness: float | None
    presentation: float | None
    contribution: float | None

    def text(self) -> str:
        """The review as one blob, for similarity metrics and the coverage judge."""
        parts = [
            ("Summary", self.summary),
            ("Strengths", self.strengths),
            ("Weaknesses", self.weaknesses),
            ("Questions", self.questions),
        ]
        return "\n\n".join(f"{name}:\n{body.strip()}" for name, body in parts if body and body.strip())

    def concerns_text(self) -> str:
        """Only the critical part — what the coverage protocol actually compares."""
        parts = [("Weaknesses", self.weaknesses), ("Questions", self.questions)]
        return "\n\n".join(f"{name}:\n{body.strip()}" for name, body in parts if body and body.strip())


@dataclass(frozen=True)
class PaperRecord:
    stem: str
    paper_id: str
    title: str
    decision: str
    accepted: bool
    average_rating: float | None
    markdown_path: Path | None
    human_reviews: tuple[HumanReview, ...] = ()
    human_dims: dict[str, dict] | None = None

    # ── paper text ────────────────────────────────────────────────────────────────
    def markdown(self) -> str:
        if self.markdown_path is None:
            raise FileNotFoundError(f"no markdown on disk for paper {self.stem}")
        return _read_markdown(self.markdown_path)

    def abstract(self) -> str:
        """The abstract section, or the text before the first heading as a fallback."""
        md = self.markdown()
        m = _ABSTRACT_RE.search(md)
        if m is None:
            head = md[:4000]
            nxt = _ANY_HEADING_RE.search(head)
            return (head[: nxt.start()] if nxt else head).strip()
        rest = md[m.end():]
        nxt = _ANY_HEADING_RE.search(rest)
        return (rest[: nxt.start()] if nxt else rest).strip()

    def body_text(self) -> str:
        """The paper with the references/appendix/acknowledgements tail removed.

        LLM-REVal computes its linguistic features "excluding appendices", and a
        bibliography would otherwise dominate lexical-diversity counts.
        """
        md = self.markdown()
        m = _TAIL_HEADING_RE.search(md)
        return (md[: m.start()] if m else md).strip()

    # ── human side ────────────────────────────────────────────────────────────────
    def human_ratings(self) -> list[float]:
        return [r.rating for r in self.human_reviews if r.rating is not None]

    def human_dimension_scores(self) -> dict[str, int] | None:
        """``{dim: score}`` from ``human_ds.json``, or ``None`` when this paper is absent.

        Tolerates both the nested ``{dim: {rationale, score}}`` schema and the legacy flat
        ``{dim: score}`` one, matching ``eval/train_classifier.parse_scores_json``.
        """
        if not self.human_dims:
            return None
        out: dict[str, int] = {}
        for dim in DIMENSIONS:
            entry = self.human_dims.get(dim)
            if isinstance(entry, dict):
                entry = entry.get("score")
            if entry is None:
                return None
            out[dim] = int(entry)
        return out


@dataclass(frozen=True)
class Corpus:
    name: str
    samples_dir: Path
    metadata_path: Path
    human_ds_path: Path | None
    papers: tuple[PaperRecord, ...]
    # Papers that matched the filters but had no markdown on disk. Kept so a run can say
    # "22 of 300" rather than silently shrinking.
    missing_markdown: tuple[str, ...] = ()

    def __iter__(self) -> Iterator[PaperRecord]:
        return iter(self.papers)

    def __len__(self) -> int:
        return len(self.papers)

    @property
    def stems(self) -> tuple[str, ...]:
        return tuple(p.stem for p in self.papers)

    def by_stem(self, stem: str) -> PaperRecord:
        for p in self.papers:
            if p.stem == stem:
                return p
        raise KeyError(stem)

    def labels(self) -> dict[str, int]:
        """``{stem: 1 accept / 0 reject}`` — the classifier target."""
        return {p.stem: int(p.accepted) for p in self.papers}

    def with_human_dims(self) -> "Corpus":
        keep = tuple(p for p in self.papers if p.human_dimension_scores() is not None)
        return Corpus(self.name, self.samples_dir, self.metadata_path,
                      self.human_ds_path, keep, self.missing_markdown)

    def describe(self) -> dict:
        n_accept = sum(1 for p in self.papers if p.accepted)
        n_reviews = sum(len(p.human_reviews) for p in self.papers)
        n_dims = sum(1 for p in self.papers if p.human_dimension_scores() is not None)
        return {
            "name": self.name,
            "samples_dir": str(self.samples_dir),
            "metadata_path": str(self.metadata_path),
            "human_ds_path": str(self.human_ds_path) if self.human_ds_path else None,
            "n": len(self.papers),
            "n_accept": n_accept,
            "n_reject": len(self.papers) - n_accept,
            "n_human_reviews": n_reviews,
            "n_with_human_dims": n_dims,
            "n_missing_markdown": len(self.missing_markdown),
            "stems": list(self.stems),
        }


# ── loading ───────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=64)
def _read_markdown(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _as_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_reviews(official_values: Sequence[dict]) -> tuple[HumanReview, ...]:
    """Drop the empty ``{}`` placeholders and label the rest ``R1``…``Rn``."""
    out: list[HumanReview] = []
    for entry in official_values or ():
        if not entry:
            continue
        out.append(HumanReview(
            label=f"R{len(out) + 1}",
            review_id=str(entry.get("review_id", "")),
            summary=str(entry.get("summary", "") or ""),
            strengths=str(entry.get("strengths", "") or ""),
            weaknesses=str(entry.get("weaknesses", "") or ""),
            questions=str(entry.get("questions", "") or ""),
            rating=_as_float(entry.get("rating")),
            confidence=_as_float(entry.get("confidence")),
            soundness=_as_float(entry.get("soundness")),
            presentation=_as_float(entry.get("presentation")),
            contribution=_as_float(entry.get("contribution")),
        ))
    return tuple(out)


def load_corpus(
    *,
    samples_dir: Path | str = SAMPLES_DIR,
    metadata_path: Path | str = METADATA_PATH,
    human_ds_path: Path | str | None = HUMAN_DS_PATH,
    human_dims_overlay: Path | str | None = None,
    ids: Sequence[str] | None = None,
    limit: int | None = None,
    require_markdown: bool = True,
    require_human_dims: bool = False,
    name: str | None = None,
) -> Corpus:
    """Load the corpus, joining markdown ⋈ metadata ⋈ human dimension scores by stem.

    ``human_dims_overlay`` lets an experiment supply freshly-computed human dimension
    scores (same ``{stem: {dim: {...}}}`` shape) that take precedence over the shipped
    ``human_ds.json``, without mutating anything under ``review_pipeline/data/``.
    """
    samples_dir = Path(samples_dir)
    metadata_path = Path(metadata_path)

    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    by_stem = {Path(m["pdf_name"]).stem: m for m in meta}

    human_dims: dict[str, dict] = {}
    if human_ds_path and Path(human_ds_path).exists():
        human_dims.update(json.loads(Path(human_ds_path).read_text(encoding="utf-8")))
    if human_dims_overlay and Path(human_dims_overlay).exists():
        human_dims.update(json.loads(Path(human_dims_overlay).read_text(encoding="utf-8")))

    md_by_stem = {p.stem: p for p in sorted(samples_dir.rglob("*.md"))} if samples_dir.is_dir() else {}

    wanted = list(ids) if ids else sorted(by_stem, key=_stem_sort_key)
    papers: list[PaperRecord] = []
    missing: list[str] = []

    for stem in wanted:
        entry = by_stem.get(stem)
        if entry is None:
            missing.append(stem)
            continue
        md_path = md_by_stem.get(stem)
        if md_path is None and require_markdown:
            missing.append(stem)
            continue
        decision = entry.get("decision") or ""
        record = PaperRecord(
            stem=stem,
            paper_id=str(entry.get("paper_id", "")),
            title=str(entry.get("paper_title", "")),
            decision=decision,
            accepted="reject" not in decision.lower(),
            average_rating=_as_float(entry.get("average_rating")),
            markdown_path=md_path,
            human_reviews=_parse_reviews(entry.get("official_values", [])),
            human_dims=human_dims.get(stem),
        )
        if require_human_dims and record.human_dimension_scores() is None:
            continue
        papers.append(record)
        if limit is not None and len(papers) >= limit:
            break

    papers.sort(key=lambda p: _stem_sort_key(p.stem))
    return Corpus(
        name=name or samples_dir.name,
        samples_dir=samples_dir,
        metadata_path=metadata_path,
        human_ds_path=Path(human_ds_path) if human_ds_path else None,
        papers=tuple(papers),
        missing_markdown=tuple(missing),
    )


def _stem_sort_key(stem: str) -> tuple[int, object]:
    return (0, int(stem)) if stem.isdigit() else (1, stem)


# ── CLI plumbing shared by every experiment ───────────────────────────────────────

def add_corpus_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("corpus")
    g.add_argument("--samples-dir", type=Path, default=SAMPLES_DIR,
                   help="Directory of <stem>.md paper markdown (the 22→300 scale knob).")
    g.add_argument("--metadata", type=Path, default=METADATA_PATH,
                   help="metadata_300.json (human reviews + ground-truth decisions).")
    g.add_argument("--human-ds", type=Path, default=HUMAN_DS_PATH,
                   help="human_ds.json — human reviews mapped onto the 7 dimensions.")
    g.add_argument("--human-dims-overlay", type=Path, default=None,
                   help="Optional recomputed human dimension scores, taking precedence.")
    g.add_argument("--ids", nargs="+", default=None, metavar="STEM",
                   help="Restrict to these paper stems.")
    g.add_argument("--limit", type=int, default=None, help="Process at most N papers.")


def corpus_from_args(args: argparse.Namespace, **overrides) -> Corpus:
    kwargs = dict(
        samples_dir=args.samples_dir,
        metadata_path=args.metadata,
        human_ds_path=getattr(args, "human_ds", HUMAN_DS_PATH),
        human_dims_overlay=getattr(args, "human_dims_overlay", None),
        ids=args.ids,
        limit=args.limit,
    )
    kwargs.update(overrides)
    return load_corpus(**kwargs)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_corpus_args(parser)
    parser.add_argument("--describe", action="store_true", help="Print a per-paper summary table.")
    args = parser.parse_args(argv)

    corpus = corpus_from_args(args)
    info = corpus.describe()
    print(f"corpus '{info['name']}' — {info['n']} papers "
          f"({info['n_accept']} accept / {info['n_reject']} reject), "
          f"{info['n_human_reviews']} human reviews, "
          f"{info['n_with_human_dims']} with human dimension scores")
    if info["n_missing_markdown"]:
        print(f"  ({info['n_missing_markdown']} metadata entries had no markdown on disk)")

    if args.describe:
        print()
        header = f"{'stem':>6}  {'decision':<16} {'avg':>5} {'#rev':>4} {'chars':>8} {'dims':>4}  title"
        print(header)
        print("-" * len(header))
        for p in corpus:
            n_chars = len(p.markdown()) if p.markdown_path else 0
            has_dims = "yes" if p.human_dimension_scores() else "no"
            print(f"{p.stem:>6}  {p.decision:<16} "
                  f"{p.average_rating if p.average_rating is not None else float('nan'):>5.2f} "
                  f"{len(p.human_reviews):>4} {n_chars:>8} {has_dims:>4}  {p.title[:60]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
