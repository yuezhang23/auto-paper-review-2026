"""The corpus: ICLR papers joined to their human reviews and ground-truth decisions.

A narrower port of ``experiments/common/corpus.py``. Three deliberate differences:

1. **``require_markdown`` defaults to ``False``.** Gold-set mining reads reviews only, so all
   300 papers are minable before a single ``<stem>.md`` exists. The original defaults to
   ``True`` because every experiment there needs paper text; here that would silently shrink
   the oracle to whatever markdown happens to be on disk.
2. **No ``human_ds.json`` join.** The 7 dimension scores are not part of this benchmark;
   carrying the join would import a schema this package never reads.
3. **``Paper`` exposes exactly the surface the vendored adjudicator touches** — ``.stem``,
   ``.title``, ``.markdown()``, ``.abstract()``, ``.body_text()`` — plus the reviews. Vendoring
   393 lines to use five attributes is worse than a narrow reimplementation.

The join key is always ``Path(entry["pdf_name"]).stem`` — a bare integer string like ``"505"``.
``paper_id`` is the OpenReview forum id and is *not* a key (though it is what
``https://openreview.net/pdf?id=<paper_id>`` wants).
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Sequence

from novelty_rag.core import ROOT

METADATA_PATH = ROOT / "review_pipeline" / "data" / "metadata_300.json"

#: Papers whose markdown we have today. Not a default — a default pointing here would quietly
#: cap the corpus at 8. Callers pass ``--papers-dir`` explicitly.
SAMPLES_DIR = ROOT / "review_pipeline" / "data" / "samples"

# ── the scales, as they actually are in this corpus ───────────────────────────────
#
# Measured over all 1177 non-empty reviews in metadata_300.json. These are constants rather
# than assumptions because a decisiveness rule written against a 1-10 rating scale, or one
# that thresholds `contribution` at 5, is silently wrong on every paper here.

#: ICLR-2026 reviewer rating levels. Six levels, even, 0-10 — *not* 1-10 and not contiguous.
RATING_LEVELS: tuple[float, ...] = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)

#: ``soundness`` / ``presentation`` / ``contribution`` are 1-4.
QUALITY_LEVELS: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0)

#: ``confidence`` is 1-5.
CONFIDENCE_LEVELS: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0)

_TAIL_HEADING_RE = re.compile(
    r"^\s{0,3}#{1,4}\s*(?:[A-Z]|\d+)?[.\s]*"
    r"(references|bibliography|appendix|appendices|acknowledgements?|acknowledgments?)\b",
    re.IGNORECASE | re.MULTILINE,
)
_ABSTRACT_RE = re.compile(r"^\s{0,3}#{1,4}\s*(?:\d+[.\s]*)?abstract\b", re.IGNORECASE | re.MULTILINE)
_ANY_HEADING_RE = re.compile(r"^\s{0,3}#{1,4}\s+\S", re.MULTILINE)


@dataclass(frozen=True)
class Reviewer:
    """One non-empty entry of ``official_values``, with a display label attached.

    ``label`` is assigned by position **among the non-empty entries** (``R1``…``Rn``).
    ``official_values[0]`` is always ``{}`` in this corpus — one placeholder per paper, always
    at index 0 — so any code that enumerates positionally without dropping it shifts every
    reviewer by one. That silently corrupts every within-paper contrast the label layer
    computes, which is why the dropping happens here, once, and has its own test.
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
        """The review as one blob."""
        return self._join((
            ("Summary", self.summary),
            ("Strengths", self.strengths),
            ("Weaknesses", self.weaknesses),
            ("Questions", self.questions),
        ))

    def concerns_text(self) -> str:
        """Only the critical part — where a novelty objection actually lives."""
        return self._join((("Weaknesses", self.weaknesses), ("Questions", self.questions)))

    def all_fields_text(self) -> str:
        """What quote verification searches.

        Deliberately the same content as ``text()`` but without the field headings, so a quote
        spanning a heading boundary still verifies and a quote is never credited to a heading
        this code inserted rather than to something the reviewer wrote.
        """
        parts = (self.summary, self.strengths, self.weaknesses, self.questions)
        return "\n\n".join(p.strip() for p in parts if p and p.strip())

    @staticmethod
    def _join(parts: Sequence[tuple[str, str]]) -> str:
        return "\n\n".join(
            f"{name}:\n{body.strip()}" for name, body in parts if body and body.strip()
        )


@dataclass(frozen=True)
class Paper:
    stem: str
    paper_id: str
    title: str
    decision: str
    accepted: bool
    average_rating: float | None
    markdown_path: Path | None
    reviewers: tuple[Reviewer, ...] = ()

    # ── paper text ────────────────────────────────────────────────────────────────
    @property
    def has_markdown(self) -> bool:
        return self.markdown_path is not None

    def markdown(self) -> str:
        if self.markdown_path is None:
            raise FileNotFoundError(
                f"no markdown on disk for paper {self.stem}; pass --papers-dir, or use a "
                f"stage that does not need paper text (mining reads reviews only)"
            )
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
        """The paper with the references/appendix/acknowledgements tail removed."""
        md = self.markdown()
        m = _TAIL_HEADING_RE.search(md)
        return (md[: m.start()] if m else md).strip()

    # ── review side ───────────────────────────────────────────────────────────────
    @property
    def n_reviewers(self) -> int:
        return len(self.reviewers)

    def reviewer(self, review_id: str) -> Reviewer | None:
        """Look a reviewer up by their OpenReview note id.

        The miner attributes each argument to a ``review_id``; validation uses this to drop
        arguments attributed to a reviewer who did not write them, which is the miner's most
        common error and is invisible without the lookup.
        """
        return next((r for r in self.reviewers if r.review_id == review_id), None)

    def review_ids(self) -> frozenset[str]:
        return frozenset(r.review_id for r in self.reviewers if r.review_id)

    def ratings(self) -> list[float]:
        return [r.rating for r in self.reviewers if r.rating is not None]


@dataclass(frozen=True)
class Corpus:
    name: str
    metadata_path: Path
    papers_dir: Path | None
    papers: tuple[Paper, ...]
    #: Papers that matched the filters but had no markdown on disk. Kept rather than dropped so
    #: a run reports "94 of 300" instead of silently shrinking to what happens to be present.
    missing_markdown: tuple[str, ...] = ()

    def __iter__(self) -> Iterator[Paper]:
        return iter(self.papers)

    def __len__(self) -> int:
        return len(self.papers)

    @property
    def stems(self) -> tuple[str, ...]:
        return tuple(p.stem for p in self.papers)

    def by_stem(self, stem: str) -> Paper:
        for p in self.papers:
            if p.stem == stem:
                return p
        raise KeyError(stem)

    def with_markdown(self) -> "Corpus":
        keep = tuple(p for p in self.papers if p.has_markdown)
        return Corpus(self.name, self.metadata_path, self.papers_dir, keep, self.missing_markdown)

    def describe(self) -> dict:
        n_accept = sum(1 for p in self.papers if p.accepted)
        return {
            "name": self.name,
            "metadata_path": str(self.metadata_path),
            "papers_dir": str(self.papers_dir) if self.papers_dir else None,
            "n": len(self.papers),
            "n_accept": n_accept,
            "n_reject": len(self.papers) - n_accept,
            "n_reviews": sum(p.n_reviewers for p in self.papers),
            "n_with_markdown": sum(1 for p in self.papers if p.has_markdown),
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


def parse_reviewers(official_values: Sequence[dict] | None) -> tuple[Reviewer, ...]:
    """Drop the empty ``{}`` placeholders and label the rest ``R1``…``Rn``."""
    out: list[Reviewer] = []
    for entry in official_values or ():
        if not entry:
            continue
        out.append(Reviewer(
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


def _stem_sort_key(stem: str) -> tuple[int, object]:
    return (0, int(stem)) if stem.isdigit() else (1, stem)


def load_corpus(
    *,
    metadata_path: Path | str = METADATA_PATH,
    papers_dir: Path | str | None = None,
    ids: Sequence[str] | None = None,
    limit: int | None = None,
    require_markdown: bool = False,
    name: str | None = None,
) -> Corpus:
    """Load the corpus, joining metadata to markdown by stem.

    ``require_markdown=False`` is the default *because mining needs reviews only*. Stages that
    genuinely need paper text either pass ``require_markdown=True`` or call
    ``Corpus.with_markdown()``; either way the excluded stems stay visible in
    ``missing_markdown`` rather than vanishing from the denominator.
    """
    metadata_path = Path(metadata_path)
    papers_dir = Path(papers_dir) if papers_dir else None

    entries = json.loads(metadata_path.read_text(encoding="utf-8"))
    by_stem = {Path(e["pdf_name"]).stem: e for e in entries}

    md_by_stem: dict[str, Path] = {}
    if papers_dir and papers_dir.is_dir():
        md_by_stem = {p.stem: p for p in sorted(papers_dir.rglob("*.md"))}

    wanted = list(ids) if ids else sorted(by_stem, key=_stem_sort_key)
    papers: list[Paper] = []
    missing: list[str] = []
    unknown: list[str] = []

    for stem in wanted:
        entry = by_stem.get(stem)
        if entry is None:
            unknown.append(stem)
            continue
        md_path = md_by_stem.get(stem)
        if md_path is None:
            missing.append(stem)
            if require_markdown:
                continue
        decision = str(entry.get("decision") or "")
        papers.append(Paper(
            stem=stem,
            paper_id=str(entry.get("paper_id", "")),
            title=str(entry.get("paper_title", "")),
            decision=decision,
            accepted="reject" not in decision.lower(),
            average_rating=_as_float(entry.get("average_rating")),
            markdown_path=md_path,
            reviewers=parse_reviewers(entry.get("official_values")),
        ))
        if limit is not None and len(papers) >= limit:
            break

    if unknown:
        raise KeyError(f"{len(unknown)} id(s) not in {metadata_path.name}: {unknown[:8]}")

    papers.sort(key=lambda p: _stem_sort_key(p.stem))
    return Corpus(
        name=name or (papers_dir.name if papers_dir else "metadata_300"),
        metadata_path=metadata_path,
        papers_dir=papers_dir,
        papers=tuple(papers),
        missing_markdown=tuple(sorted(missing, key=_stem_sort_key)),
    )


# ── CLI plumbing shared by every subcommand ───────────────────────────────────────

def add_corpus_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("corpus")
    g.add_argument("--metadata", type=Path, default=METADATA_PATH,
                   help="metadata_300.json (default: review_pipeline/data/)")
    g.add_argument("--papers-dir", type=Path, default=None,
                   help="directory of <stem>.md paper markdown (recursive)")
    g.add_argument("--ids", nargs="+", default=None, metavar="STEM",
                   help="restrict to these stems")
    g.add_argument("--limit", type=int, default=None, help="first N papers after filtering")


def corpus_from_args(args, **overrides) -> Corpus:
    kwargs = dict(
        metadata_path=args.metadata,
        papers_dir=args.papers_dir,
        ids=args.ids,
        limit=args.limit,
    )
    kwargs.update(overrides)
    return load_corpus(**kwargs)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_corpus_args(parser)
    parser.add_argument("--describe", action="store_true", help="print a summary and exit")
    args = parser.parse_args(argv)
    corpus = corpus_from_args(args)
    print(json.dumps(corpus.describe(), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
