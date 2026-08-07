"""The contamination boundary: the gold set must never reach the system.

The oracle is built from the paper's own peer reviews, which live on disk in
``review_pipeline/data/metadata_300.json``. A system that reads them scores perfectly and means
nothing. Three things could leak: a reviewer's quote, a gold work's title, or its arXiv id.

So every prompt the system sends is registered here and scanned before any metric is emitted,
and a hit **quarantines the paper** — its result is withheld from every denominator rather than
scored. Refusing is the only safe response: a contaminated result that is merely flagged still
ends up quoted in a table somewhere.

**Needles come only from admitted retrieval targets.** That is what keeps the scan from crying
wolf. A ``named_in_body`` gold is quarantined from scoring anyway, and its name legitimately
appears in the paper text the system reads — scanning for it would flag every honest run.

The scan is deliberately dumb: normalized substring containment, no fuzzy matching. A fuzzy
firewall has false positives, and a false positive here destroys real results.
"""
from __future__ import annotations

from typing import Iterable, Sequence

from novelty_rag.bench.goldset import target_from_dict

#: A needle shorter than this matches by accident. Titles are long; arXiv ids are exactly the
#: kind of short-but-unique string that is safe. Bare names are *not* scanned for the same
#: reason ``citations.MIN_NAME_CHARS`` exists — see :func:`needles_for`.
MIN_NEEDLE_CHARS = 12


def _normalize(text: str) -> str:
    """Lowercase alphanumerics. Absorbs whitespace, punctuation and OCR hyphenation."""
    return "".join(ch for ch in str(text or "").lower() if ch.isalnum())


def needles_for(record: dict) -> dict[str, list[str]]:
    """What must not appear in a prompt about this paper.

    Reviewer quotes are included in full: the system has no business seeing any part of a
    review, so unlike the title needles there is no "legitimately in the paper" exception.
    """
    titles: list[str] = []
    ids: list[str] = []
    for raw in record.get("targets") or []:
        if not target_from_dict(raw).is_retrieval_target:
            continue
        res = raw.get("resolution") or {}
        if len(_normalize(res.get("title"))) >= MIN_NEEDLE_CHARS:
            titles.append(str(res["title"]))
        if arxiv := str(res.get("arxiv_id") or "").strip():
            ids.append(arxiv)

    quotes = [
        a["quote"] for a in record.get("arguments") or []
        if len(_normalize(a.get("quote"))) >= MIN_NEEDLE_CHARS
    ]
    return {"gold_title": titles, "gold_arxiv_id": ids, "reviewer_quote": quotes}


class Firewall:
    """Registers every system prompt and decides which papers may be scored.

    Usage is one instance per run: ``fw.inspect(stem, prompt, where="query")`` at every call
    site that talks to a model, then ``fw.clean(stem)`` before scoring.
    """

    def __init__(self, records: dict[str, dict]) -> None:
        self._needles = {stem: needles_for(r) for stem, r in records.items()}
        self._normalized = {
            stem: [(kind, needle, _normalize(needle))
                   for kind, values in kinds.items() for needle in values]
            for stem, kinds in self._needles.items()
        }
        self.hits: list[dict] = []
        self.n_inspected = 0

    def inspect(self, stem: str, text: str, *, where: str = "") -> list[dict]:
        """Scan one prompt. Returns the hits, and remembers them."""
        self.n_inspected += 1
        haystack = _normalize(text)
        if not haystack:
            return []
        found = [
            {"stem": stem, "kind": kind, "where": where, "needle": needle[:120]}
            for kind, needle, normalized in self._normalized.get(stem, ())
            if normalized and normalized in haystack
        ]
        self.hits.extend(found)
        return found

    @property
    def quarantined(self) -> frozenset[str]:
        return frozenset(h["stem"] for h in self.hits)

    def clean(self, stem: str) -> bool:
        return stem not in self.quarantined

    def filter(self, stems: Iterable[str]) -> list[str]:
        """The stems that may be scored, in input order."""
        bad = self.quarantined
        return [s for s in stems if s not in bad]

    def report(self) -> dict:
        by_kind: dict[str, int] = {}
        for hit in self.hits:
            by_kind[hit["kind"]] = by_kind.get(hit["kind"], 0) + 1
        return {
            "n_prompts_inspected": self.n_inspected,
            "n_hits": len(self.hits),
            "n_quarantined_papers": len(self.quarantined),
            "quarantined": sorted(self.quarantined),
            "by_kind": dict(sorted(by_kind.items())),
            # Truncated: a leak of 400 needles is the same finding as a leak of 5, and the full
            # list would print the gold set into a run artifact — which is itself the leak.
            "examples": self.hits[:10],
        }


def assert_clean(report: dict, *, allow: Sequence[str] = ()) -> None:
    """Raise unless the run is scoreable. Called before metrics are written.

    ``allow`` exists for one case only: re-scoring a historical run whose contamination is
    already understood and documented. It is never set by the loop.
    """
    bad = set(report.get("quarantined") or ()) - set(allow)
    if bad:
        raise RuntimeError(
            f"contamination firewall: {len(bad)} paper(s) saw gold-set content and cannot be "
            f"scored: {sorted(bad)[:10]}. See the run's firewall block for the matched needles."
        )
