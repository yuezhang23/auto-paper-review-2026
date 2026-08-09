"""When was the target paper written, and what could therefore have anticipated it?

Retrieval had no answer to this, so it returned work from the future. Measured over the 12
papers in ``eval/out/retrieval_overlap.json``, **15 of 120 retrieved papers (12%) postdate the
target's submission**, on 9 of the 12 papers. Paper 585's single highest-ranked hit — relevance
10/10, the first thing an originality reviewer would read — is ``2604.13997``, posted seven
months after 585 was submitted. Paper 575 retrieved its own later arXiv posting. Judged against
that pool, a paper can be anticipated by work that did not exist when it was written.

The date is a **per-paper** fact, so this resolves one rather than assuming a corpus-wide
constant. That distinction is not theoretical: paper 9 in the samples corpus cites
``arXiv:2512.12622``, a December-2025 preprint, so a single ICLR-2026 cutoff of 2025-10-08
would be wrong for it.

Precedence, and why the order is this way
-----------------------------------------
``recorded`` → ``explicit`` → the target's own arXiv ``published`` → bibliography → venue →
**no filtering at all**.

The bibliography is the interesting case. The newest work a paper cites proves it was written
*at least* that late — it is a **lower bound**, and it is badly biased low, because a paper
cites what existed when its literature review was written, not when it was submitted. Measured
against the ICLR-2026 truth across the 8 samples, the bibliography floor lands
``0, 1, 2, 2, 8, 11, 14, 19`` months early. Used on its own it would move up to 19 months of
genuine prior work into ``excluded_later`` — silently, and in the direction that makes papers
look *more* novel than they are.

So the bibliography may only ever **loosen** a known venue cutoff, never tighten it:
``max(venue_cutoff, bib_floor + slack)``. The venue table is a floor of last resort; the paper's
own dates still decide, and when the paper's evidence says it is newer than the venue would
suggest, the paper wins.

Everything here **fails open.** An unresolvable date means no filtering, not a guessed one — an
over-strict cutoff hides real prior work and nothing downstream can tell that happened.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

#: Submission cutoffs by venue — the point after which a work cannot have anticipated the
#: target. Only ever consulted as a *floor* (see the module docstring), so a missing or slightly
#: wrong entry loosens the filter rather than breaking it. ICLR 2026's abstract deadline was
#: late September 2025; a fortnight of slack absorbs arXiv/venue date skew.
VENUE_CUTOFF: dict[str, str] = {
    "ICLR2026": "2025-10-08",
    "ICLR": "2025-10-08",
}

#: Below this many resolvable arXiv ids the bibliography is not a usable clock — a handful of
#: ids says more about how the authors format citations than about when they wrote.
MIN_REF_IDS = 8

#: A newest-id this far clear of the next-newest is treated as an outlier and trimmed. Paper 9's
#: ``arXiv:2512.12622`` sits four months past its next-newest reference and is an OCR digit
#: error; one trim removes it without percentile machinery that would also discard real signal.
OUTLIER_GAP_MONTHS = 3

#: Added to the bibliography floor. Covers the gap between "the literature review was finished"
#: and "the paper was submitted".
BIB_SLACK_MONTHS = 3

_ARXIV_NEW = re.compile(r"\b(\d{2})(\d{2})\.\d{4,5}\b")
_ARXIV_OLD = re.compile(r"\b[a-z][a-z-]+(?:\.[A-Z]{2})?/(\d{2})(\d{2})\d{3}\b")


#: Two-digit arXiv years above this belong to the 1900s. arXiv began in 1991 (``9107``) and
#: switched to the new id scheme in April 2007 (``0704``), so nothing between 08 and 90 is
#: ambiguous. Without this pivot ``hep-th/9901001`` (January 1999) sorts *after* a 2025 cutoff
#: and every pre-2000 paper is excluded as "published in the future".
_CENTURY_PIVOT = 90


def arxiv_id_month(arxiv_id: str) -> int | None:
    """``'2604.13997'`` → the absolute month index for April 2026.

    Old-style ids work too: ``'hep-th/9901001'`` → January **1999**, not 2099.

    An arXiv id's ``YYMM`` is assigned at **v1 submission** and never changes across versions,
    so this is the exact submission month, not an estimate. That is what makes the id-prefix
    pre-filter in retrieval exact and free.
    """
    text = (arxiv_id or "").strip()
    match = _ARXIV_NEW.search(text) or _ARXIV_OLD.search(text)
    if not match:
        return None
    yy, mm = int(match.group(1)), int(match.group(2))
    if not 1 <= mm <= 12:
        return None
    return _month_index(1900 + yy if yy > _CENTURY_PIVOT else 2000 + yy, mm)


def _month_index(year: int, month: int) -> int:
    return year * 12 + (month - 1)


def _month_end(months: int) -> str:
    """An absolute month index → the ISO date of its last day."""
    year, mm = divmod(months, 12)
    mm += 1
    return f"{year:04d}-{mm:02d}-{calendar.monthrange(year, mm)[1]:02d}"


@dataclass(frozen=True)
class Cutoff:
    """A resolved submission cutoff, with enough provenance to argue with it.

    ``date == ""`` means *do not filter*. Every partition helper below is a pass-through in that
    state, so an unresolvable date degrades to exactly today's behaviour and never to a guess.
    """

    date: str = ""
    source: str = "none"        # recorded|explicit|arxiv_metadata|bibliography+venue|
                                # bibliography|venue_table|none
    confidence: str = "none"    # high|medium|low|none
    evidence: dict = field(default_factory=dict)

    @property
    def enforced(self) -> bool:
        return bool(self.date)

    def excludes_published(self, published: str) -> bool:
        """Is this work too new to have anticipated the target?

        An **unknown date is eligible.** Excluding on missing metadata would silently drop older
        works whose date merely failed to resolve, which is a worse error than admitting a few
        undated ones the judge can still assess on content. Same contract as the novelty gate's
        ``_published_after``, deliberately.
        """
        stamp = (published or "").strip()
        return self.enforced and bool(stamp) and stamp > self.date

    def excludes_arxiv_id(self, arxiv_id: str) -> bool:
        """Same question, answered from the id alone — no metadata call needed."""
        if not self.enforced:
            return False
        month = arxiv_id_month(arxiv_id)
        if month is None:
            return False
        return month > _month_index(int(self.date[:4]), int(self.date[5:7]))

    def to_json(self) -> dict:
        return {"date": self.date, "source": self.source,
                "confidence": self.confidence, "evidence": self.evidence}

    @classmethod
    def from_json(cls, payload: dict | None) -> "Cutoff":
        if not isinstance(payload, dict) or not payload.get("date"):
            return cls()
        return cls(date=str(payload["date"]), source=str(payload.get("source") or "recorded"),
                   confidence=str(payload.get("confidence") or "medium"),
                   evidence=payload.get("evidence") or {})

    def describe(self) -> str:
        if not self.enforced:
            return "no cutoff (retrieval unfiltered by date)"
        return f"{self.date} (from {self.source}, {self.confidence} confidence)"


def bibliography_floor(arxiv_ids: Iterable[str]) -> tuple[int | None, dict]:
    """The newest month the paper could possibly have cited, plus the evidence for it.

    Returns ``(month_index | None, evidence)``. ``None`` whenever the bibliography cannot
    support a claim — too few ids, or none parseable — because a wrong clock is worse than no
    clock here.
    """
    ids = [i for i in arxiv_ids if i]
    months = sorted({m for m in (arxiv_id_month(i) for i in ids) if m is not None})
    evidence: dict[str, Any] = {"n_ids": len(ids), "n_distinct_months": len(months)}
    if len(ids) < MIN_REF_IDS or not months:
        evidence["reason"] = "too_few_ids" if len(ids) < MIN_REF_IDS else "no_parseable_ids"
        return None, evidence

    evidence["max_yymm"] = _yymm(months[-1])
    if len(months) >= 2 and months[-1] - months[-2] > OUTLIER_GAP_MONTHS:
        evidence["trimmed_yymm"] = _yymm(months.pop())
    evidence["floor_yymm"] = _yymm(months[-1])
    return months[-1], evidence


def _yymm(month: int) -> str:
    """An absolute month index back to the ``YYMM`` an arXiv id would show. For evidence only."""
    year, mm = divmod(month, 12)
    return f"{year % 100:02d}{mm + 1:02d}"


def resolve_cutoff(
    *,
    paper_metadata: dict | None = None,
    reference_arxiv_ids: Iterable[str] | None = None,
    venue: str | None = None,
    explicit_date: str | None = None,
    recorded: dict | None = None,
    slack_months: int = BIB_SLACK_MONTHS,
) -> Cutoff:
    """Resolve one paper's submission cutoff. Pure — same inputs, same answer, no I/O.

    Purity is what lets the pipeline and ``p01_e2_novelty_gate`` agree without coordinating:
    given the same paper they compute the same cutoff, and ``recorded`` covers the asymmetric
    case where one of them knew the arXiv id and the other did not.
    """
    replayed = Cutoff.from_json(recorded)
    if replayed.enforced:
        return replayed

    if (explicit_date or "").strip():
        return Cutoff(date=explicit_date.strip(), source="explicit", confidence="high",
                      evidence={"given": explicit_date.strip()})

    published = ((paper_metadata or {}).get("published") or "").strip()
    if published:
        # No slack: work posted after the target's own v1 is concurrent at best, and
        # ``excluded_later`` reports it rather than hiding it.
        return Cutoff(date=published, source="arxiv_metadata", confidence="high",
                      evidence={"target_published": published})

    venue_date = VENUE_CUTOFF.get((venue or "").replace(" ", "").upper()) or \
        VENUE_CUTOFF.get((venue or "").strip())
    floor, evidence = bibliography_floor(reference_arxiv_ids or ())
    evidence["slack_months"] = slack_months
    evidence["venue_cutoff"] = venue_date or ""

    if floor is not None:
        bib_date = _month_end(floor + slack_months)
        if venue_date:
            # The bibliography may only loosen. See the module docstring: used to tighten, it
            # lands up to 19 months early and quietly discards real prior work.
            chosen = max(venue_date, bib_date)
            evidence["bibliography_date"] = bib_date
            return Cutoff(date=chosen, source="bibliography+venue", confidence="medium",
                          evidence=evidence)
        return Cutoff(date=bib_date, source="bibliography", confidence="low", evidence=evidence)

    if venue_date:
        return Cutoff(date=venue_date, source="venue_table", confidence="medium",
                      evidence=evidence)

    return Cutoff(evidence=evidence)


def partition_ids(ids: Iterable[str], cutoff: Cutoff) -> tuple[list[str], list[str]]:
    """``(eligible, later)`` from arXiv id strings alone. No network, no metadata."""
    eligible, later = [], []
    for arxiv_id in ids:
        (later if cutoff.excludes_arxiv_id(arxiv_id) else eligible).append(arxiv_id)
    return eligible, later


def partition_metadata(
    metadata: dict[str, dict], cutoff: Cutoff,
) -> tuple[dict[str, dict], list[dict]]:
    """``(eligible, later_rows)`` using the authoritative ``published`` date.

    The guarantee behind the id pre-filter. Catches a v1 that predates its id month, rows whose
    date came from a year-only Semantic Scholar fallback, and cited references whose id was
    written down wrong in the bibliography.
    """
    eligible: dict[str, dict] = {}
    later: list[dict] = []
    for arxiv_id, meta in (metadata or {}).items():
        if cutoff.excludes_published((meta or {}).get("published", "")):
            later.append({"arxiv_id": arxiv_id, "title": (meta or {}).get("title", ""),
                          "published": (meta or {}).get("published", ""),
                          "stage": "metadata"})
        else:
            eligible[arxiv_id] = meta
    return eligible, later
