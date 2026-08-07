"""Stage 5 of the oracle: could this work have anticipated the target at all?

Reviewers write months after submission, and they sometimes name work that postdates the paper
they are reviewing. Counting such a work as a retrieval target scores the system on returning
something it is *correctly forbidden* to return — and the pipeline really does forbid it, since
``review_pipeline/modules/shared/cutoff.py`` gates retrieval on the submission date.

**Leakage in the oracle is worse than leakage in the pool**, because it is unfalsifiable from
outside: a system that scored 0 on such a target would look broken rather than correct.

This is a thin wrapper over the shared ``cutoff`` module rather than a second implementation.
That module resolves one date per paper by a fixed precedence — recorded, explicit, the target's
own arXiv ``published``, ``max(venue_floor, bibliography_floor + 3mo)``, venue, then no filtering
— and it may only ever *loosen* the venue floor from the bibliography, never tighten it. A second
implementation here would disagree with the pipeline about which candidates are eligible, and the
benchmark would then be measuring the disagreement.

Everything fails open. An unresolvable date is ``unknown``, never a guess, and ``unknown`` is
reported as its own bucket rather than folded into ``eligible``.
"""
from __future__ import annotations

from typing import Sequence

#: The corpus is ICLR 2026 submissions. Passed to ``cutoff.resolve_cutoff`` as the venue floor.
VENUE = "ICLR"


def resolve_for_paper(*, reference_arxiv_ids: Sequence[str] = (), venue: str = VENUE,
                      explicit_date: str | None = None):
    """The submission cutoff for one target paper, as a ``cutoff.Cutoff``.

    We deliberately do **not** pass ``paper_metadata``: this corpus's papers are OpenReview
    submissions and the arXiv posting we could find for one is often a *later* version, whose
    ``published`` would move the cutoff forward and admit work the submission could not have
    known. The bibliography floor plus the venue deadline is the honest pair of bounds here.
    """
    from review_pipeline.modules.shared import cutoff as cutoff_mod

    return cutoff_mod.resolve_cutoff(
        reference_arxiv_ids=list(reference_arxiv_ids),
        venue=venue,
        explicit_date=explicit_date,
    )


def classify(resolution: dict, cutoff) -> tuple[str, dict]:
    """``eligible`` / ``concurrent`` / ``unknown`` for one resolved gold work.

    Two probes, cheapest and most exact first. The arXiv id's ``YYMM`` is assigned at v1
    submission and never changes, so it is an exact fact about when the work first appeared —
    strictly better than a ``published`` field that may reflect a later journal version.
    """
    evidence = {"cutoff": cutoff.describe() if cutoff is not None else "", "probe": ""}
    if cutoff is None or not cutoff.enforced:
        # No resolvable cutoff means no filtering anywhere in this repo. Calling everything
        # eligible would be a guess; ``unknown`` says what we actually know.
        evidence["probe"] = "no_cutoff"
        return "unknown", evidence

    arxiv_id = str(resolution.get("arxiv_id") or "").strip()
    if arxiv_id:
        evidence["probe"] = "arxiv_id"
        return ("concurrent" if cutoff.excludes_arxiv_id(arxiv_id) else "eligible"), evidence

    published = str(resolution.get("published") or "").strip()
    if published:
        evidence["probe"] = "published"
        return ("concurrent" if cutoff.excludes_published(published) else "eligible"), evidence

    evidence["probe"] = "no_date"
    return "unknown", evidence


def summarize(statuses: Sequence[str]) -> dict:
    counts: dict[str, int] = {}
    for s in statuses:
        counts[s] = counts.get(s, 0) + 1
    return {"n": len(statuses), "by_status": dict(sorted(counts.items()))}
