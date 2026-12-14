"""Stage 2 of the oracle: stratify each paper by what its committee did with the objection.

No LLM. Everything here is arithmetic over the mined arguments and the reviewers' own numbers,
which is the point — a stratum assigned by a model would be a second opinion about the reviews
rather than a fact about them.

**Only verified arguments count.** An argument whose quote could not be located in the
reviewer's text is the miner's paraphrase; letting it stratify a paper would let miner error
decide which cell of the benchmark a paper lands in.

**Consensus is stratified, never weighted.** Weighting bakes a prior into the metric and makes
it un-auditable. This repo already measured that 173 of 334 committee issues came from exactly
one reviewer, so ``solo`` is reported *beside* ``plural``, never folded into it.

**Decisiveness comes from a within-paper contrast, not a hand-set threshold.** The one
quantity that is not derived from the data is the size of a meaningful rating gap — and even
that is taken from the scale itself: ICLR-2026 ratings move in steps of 2.0 (see
``corpus.RATING_LEVELS``, measured over all 1177 reviews), so "at least one full step lower" is
a property of the instrument rather than a number chosen to make the strata look balanced.
"""
from __future__ import annotations

from statistics import mean
from typing import Sequence

from novelty_rag.core.corpus import RATING_LEVELS, Paper

#: One step of the actual rating scale: 2.0. Derived, not chosen.
RATING_STEP = RATING_LEVELS[1] - RATING_LEVELS[0]


def _objecting_reviews(mined: dict) -> set[str]:
    """review_ids that raised a *verified* novelty objection."""
    return {
        a["review_id"] for a in mined.get("arguments") or []
        if a.get("quote_verified") and a.get("polarity") == "objection"
    }


def _praising_reviews(mined: dict) -> set[str]:
    return {
        a["review_id"] for a in mined.get("arguments") or []
        if a.get("quote_verified") and a.get("polarity") == "strength"
    }


def consensus_tier(n_objecting: int, n_reviewers: int) -> str:
    """``none`` / ``solo`` / ``plural`` / ``majority``.

    ``majority`` is a strict majority of the *whole* committee, not of those who mentioned
    novelty — a 2-of-6 objection is not a majority view just because the other four were silent.
    """
    if n_objecting <= 0:
        return "none"
    if n_objecting == 1:
        return "solo"
    return "majority" if n_reviewers and n_objecting * 2 > n_reviewers else "plural"


def decisiveness(paper: Paper, objecting: set[str]) -> dict:
    """Did the objection plausibly drive the outcome?

    Returns the tier *and* the numbers behind it, so a reader can disagree with the rule without
    re-deriving the inputs. That matters here: ``NEG_OVERRULED`` — the committee heard a novelty
    objection and accepted anyway — is the most informative cell in the corpus, and it is exactly
    the one a reader is most likely to want to audit.
    """
    obj = [r.rating for r in paper.reviewers if r.review_id in objecting and r.rating is not None]
    non = [r.rating for r in paper.reviewers
           if r.review_id not in objecting and r.rating is not None]

    detail = {
        "n_objecting": len(obj),
        "n_non_objecting": len(non),
        "mean_rating_objecting": round(mean(obj), 3) if obj else None,
        "mean_rating_non_objecting": round(mean(non), 3) if non else None,
        "gap": None,
        "rating_step": RATING_STEP,
    }
    if obj and non:
        detail["gap"] = round(mean(obj) - mean(non), 3)

    if not objecting:
        detail["tier"] = "not_applicable"
    elif paper.accepted:
        detail["tier"] = "overruled"
    elif not obj:
        # Objection raised but the objectors left no rating: the contrast is unavailable, so we
        # decline to claim one rather than defaulting to the flattering answer.
        detail["tier"] = "raised_only"
    elif not non:
        # The whole committee objected and the paper was rejected. There is no contrast to
        # compute because there is no dissent to contrast against.
        detail["tier"] = "decisive"
    elif detail["gap"] is not None and detail["gap"] <= -RATING_STEP:
        detail["tier"] = "decisive"
    else:
        detail["tier"] = "contributing"
    return detail


_STRATUM_BY_TIER = {
    "decisive": "NEG_DECISIVE",
    "contributing": "NEG_CONTRIBUTING",
    "overruled": "NEG_OVERRULED",
    "raised_only": "NEG_CONTRIBUTING",
}


def stratum(paper: Paper, objecting: set[str], praising: set[str], tier: str) -> str:
    """Which of the six cells this paper occupies.

    Order matters: an objection outranks praise, because a paper whose committee split on
    novelty belongs in the negative strata — that split is the phenomenon, and filing it under
    ``POS_STRENGTH`` because someone also said something nice would empty the interesting cells.
    """
    if objecting:
        return _STRATUM_BY_TIER.get(tier, "NEG_CONTRIBUTING")
    if praising:
        return "POS_STRENGTH"
    return "CTRL_ACCEPT" if paper.accepted else "CTRL_REJECT"


def label_paper(paper: Paper, mined: dict) -> dict:
    """The full label block for one paper. Pure; no network, no model."""
    objecting = _objecting_reviews(mined)
    praising = _praising_reviews(mined)
    tier_detail = decisiveness(paper, objecting)
    return {
        "stem": paper.stem,
        "n_reviewers": paper.n_reviewers,
        "n_objecting": len(objecting),
        "n_praising": len(praising),
        "objecting_review_ids": sorted(objecting),
        "consensus_tier": consensus_tier(len(objecting), paper.n_reviewers),
        "decisiveness": tier_detail,
        "stratum": stratum(paper, objecting, praising, tier_detail["tier"]),
    }


def split_for(stem: str, *, test_fraction: float = 0.3, seed: int = 20260806) -> str:
    """``dev`` or ``test``, assigned by a seeded hash of the stem.

    Hashed rather than stored so the split cannot drift as papers are added: paper 585 is in the
    same half whether the corpus holds 5 papers or 300, and adding your next 25 markdown files
    cannot silently reshuffle a set the loop has already been hill-climbing against. Python's
    ``hash()`` is salted per process and would give a different answer every run, so this uses
    blake2b explicitly.
    """
    import hashlib

    digest = hashlib.blake2b(f"{seed}:{stem}".encode("utf-8"), digest_size=8).digest()
    return "test" if (int.from_bytes(digest, "big") % 1000) < int(test_fraction * 1000) else "dev"


def summarize(labels: Sequence[dict]) -> dict:
    """Counts per stratum and per consensus tier, for the report and the dry run."""
    strata: dict[str, int] = {}
    tiers: dict[str, int] = {}
    for row in labels:
        strata[row["stratum"]] = strata.get(row["stratum"], 0) + 1
        tiers[row["consensus_tier"]] = tiers.get(row["consensus_tier"], 0) + 1
    return {
        "n_papers": len(labels),
        "by_stratum": dict(sorted(strata.items())),
        "by_consensus": dict(sorted(tiers.items())),
    }
