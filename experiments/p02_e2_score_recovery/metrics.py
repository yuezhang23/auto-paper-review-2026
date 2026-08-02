"""Turning recovered scores into a consistency measure.

Two quantities, and they answer different questions:

- **Consistency** ``1 - |recorded - recovered| / 9`` — how well the prose pins the number
  down. Reported per dimension and for the overall rating. Scaled so it is comparable across
  arms and reads on the same 0-1 axis as the rest of the project's measures.
- **Signed residual** ``recovered - recorded`` — the *direction*. Consistently negative means
  the review reads harsher than it scores, which is the mechanism behind leniency: a model
  writing a critical review and then attaching a generous number.

The signed number is the interesting one and the absolute one is the safe one, so both are
reported. Aggregates bootstrap over papers, matching every other rate in this project.
"""
from __future__ import annotations

from typing import Sequence

from experiments.common import stats as S
from experiments.common.corpus import DIMENSIONS

#: The rating scale both sides live on; the divisor that puts consistency on 0-1.
SCALE_SPAN = 9


def consistency(recorded: float | None, recovered: float | None) -> float | None:
    if recorded is None or recovered is None:
        return None
    return 1.0 - abs(float(recorded) - float(recovered)) / SCALE_SPAN


def paper_entry(recorded_rating: float | None, recorded_dims: dict[str, int] | None,
                recovered: dict) -> dict:
    """Per-paper consistency for one arm."""
    rec_dims = recovered.get("dimensions") or {}
    per_dim = {}
    for dim in DIMENSIONS:
        have = (recorded_dims or {}).get(dim)
        got = rec_dims.get(dim)
        per_dim[dim] = {
            "recorded": have, "recovered": got,
            "residual": (got - have) if (have is not None and got is not None) else None,
            "consistency": consistency(have, got),
        }
    dim_values = [d["consistency"] for d in per_dim.values() if d["consistency"] is not None]
    dim_residuals = [d["residual"] for d in per_dim.values() if d["residual"] is not None]

    return {
        "rating_recorded": recorded_rating,
        "rating_recovered": recovered.get("rating"),
        "rating_residual": ((recovered.get("rating") - recorded_rating)
                            if (recorded_rating is not None
                                and recovered.get("rating") is not None) else None),
        "rating_consistency": consistency(recorded_rating, recovered.get("rating")),
        "dimension_consistency": (sum(dim_values) / len(dim_values)) if dim_values else None,
        "dimension_residual": ((sum(dim_residuals) / len(dim_residuals))
                               if dim_residuals else None),
        "severity": recovered.get("severity"),
        "judge_confidence": recovered.get("confidence_in_recovery"),
        "dimensions": per_dim,
    }


def _values(per_paper: dict[str, dict], key: str) -> list[float]:
    return [e[key] for e in per_paper.values()
            if isinstance(e.get(key), (int, float))]


def summarize_arm(per_paper: dict[str, dict], *, n_boot: int = 1000, seed: int = 42) -> dict:
    recorded = _values(per_paper, "rating_recorded")
    recovered = _values(per_paper, "rating_recovered")
    out = {
        "n_papers": len(per_paper),
        "rating_consistency": S.bootstrap_mean(_values(per_paper, "rating_consistency"),
                                               n_boot=n_boot, seed=seed),
        "rating_residual": S.bootstrap_mean(_values(per_paper, "rating_residual"),
                                            n_boot=n_boot, seed=seed),
        "dimension_consistency": S.bootstrap_mean(_values(per_paper, "dimension_consistency"),
                                                  n_boot=n_boot, seed=seed),
        "dimension_residual": S.bootstrap_mean(_values(per_paper, "dimension_residual"),
                                               n_boot=n_boot, seed=seed),
        "judge_confidence": S.bootstrap_mean(_values(per_paper, "judge_confidence"),
                                             n_boot=n_boot, seed=seed),
        "rating_correlation": (S.pearson(recorded, recovered)
                               if len(recorded) == len(recovered) else None),
    }
    out["per_dimension"] = {
        dim: S.bootstrap_mean(
            [e["dimensions"][dim]["consistency"] for e in per_paper.values()
             if e.get("dimensions", {}).get(dim, {}).get("consistency") is not None],
            n_boot=n_boot, seed=seed)
        for dim in DIMENSIONS
    }
    return out


def worst_papers(per_paper: dict[str, dict], *, limit: int = 5) -> list[tuple[str, dict]]:
    """The papers whose prose least supports their scores — what a human should read first."""
    scored = [(stem, e) for stem, e in per_paper.items()
              if e.get("rating_consistency") is not None]
    scored.sort(key=lambda kv: kv[1]["rating_consistency"])
    return scored[:limit]


PAIRED_METRICS = (
    ("rating_consistency", "rating_consistency"),
    ("rating_residual", "rating_residual"),
    ("dimension_consistency", "dimension_consistency"),
    ("dimension_residual", "dimension_residual"),
)


def compare_arms(by_arm: dict[str, dict[str, dict]], base: str,
                 *, n_boot: int = 1000, seed: int = 42) -> dict:
    """Paired deltas against ``base`` — the only valid arm comparison at this sample size."""
    out: dict[str, dict] = {}
    base_papers = by_arm.get(base, {})
    for arm, per_paper in by_arm.items():
        if arm == base:
            continue
        shared = sorted(set(per_paper) & set(base_papers))
        deltas: dict = {"n_papers": len(shared)}
        for label, key in PAIRED_METRICS:
            a = [per_paper[s].get(key) for s in shared]
            b = [base_papers[s].get(key) for s in shared]
            deltas[f"delta_{label}"] = S.bootstrap_paired_delta(a, b, n_boot=n_boot, seed=seed)
        out[f"{arm}_vs_{base}"] = deltas
    return out
