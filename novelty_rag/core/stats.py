"""Uncertainty-bearing statistics. No bare point estimates leave this module.

A trimmed port of ``experiments/common/stats.py``, carrying the estimators this package uses
and dropping the correlation / Steiger / Benjamini-Hochberg machinery it does not. Two
additions the original lacks, both needed here: ``cohens_kappa`` (for gold-set mining
reliability — agreement on a boolean label between two mining passes) and ``roc_auc`` (for the
secondary discrimination metric).

Two choices carried over verbatim, because they are load-bearing:

- **Rates bootstrap over papers, not items.** The ~2.8 gold prior works inside one paper are
  correlated — they came from the same reviewers arguing about the same contribution — so
  resampling items would narrow the interval roughly two-fold and overstate every result.
- **Comparisons are paired.** At n≈50 two independent 95% intervals overlap even when the
  paired difference clearly does not. The loop's keep/discard rule reads a *paired* interval
  for exactly this reason.

The bootstrap is the only source of randomness in the package, and its seed is frozen in
``bench/`` rather than exposed as a policy field — a tunable seed is the purest way to make the
test easier.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence, TypedDict

import numpy as np

DEFAULT_BOOTSTRAP = 2000
DEFAULT_SEED = 42

#: Below this many resampling units an estimate is flagged rather than hidden — an effect size
#: with a wide interval is information; a suppressed one is not.
UNDERPOWERED_FLOOR = 10


class Estimate(TypedDict, total=False):
    value: float | None
    ci_low: float | None
    ci_high: float | None
    n: int
    method: str
    p: float | None
    underpowered: bool


def _estimate(value, ci, n, method, p=None, *, floor=UNDERPOWERED_FLOOR) -> Estimate:
    lo, hi = (None, None) if ci is None else (float(ci[0]), float(ci[1]))
    return Estimate(
        value=None if value is None else float(value),
        ci_low=lo, ci_high=hi, n=int(n), method=method,
        p=None if p is None else float(p),
        underpowered=n < floor,
    )


def _percentile_ci(samples: np.ndarray, alpha: float = 0.05) -> tuple[float, float] | None:
    samples = samples[np.isfinite(samples)]
    if samples.size == 0:
        return None
    return (float(np.percentile(samples, 100 * alpha / 2)),
            float(np.percentile(samples, 100 * (1 - alpha / 2))))


def excludes_zero(est: Estimate) -> bool:
    """Whether an estimate's interval is entirely on one side of zero.

    The loop's keep rule reads this rather than comparing point estimates. An interval that
    straddles zero at this sample size is not evidence of anything, and treating a positive
    point estimate as an improvement is how a small-n loop hill-climbs noise.
    """
    lo, hi = est.get("ci_low"), est.get("ci_high")
    if lo is None or hi is None:
        return False
    return lo > 0.0 or hi < 0.0


def bootstrap_rate(
    per_paper: Sequence[tuple[int, int]],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
) -> Estimate:
    """A pooled ratio ``sum(k)/sum(n)`` with a **paper-clustered** bootstrap CI.

    ``per_paper`` is ``[(hits, total), ...]``, one tuple per paper. The reported ``n`` is the
    number of *items* so denominators stay visible, but the resampling unit is the paper.
    """
    pairs = [(int(k), int(t)) for k, t in per_paper if t > 0]
    total_k = sum(k for k, _ in pairs)
    total_n = sum(t for _, t in pairs)
    if total_n == 0:
        return _estimate(None, None, 0, "bootstrap-paper", floor=1)

    value = total_k / total_n
    if len(pairs) < 2:
        return _estimate(value, None, total_n, "bootstrap-paper")

    rng = np.random.default_rng(seed)
    ks = np.array([k for k, _ in pairs], dtype=float)
    ns = np.array([t for _, t in pairs], dtype=float)
    idx = rng.integers(0, len(pairs), size=(n_boot, len(pairs)))
    num = ks[idx].sum(axis=1)
    den = ns[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        samples = np.where(den > 0, num / den, np.nan)
    return _estimate(value, _percentile_ci(samples, alpha), total_n, f"bootstrap-paper-{n_boot}")


def bootstrap_mean(
    values: Sequence[float],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
    stat: Callable[[np.ndarray], float] = np.mean,
) -> Estimate:
    """Mean (or any statistic) of per-paper values, bootstrapped over papers.

    This is the *macro* average — each paper counts once regardless of how many gold items it
    carries. The headline recall metric uses this rather than ``bootstrap_rate`` so that one
    paper with 8 golds cannot dominate seven papers with one each.
    """
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return _estimate(None, None, 0, "bootstrap-mean", floor=1)
    value = float(stat(arr))
    if arr.size < 2:
        return _estimate(value, None, arr.size, "bootstrap-mean")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    samples = np.apply_along_axis(stat, 1, arr[idx])
    return _estimate(value, _percentile_ci(samples, alpha), arr.size, f"bootstrap-mean-{n_boot}")


def bootstrap_paired_delta(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
) -> Estimate:
    """Mean of ``a - b`` over paired observations, with a bootstrap CI and a sign-test p.

    ``a`` and ``b`` must be aligned per paper. This is what the loop reads to decide keep or
    discard: same papers, same upstream caches, so the only difference is the policy.
    """
    pairs = [(x, y) for x, y in zip(a, b)
             if x is not None and y is not None and np.isfinite(x) and np.isfinite(y)]
    if not pairs:
        return _estimate(None, None, 0, "bootstrap-paired", floor=1)
    deltas = np.array([x - y for x, y in pairs], dtype=float)
    value = float(deltas.mean())
    p = sign_test(deltas)
    if deltas.size < 2:
        return _estimate(value, None, deltas.size, "bootstrap-paired", p)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, deltas.size, size=(n_boot, deltas.size))
    samples = deltas[idx].mean(axis=1)
    return _estimate(value, _percentile_ci(samples, alpha), deltas.size,
                     f"bootstrap-paired-{n_boot}", p)


def bootstrap_paired_rate_delta(
    a: Sequence[tuple[int, int]],
    b: Sequence[tuple[int, int]],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
) -> Estimate:
    """Difference of two pooled rates, resampling the *same* papers for both arms."""
    pairs = [(ka, na, kb, nb) for (ka, na), (kb, nb) in zip(a, b) if na > 0 and nb > 0]
    if not pairs:
        return _estimate(None, None, 0, "bootstrap-paired-rate", floor=1)
    arr = np.asarray(pairs, dtype=float)
    value = float(arr[:, 0].sum() / arr[:, 1].sum() - arr[:, 2].sum() / arr[:, 3].sum())
    if len(pairs) < 2:
        return _estimate(value, None, len(pairs), "bootstrap-paired-rate")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pairs), size=(n_boot, len(pairs)))
    sums = arr[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        samples = sums[:, 0] / sums[:, 1] - sums[:, 2] / sums[:, 3]
    per_paper_delta = arr[:, 0] / arr[:, 1] - arr[:, 2] / arr[:, 3]
    return _estimate(value, _percentile_ci(samples, alpha), len(pairs),
                     f"bootstrap-paired-rate-{n_boot}", sign_test(per_paper_delta))


def sign_test(deltas: Sequence[float]) -> float | None:
    """Two-sided exact binomial sign test on non-zero paired differences."""
    arr = np.asarray(
        [d for d in deltas if d is not None and np.isfinite(d) and d != 0], dtype=float
    )
    n = arr.size
    if n == 0:
        return None
    k = int((arr > 0).sum())
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1))
    return float(min(1.0, 2.0 * tail / (2 ** n)))


def cohens_kappa(a: Sequence[bool | int], b: Sequence[bool | int]) -> Estimate:
    """Chance-corrected agreement between two labellings of the same items.

    Used for gold-set mining reliability: re-mine the dev split and compare the
    ``novelty_concern`` boolean. Raw agreement is misleading when a label is skewed — if 80% of
    papers carry a novelty objection, two raters who both always answer "yes" agree 80% of the
    time and have learned nothing. Kappa is 0 there.
    """
    pairs = [(bool(x), bool(y)) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if n == 0:
        return _estimate(None, None, 0, "cohens-kappa", floor=1)
    both_yes = sum(1 for x, y in pairs if x and y)
    both_no = sum(1 for x, y in pairs if not x and not y)
    p_observed = (both_yes + both_no) / n
    a_yes = sum(1 for x, _ in pairs if x) / n
    b_yes = sum(1 for _, y in pairs if y) / n
    p_expected = a_yes * b_yes + (1 - a_yes) * (1 - b_yes)
    if math.isclose(p_expected, 1.0):
        # Both raters were unanimous and identical: agreement is perfect but kappa is
        # undefined (0/0). Say so rather than reporting a 0 that reads as "no agreement".
        return _estimate(None, None, n, "cohens-kappa-undefined")
    return _estimate((p_observed - p_expected) / (1 - p_expected), None, n, "cohens-kappa")


def jaccard(a: Sequence[str], b: Sequence[str]) -> float | None:
    """``|A ∩ B| / |A ∪ B|`` — set agreement between two passes' gold target sets."""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return None
    return len(sa & sb) / len(sa | sb)


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> Estimate:
    """AUC via the Mann-Whitney U identity, with proper mid-rank handling for ties.

    Ties matter here: a system that answers ``unclear`` for most papers produces many identical
    scores, and counting a tie as a win would inflate AUC toward 1. Mid-ranks give a tie 0.5,
    which is the correct "no information" contribution.
    """
    pairs = [(float(s), int(l)) for s, l in zip(scores, labels)
             if s is not None and l is not None and np.isfinite(s)]
    pos = [s for s, l in pairs if l == 1]
    neg = [s for s, l in pairs if l == 0]
    if not pos or not neg:
        return _estimate(None, None, len(pairs), "roc-auc-degenerate", floor=1)
    arr = np.asarray([s for s, _ in pairs], dtype=float)
    order = arr.argsort()
    ranks = np.empty_like(arr)
    ranks[order] = np.arange(1, arr.size + 1, dtype=float)
    # Average ranks within each tied group.
    _, inverse, counts = np.unique(arr, return_inverse=True, return_counts=True)
    sums = np.zeros(counts.size)
    np.add.at(sums, inverse, ranks)
    ranks = (sums / counts)[inverse]
    labels_arr = np.asarray([l for _, l in pairs])
    n_pos, n_neg = len(pos), len(neg)
    u = ranks[labels_arr == 1].sum() - n_pos * (n_pos + 1) / 2
    return _estimate(u / (n_pos * n_neg), None, len(pairs), "roc-auc-mannwhitney")


def permutation_test(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    n_perm: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> float | None:
    """Two-sided permutation p for an AUC, shuffling labels."""
    observed = roc_auc(scores, labels).get("value")
    if observed is None:
        return None
    labels_arr = np.asarray([int(l) for l in labels])
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        est = roc_auc(scores, rng.permutation(labels_arr))
        null[i] = est.get("value") or 0.5
    extreme = int((np.abs(null - 0.5) >= abs(observed - 0.5)).sum())
    return float((extreme + 1) / (n_perm + 1))


def min_detectable_delta(n: int, sd: float, *, alpha: float = 0.05, power: float = 0.80) -> float | None:
    """The smallest paired mean difference resolvable at ``n`` papers.

    Printed in every report and in ``PROGRAM.md``. The loop's stopping criterion is "no untried
    idea has an expected effect above this", not "no improvement" — below the floor the loop is
    measuring itself rather than the system.
    """
    if n < 2 or sd <= 0:
        return None
    # Normal approximation: (z_{1-α/2} + z_{power}) · sd / √n
    return float((1.959964 + 0.8416212) * sd / math.sqrt(n))
