"""Uncertainty-bearing statistics. No bare point estimates leave this module.

At n=22 papers almost nothing is significant, so every number is reported as an
:class:`Estimate` — ``{value, ci_low, ci_high, n, method, p}`` — and the report generators
tag anything underpowered.

Two choices worth stating:

- **Rates bootstrap over papers, not issues.** The ~12 canonical issues inside one paper
  are highly correlated, so resampling issues would understate the CI roughly two-fold.
  This matches DeepReviewer 2.0's "95% paper-level bootstrap, 1000 resamples".
- **Arm comparisons are paired.** Two independent 95% CIs of width ±0.07 overlap even when
  the paired difference is clearly non-zero, so the arm-vs-arm number is always a paired
  bootstrap over the same papers, plus a sign test.

Everything is closed-form or numpy — no statsmodels dependency.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence, TypedDict

import numpy as np

DEFAULT_BOOTSTRAP = 1000
DEFAULT_SEED = 42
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


def bootstrap_rate(
    per_paper: Sequence[tuple[int, int]],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
) -> Estimate:
    """A ratio ``sum(k)/sum(n)`` with a **paper-clustered** bootstrap CI.

    ``per_paper`` is ``[(covered, total), ...]``, one tuple per paper. The reported ``n``
    is the number of *items* (issues) so denominators stay visible, but the resampling unit
    is the paper.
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
    return _estimate(value, _percentile_ci(samples, alpha), total_n,
                     f"bootstrap-paper-{n_boot}")


def bootstrap_mean(
    values: Sequence[float],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
    stat: Callable[[np.ndarray], float] = np.mean,
) -> Estimate:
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

    This is the correct arm-vs-arm comparison: same papers, same upstream context.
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
    arr = np.asarray([d for d in deltas if d is not None and np.isfinite(d) and d != 0], dtype=float)
    n = arr.size
    if n == 0:
        return None
    k = int((arr > 0).sum())
    # Two-sided: sum the tail at least as extreme as observed.
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1))
    p = 2.0 * tail / (2 ** n)
    return float(min(1.0, p))


# ── correlations ──────────────────────────────────────────────────────────────────

def _clean_pairs(x: Sequence[float], y: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    pairs = [(a, b) for a, b in zip(x, y)
             if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)]
    if not pairs:
        return np.array([]), np.array([])
    arr = np.asarray(pairs, dtype=float)
    return arr[:, 0], arr[:, 1]


def _fisher_ci(r: float, n: int, alpha: float = 0.05) -> tuple[float, float] | None:
    # A near-perfect r is degenerate: atanh diverges and the interval collapses onto the
    # point estimate. The tolerance matters — scipy returns 0.9999999999999986 for r=1.
    if n < 4 or abs(r) >= 1.0 - 1e-9:
        return None
    z = math.atanh(r)
    se = 1.0 / math.sqrt(n - 3)
    crit = 1.959963984540054 if abs(alpha - 0.05) < 1e-9 else _norm_ppf(1 - alpha / 2)
    return math.tanh(z - crit * se), math.tanh(z + crit * se)


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation, |err| < 1.15e-9)."""
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)
    p_low, p_high = 0.02425, 1 - 0.02425
    if p < p_low:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > p_high:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def pearson(x: Sequence[float], y: Sequence[float], *, alpha: float = 0.05) -> Estimate:
    xa, ya = _clean_pairs(x, y)
    if xa.size < 3 or xa.std() == 0 or ya.std() == 0:
        return _estimate(None, None, xa.size, "pearson", floor=3)
    from scipy import stats as sps
    r, p = sps.pearsonr(xa, ya)
    return _estimate(r, _fisher_ci(float(r), xa.size, alpha), xa.size, "pearson-fisherz", p, floor=30)


def spearman(x: Sequence[float], y: Sequence[float], *, alpha: float = 0.05) -> Estimate:
    xa, ya = _clean_pairs(x, y)
    if xa.size < 3:
        return _estimate(None, None, xa.size, "spearman", floor=3)
    from scipy import stats as sps
    r, p = sps.spearmanr(xa, ya)
    if not np.isfinite(r):
        return _estimate(None, None, xa.size, "spearman", floor=3)
    return _estimate(r, _fisher_ci(float(r), xa.size, alpha), xa.size, "spearman-fisherz", p, floor=30)


def partial_corr(x: Sequence[float], y: Sequence[float], z: Sequence[float]) -> Estimate:
    """Pearson correlation of x and y controlling for z (closed form)."""
    from scipy import stats as sps
    trip = [(a, b, c) for a, b, c in zip(x, y, z)
            if None not in (a, b, c) and all(np.isfinite(v) for v in (a, b, c))]
    if len(trip) < 4:
        return _estimate(None, None, len(trip), "partial-pearson", floor=4)
    arr = np.asarray(trip, dtype=float)
    if any(arr[:, i].std() == 0 for i in range(3)):
        return _estimate(None, None, len(trip), "partial-pearson", floor=4)
    rxy = float(sps.pearsonr(arr[:, 0], arr[:, 1])[0])
    rxz = float(sps.pearsonr(arr[:, 0], arr[:, 2])[0])
    ryz = float(sps.pearsonr(arr[:, 1], arr[:, 2])[0])
    denom = math.sqrt(max(1e-12, (1 - rxz ** 2) * (1 - ryz ** 2)))
    r = (rxy - rxz * ryz) / denom
    r = max(-0.999999, min(0.999999, r))
    n = len(trip)
    # One control variable costs one degree of freedom.
    t = r * math.sqrt(max(0, n - 3) / max(1e-12, 1 - r ** 2))
    p = float(2 * sps.t.sf(abs(t), df=max(1, n - 3)))
    return _estimate(r, _fisher_ci(r, n - 1), n, "partial-pearson", p, floor=30)


def steiger_dependent(r_xy: float, r_xz: float, r_yz: float, n: int) -> dict:
    """Steiger's test that two *dependent* correlations sharing variable x differ.

    Used for "does feature f correlate with the AI score differently than with the human
    score, on the same papers?" — ``r_xy`` = feature↔AI, ``r_xz`` = feature↔human,
    ``r_yz`` = AI↔human.
    """
    from scipy import stats as sps
    if n < 6 or not all(np.isfinite(v) for v in (r_xy, r_xz, r_yz)):
        return {"delta": None, "t": None, "p": None, "n": int(n), "method": "steiger-dependent"}
    rm2 = (r_xy ** 2 + r_xz ** 2) / 2.0
    det = (1 - r_xy ** 2 - r_xz ** 2 - r_yz ** 2) + 2 * r_xy * r_xz * r_yz
    denom = ((2 * (n - 1) / max(1e-12, n - 3)) * det
             + rm2 * (1 - r_yz) ** 3)
    if denom <= 0:
        return {"delta": r_xy - r_xz, "t": None, "p": None, "n": int(n),
                "method": "steiger-dependent"}
    t = (r_xy - r_xz) * math.sqrt(max(0.0, (n - 1) * (1 + r_yz)) / denom)
    p = float(2 * sps.t.sf(abs(t), df=max(1, n - 3)))
    return {"delta": float(r_xy - r_xz), "t": float(t), "p": p, "n": int(n),
            "method": "steiger-dependent"}


def benjamini_hochberg(pvals: Sequence[float | None]) -> list[float | None]:
    """BH-adjusted q-values, preserving input order. ``None`` passes through."""
    indexed = [(i, p) for i, p in enumerate(pvals) if p is not None and np.isfinite(p)]
    out: list[float | None] = [None] * len(pvals)
    if not indexed:
        return out
    indexed.sort(key=lambda t: t[1])
    m = len(indexed)
    prev = 1.0
    for rank in range(m, 0, -1):
        i, p = indexed[rank - 1]
        q = min(prev, p * m / rank)
        out[i] = float(q)
        prev = q
    return out


def permutation_test(
    score_fn: Callable[[np.ndarray], float],
    y: Sequence[int],
    *,
    n_perm: int = 1000,
    seed: int = DEFAULT_SEED,
) -> float:
    """P(shuffled labels score ≥ observed), with the standard +1 correction."""
    y_arr = np.asarray(y)
    observed = score_fn(y_arr)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        if score_fn(rng.permutation(y_arr)) >= observed:
            hits += 1
    return float((hits + 1) / (n_perm + 1))


def rating_agreement(pred: Sequence[float], truth: Sequence[float]) -> dict:
    """MAE, signed bias, Pearson and Spearman — the leniency/alignment summary.

    MAE and bias are far better behaved than r at n≈22, so reports lead with those.
    """
    pa, ta = _clean_pairs(pred, truth)
    if pa.size == 0:
        return {"n": 0, "mae": None, "bias": None, "rmse": None,
                "pearson": _estimate(None, None, 0, "pearson", floor=3),
                "spearman": _estimate(None, None, 0, "spearman", floor=3)}
    diff = pa - ta
    return {
        "n": int(pa.size),
        "mae": float(np.abs(diff).mean()),
        "bias": float(diff.mean()),
        "rmse": float(math.sqrt(float((diff ** 2).mean()))),
        "pearson": pearson(pa, ta),
        "spearman": spearman(pa, ta),
    }


def min_detectable_r(n: int, alpha: float = 0.05) -> float | None:
    """Smallest |r| reaching two-sided significance at this n — the power caveat."""
    if n < 4:
        return None
    from scipy import stats as sps
    t_crit = float(sps.t.ppf(1 - alpha / 2, df=n - 2))
    return float(t_crit / math.sqrt(t_crit ** 2 + n - 2))


def power_note(n: int, alpha: float = 0.05) -> str:
    r = min_detectable_r(n, alpha)
    if r is None:
        return f"n={n} — far too small for any correlation claim."
    return (f"n={n} — a correlation needs |r| >= {r:.3f} to reach p<{alpha} uncorrected; "
            f"after multiplicity correction the bar is substantially higher.")
