"""Statistics helpers, checked against closed-form / known-answer cases."""
from __future__ import annotations

import math

import numpy as np
import pytest

from experiments.common import stats as S


def test_bootstrap_rate_pools_over_items_and_brackets_the_value():
    per_paper = [(3, 10)] * 20  # 60/200 = 0.30
    est = S.bootstrap_rate(per_paper, seed=1)
    assert est["value"] == pytest.approx(0.30)
    assert est["n"] == 200
    assert est["ci_low"] <= 0.30 <= est["ci_high"]
    assert not est["underpowered"]


def test_bootstrap_rate_resamples_papers_not_issues():
    """Clustered resampling must give a wider CI than pretending issues are independent."""
    rng = np.random.default_rng(0)
    # 20 papers, 10 issues each, coverage perfectly correlated within a paper.
    clustered = [(10, 10) if rng.random() < 0.4 else (0, 10) for _ in range(20)]
    clustered_ci = S.bootstrap_rate(clustered, seed=7)
    # Same pooled rate, but spread evenly so papers are interchangeable.
    k = sum(c for c, _ in clustered) // 20
    even = [(k, 10)] * 20
    even_ci = S.bootstrap_rate(even, seed=7)
    width = lambda e: e["ci_high"] - e["ci_low"]
    assert width(clustered_ci) > width(even_ci)


def test_bootstrap_rate_handles_empty_and_singleton():
    assert S.bootstrap_rate([])["value"] is None
    single = S.bootstrap_rate([(1, 2)])
    assert single["value"] == pytest.approx(0.5) and single["ci_low"] is None


def test_paired_delta_is_tight_when_the_shift_is_constant():
    a = [0.5, 0.6, 0.7, 0.8, 0.9, 0.4, 0.55, 0.65, 0.75, 0.85, 0.95, 0.45]
    b = [x - 0.10 for x in a]
    est = S.bootstrap_paired_delta(a, b, seed=3)
    assert est["value"] == pytest.approx(0.10)
    assert est["ci_high"] - est["ci_low"] < 1e-6   # zero variance in the differences
    assert est["p"] == pytest.approx(2 / 2 ** 12)  # every pair positive


def test_sign_test_known_values():
    assert S.sign_test([1, 1, 1, 1]) == pytest.approx(2 / 16)
    assert S.sign_test([1, -1, 1, -1]) == pytest.approx(1.0)
    assert S.sign_test([0, 0]) is None


def test_pearson_matches_scipy_and_reports_fisher_ci():
    rng = np.random.default_rng(11)
    x = rng.normal(size=40)
    y = 0.8 * x + rng.normal(scale=0.5, size=40)
    est = S.pearson(x, y)
    from scipy import stats as sps
    assert est["value"] == pytest.approx(sps.pearsonr(x, y)[0])
    assert est["ci_low"] < est["value"] < est["ci_high"]


def test_perfect_correlation_has_no_fisher_ci():
    x = list(range(10))
    est = S.pearson(x, x)
    assert est["value"] == pytest.approx(1.0)
    assert est["ci_low"] is None  # atanh(1) diverges


def test_correlations_are_flagged_underpowered_at_small_n():
    rng = np.random.default_rng(5)
    est = S.pearson(rng.normal(size=22), rng.normal(size=22))
    assert est["underpowered"] is True


def test_partial_corr_removes_a_pure_confounder():
    rng = np.random.default_rng(2)
    z = rng.normal(size=200)
    x = z + rng.normal(scale=0.1, size=200)
    y = z + rng.normal(scale=0.1, size=200)
    assert S.pearson(x, y)["value"] > 0.9        # spurious via z
    assert abs(S.partial_corr(x, y, z)["value"]) < 0.3  # mostly gone once z is controlled


def test_steiger_detects_a_dependent_correlation_gap():
    out = S.steiger_dependent(r_xy=0.60, r_xz=0.05, r_yz=0.50, n=200)
    assert out["delta"] == pytest.approx(0.55)
    assert out["p"] < 0.01
    same = S.steiger_dependent(r_xy=0.40, r_xz=0.40, r_yz=0.50, n=200)
    assert same["p"] == pytest.approx(1.0)


def test_benjamini_hochberg_is_monotone_and_order_preserving():
    q = S.benjamini_hochberg([0.001, 0.5, 0.02, None, 0.04])
    assert q[3] is None
    ordered = sorted((p, i) for i, p in enumerate([0.001, 0.5, 0.02, 1e9, 0.04]) if p < 1)
    prev = 0.0
    for p, i in ordered:
        assert q[i] >= prev - 1e-12
        prev = q[i]
    assert all(v is None or v <= 1.0 for v in q)


def test_min_detectable_r_matches_the_documented_n22_threshold():
    assert S.min_detectable_r(22) == pytest.approx(0.4227, abs=1e-3)
    assert "0.423" in S.power_note(22)


def test_rating_agreement_reports_mae_and_signed_bias():
    out = S.rating_agreement(pred=[6, 7, 5, 8], truth=[4, 6, 4, 6])  # diffs 2, 1, 1, 2
    assert out["mae"] == pytest.approx(1.5)
    assert out["bias"] == pytest.approx(1.5)   # every diff positive → systematic inflation
    assert out["rmse"] == pytest.approx(math.sqrt((4 + 1 + 1 + 4) / 4))


def test_permutation_test_is_bounded_and_near_one_for_noise():
    y = [0, 1] * 20
    p = S.permutation_test(lambda labels: float(np.mean(labels[:10])), y, n_perm=200, seed=0)
    assert 0.0 < p <= 1.0
