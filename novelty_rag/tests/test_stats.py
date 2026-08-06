"""Statistics: the clustering unit, the tie handling, and the refusal to print bare numbers."""
from __future__ import annotations

from novelty_rag.core import stats as S


def test_no_estimator_returns_a_bare_float():
    """Every number leaving this package carries its interval and its n.

    A bare float invites a reader to compare two configurations that a paired interval would show
    as indistinguishable — the exact error the repo's conventions exist to prevent.
    """
    produced = [
        S.bootstrap_rate([(1, 3), (0, 8)]),
        S.bootstrap_mean([0.3, 0.7]),
        S.bootstrap_paired_delta([0.5, 0.4], [0.2, 0.4]),
        S.bootstrap_paired_rate_delta([(1, 3), (2, 4)], [(0, 3), (1, 4)]),
        S.cohens_kappa([1, 0, 1], [1, 1, 1]),
        S.roc_auc([3, 2, 1], [1, 0, 0]),
    ]
    for est in produced:
        assert isinstance(est, dict)
        assert {"value", "n", "method"} <= set(est)


def test_a_rate_resamples_papers_but_reports_the_item_denominator():
    """The gold works inside one paper are correlated — they came from the same reviewers
    arguing about the same contribution — so resampling items would narrow the interval about
    two-fold and overstate every result. The item count still shows, so denominators stay visible.
    """
    est = S.bootstrap_rate([(1, 3), (0, 8), (2, 2), (1, 1)])
    assert est["n"] == 14                      # items
    assert est["method"].startswith("bootstrap-paper")
    assert abs(est["value"] - 4 / 14) < 1e-12


def test_a_paper_contributing_no_items_does_not_enter_the_denominator():
    with_empty = S.bootstrap_rate([(1, 2), (0, 0), (1, 2)])
    without = S.bootstrap_rate([(1, 2), (1, 2)])
    assert with_empty["value"] == without["value"] == 0.5


def test_an_all_zero_denominator_is_not_computable_rather_than_zero():
    """`—` and `0.0` mean different things and must not be conflated."""
    est = S.bootstrap_rate([(0, 0), (0, 0)])
    assert est["value"] is None


def test_the_macro_mean_gives_every_paper_one_vote():
    """One paper with 8 golds must not outvote seven papers with one each.

    Paper 585 carries 8 gold works and paper 558 carries 1; a pooled rate would let 585 dominate
    the headline, so the headline uses the macro mean.
    """
    est = S.bootstrap_mean([1.0, 0.0, 0.0, 0.0])
    assert abs(est["value"] - 0.25) < 1e-12


def test_a_paired_interval_that_straddles_zero_is_not_an_improvement():
    """The loop's keep rule reads this, not the point estimate.

    Treating a positive point estimate as an improvement is precisely how a small-n loop
    hill-climbs noise for twenty iterations and calls it progress.
    """
    clear = S.bootstrap_paired_delta([0.9] * 8, [0.1] * 8)
    assert S.excludes_zero(clear)
    mixed = S.bootstrap_paired_delta([0.5, 0.1, 0.6, 0.2], [0.2, 0.5, 0.2, 0.6])
    assert not S.excludes_zero(mixed)
    # An estimate with no interval at all can never clear the bar.
    assert not S.excludes_zero(S.bootstrap_paired_delta([0.5], [0.1]))
    assert not S.excludes_zero({})


def test_two_raters_who_always_agree_because_they_always_say_yes_are_undefined_not_perfect():
    """Kappa's whole purpose. If 80% of papers carry a novelty objection, two raters who both
    always answer "yes" agree 80% of the time and have learned nothing. Reporting a 0 here would
    read as "no agreement", which is equally wrong — so it is named undefined.
    """
    est = S.cohens_kappa([1, 1, 1, 1, 1], [1, 1, 1, 1, 1])
    assert est["value"] is None
    assert est["method"] == "cohens-kappa-undefined"


def test_kappa_is_high_when_agreement_beats_chance_and_low_when_it_does_not():
    good = S.cohens_kappa([1, 1, 0, 0, 1, 0], [1, 1, 0, 0, 1, 0])
    assert good["value"] == 1.0
    coin = S.cohens_kappa([1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1])
    assert coin["value"] < 0


def test_an_auc_over_entirely_tied_scores_is_one_half_not_one():
    """A system answering ``unclear`` everywhere produces identical scores.

    Counting a tie as a win would report that system as a perfect discriminator.
    """
    assert S.roc_auc([5, 5, 5, 5], [1, 1, 0, 0])["value"] == 0.5
    assert S.roc_auc([9, 8, 2, 1], [1, 1, 0, 0])["value"] == 1.0
    assert S.roc_auc([9, 5, 5, 1], [1, 1, 0, 0])["value"] == 0.875


def test_an_auc_with_only_one_class_present_is_degenerate_not_a_number():
    est = S.roc_auc([1, 2, 3], [1, 1, 1])
    assert est["value"] is None
    assert "degenerate" in est["method"]


def test_the_sign_test_ignores_ties_and_is_two_sided():
    assert S.sign_test([1, 1, 1, 1, 1]) is not None
    assert S.sign_test([0, 0, 0]) is None
    assert S.sign_test([1, -1]) == 1.0


def test_jaccard_distinguishes_no_overlap_from_nothing_to_compare():
    assert S.jaccard(["a", "b"], ["b", "c"]) == 1 / 3
    assert S.jaccard([], []) is None
    assert S.jaccard(["a"], ["b"]) == 0.0


def test_estimates_are_reproducible_under_a_fixed_seed():
    """An unchanged policy must produce a byte-identical metrics file, or keep/discard is noise."""
    values = [0.3, 0.9, 0.1, 0.5, 0.7]
    assert S.bootstrap_mean(values) == S.bootstrap_mean(values)


def test_an_underpowered_estimate_is_flagged_rather_than_hidden():
    """A wide interval is information; a suppressed estimate is not."""
    assert S.bootstrap_mean([0.1, 0.2, 0.3])["underpowered"] is True
    assert S.bootstrap_mean([0.5] * 40)["underpowered"] is False


def test_the_minimum_detectable_effect_is_reported_so_the_loop_knows_when_to_stop():
    """At ~56 dev papers the floor is around 9 points.

    The stopping criterion is "no untried idea has an expected effect above this", not "no
    improvement" — below the floor the loop is measuring itself rather than the system.
    """
    floor = S.min_detectable_delta(56, 0.25)
    assert 0.07 < floor < 0.12
    assert S.min_detectable_delta(1, 0.25) is None
    assert S.min_detectable_delta(56, 0.0) is None
