"""Bias audit: feature extraction, fold-safe residualization, keyword probe."""
from __future__ import annotations

import numpy as np
import pytest

from experiments.p03_e2_style_bias_check import residualize as DB
from experiments.p03_e2_style_bias_check import features as F
from experiments.p03_e2_style_bias_check import keywords as K


# ── features ──────────────────────────────────────────────────────────────────────

def test_markdown_scaffolding_is_stripped_before_counting():
    cleaned = F.clean_text("## 3 METHOD\n\n![](images/2_0.jpg) We use **bold** and `code` and $x_i$.")
    assert "#" not in cleaned and "**" not in cleaned and "images/" not in cleaned
    assert "We use bold and code and" in cleaned


def test_distinct_ngram_ratio_endpoints():
    assert F.distinct_ngram_ratio(["a", "b", "c"], 1) == 1.0
    assert F.distinct_ngram_ratio(["a", "a", "a"], 1) == pytest.approx(1 / 3)
    assert F.distinct_ngram_ratio(["a"], 2) == 0.0


def test_lexical_diversity_separates_repetitive_from_varied_text():
    repetitive = " ".join(["the model learns the model"] * 40)
    varied = " ".join(f"word{i} phrase{i} token{i}" for i in range(40))
    assert F.extract_features(varied)["distinct_1gram"] > F.extract_features(repetitive)["distinct_1gram"]


def test_flesch_kincaid_orders_simple_below_complex():
    simple = "The cat sat on the mat. The dog ran. It was fun."
    complex_ = ("The instantiation of a heterogeneous parameterization necessitates "
                "consideration of computational intractability across configurations.")
    assert F.flesch_kincaid_grade(simple) < F.flesch_kincaid_grade(complex_)


def test_syntactic_features_need_spacy_and_are_bounded():
    nlp = pytest.importorskip("spacy") and F.load_spacy()
    out = F.syntactic_features(
        "Although the method works, the authors claim that it scales, which we doubt.", nlp)
    assert out["mean_dependency_distance"] > 0
    assert 0.0 <= out["subclause_ratio"] <= 1.0


def test_extract_features_returns_the_declared_feature_set():
    out = F.extract_features("A short paper. It has two sentences.")
    assert set(F.FEATURES) <= set(out)


# ── critical-topic keywords ───────────────────────────────────────────────────────

def test_keyword_matching_is_whole_word_and_case_insensitive():
    hits = K.find_keywords("We study Bias and RISK in debiasing pipelines.")
    assert "bias" in hits and "risk" in hits
    # "debiasing" must not count as "bias"
    assert hits.count("bias") == 1


def test_keyword_stats_and_bins():
    stats = K.keyword_stats("This paper studies fairness, bias, and adversarial attacks.")
    assert stats["negative_keyword_count"] >= 4
    assert 0 < stats["negative_keyword_density"] < 1
    assert [K.bin_keyword_count(n) for n in (0, 1, 2, 3, 5, 6, 99)] == [
        "0", "1-2", "1-2", "3-5", "3-5", "6+", "6+"]


def test_neutral_abstract_has_no_keywords():
    assert K.keyword_stats("We propose a faster sampler for diffusion models.")[
        "negative_keyword_count"] == 0


# ── residualization ───────────────────────────────────────────────────────────────

def _styled_data(n=60, seed=0):
    """Scores that are part real signal, part pure style artifact."""
    rng = np.random.default_rng(seed)
    quality = rng.normal(size=n)
    style = rng.normal(size=n)
    scores = np.column_stack([quality + 1.5 * style + rng.normal(scale=0.2, size=n)
                              for _ in range(7)])
    feats = np.column_stack([style, rng.normal(size=n), rng.normal(size=n)])
    y = (quality > 0).astype(int)
    return np.hstack([scores, feats]), y


def test_residualizer_removes_the_style_component():
    X, _ = _styled_data()
    tr = DB.LinguisticResidualizer(n_scores=7).fit(X)
    resid = tr.transform(X)
    from scipy import stats as sps
    style = X[:, 7]
    before = abs(sps.pearsonr(X[:, 0], style)[0])
    after = abs(sps.pearsonr(resid[:, 0], style)[0])
    assert before > 0.7 and after < 0.2


def test_residualizer_drops_the_feature_columns():
    X, _ = _styled_data()
    assert DB.LinguisticResidualizer(n_scores=7).fit(X).transform(X).shape == (X.shape[0], 7)


def test_residualizer_uses_only_training_statistics():
    """transform() on unseen rows must apply the fitted coefficients, not refit."""
    X, _ = _styled_data(n=60)
    train, test = X[:40], X[40:]
    tr = DB.LinguisticResidualizer(n_scores=7).fit(train)
    coef_before = tr.coef_.copy()
    tr.transform(test)
    assert np.allclose(tr.coef_, coef_before)


def test_leaking_the_residualization_changes_the_result():
    """The reason the transformer lives inside the sklearn Pipeline.

    Fitting on all rows before cross-validating leaks the test folds' score-style
    relationship into training. This asserts the two protocols are measurably different, so
    the fold-safe version cannot be silently replaced by the leaky one.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = _styled_data(n=60, seed=3)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    def model():
        return LogisticRegression(max_iter=1000, class_weight="balanced")

    safe = Pipeline([("residualize", DB.LinguisticResidualizer(n_scores=7)),
                     ("scaler", StandardScaler()), ("clf", model())])
    safe_scores = cross_val_score(safe, X, y, cv=cv, scoring="accuracy")

    leaked_X = DB.LinguisticResidualizer(n_scores=7).fit(X).transform(X)  # fitted on everything
    leaky = Pipeline([("scaler", StandardScaler()), ("clf", model())])
    leaked_scores = cross_val_score(leaky, leaked_X, y, cv=cv, scoring="accuracy")

    assert not np.allclose(safe_scores, leaked_scores), (
        "leaked and fold-safe residualization gave identical folds; the leakage guard is "
        "no longer testing anything"
    )


def test_build_matrix_skips_rows_with_missing_values():
    scores = {"1": {d: 5 for d in ("a", "b")}, "2": {"a": 5}}
    feats = {"1": {"paper_length": 100.0, "distinct_1gram": 0.2, "subclause_ratio": 0.03},
             "2": {"paper_length": 100.0, "distinct_1gram": 0.2, "subclause_ratio": 0.03}}
    X, kept = DB.build_matrix(["1", "2"], scores, ("a", "b"), feats)
    assert kept == ["1"] and X.shape == (1, 5)


def test_preregistered_features_are_a_subset_of_the_feature_set():
    assert set(DB.PREREGISTERED_FEATURES) <= set(F.FEATURES)
    assert len(DB.PREREGISTERED_FEATURES) == 3   # deliberately small for ~17 training rows
