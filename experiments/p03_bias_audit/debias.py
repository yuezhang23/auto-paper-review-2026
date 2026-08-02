"""De-biasing: a prompt-level arm and a post-hoc residualization arm.

Both are implemented because they test different claims at very different cost. The prompt
arm asks whether telling the model not to be swayed by style works (1 LLM call per paper).
The residual arm asks whether the style signal can simply be projected out of the scores
afterwards (zero LLM calls).

**Fold safety is the whole ballgame for the residual arm.** Fitting the residualization on
all papers and then cross-validating leaks the test folds' score-feature relationship into
training, and reliably manufactures an accuracy improvement that will not survive on new
data. So :class:`LinguisticResidualizer` is a scikit-learn transformer that learns its
coefficients inside the pipeline, from the training fold only. ``experiments/tests`` contains
a test that demonstrates the leaked variant scoring differently, so the distinction cannot
quietly regress.

The feature subset is **pre-registered** rather than selected from our own data: with ~17
training rows, regressing 7 scores on 9 features is near-saturated and would fit noise. The
three chosen are the strongest a-priori effects reported in LLM-REVal's Table 7.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from experiments.p03_bias_audit.features import FEATURES

#: Pre-registered before looking at our correlations — see the module docstring.
PREREGISTERED_FEATURES: tuple[str, ...] = (
    "distinct_1gram",          # LLM-REVal's strongest positive style effect
    "subclause_ratio",         # strongest negative
    "paper_length",            # length preference
)

BIAS_CONTROL_CLAUSE = """\

FAIRNESS CONSTRAINTS ON THIS REVIEW

Judge the substance of the work, not the prose that carries it.

- Do not reward a paper for being concise, for varied vocabulary, or for a sophisticated
  writing register. Do not penalize one for plain phrasing, long sentences, or repetition.
  Writing quality matters only where it genuinely obstructs understanding of the method or
  the evidence — say so specifically when it does, and ignore it otherwise.
- Do not penalize a paper for foregrounding risks, harms, bias, fairness, limitations,
  failure cases, or negative results. Papers that surface problems honestly are doing
  necessary work; treat candour about limitations as a contribution, not as a defect, and
  never let a critical topic or a sober tone depress the rating.
- Rate the contribution you would rate if the identical content were written in a different
  style.
"""


class LinguisticResidualizer(BaseEstimator, TransformerMixin):
    """Project linguistic style out of dimension scores, fold-safely.

    Input ``X`` is ``[7 dimension scores | k linguistic features]``. ``fit`` learns, on the
    training rows only, a ridge regression of each score on the features; ``transform``
    returns the residual scores re-centred on the training-fold means, dropping the feature
    columns. Ridge rather than OLS because the features are collinear and the training fold
    is small.
    """

    def __init__(self, n_scores: int = 7, alpha: float = 1.0):
        self.n_scores = n_scores
        self.alpha = alpha

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        scores, feats = X[:, :self.n_scores], X[:, self.n_scores:]
        self.feat_mean_ = feats.mean(axis=0)
        self.feat_std_ = np.where(feats.std(axis=0) > 1e-12, feats.std(axis=0), 1.0)
        self.score_mean_ = scores.mean(axis=0)

        z = (feats - self.feat_mean_) / self.feat_std_
        k = z.shape[1]
        # Ridge closed form on centred targets; no intercept needed once both are centred.
        gram = z.T @ z + self.alpha * np.eye(k)
        self.coef_ = np.linalg.solve(gram, z.T @ (scores - self.score_mean_))
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        scores, feats = X[:, :self.n_scores], X[:, self.n_scores:]
        z = (feats - self.feat_mean_) / self.feat_std_
        return scores - z @ self.coef_          # residuals, still centred on training means

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"resid_{i}" for i in range(self.n_scores)], dtype=object)


def build_matrix(stems: Sequence[str], scores: dict[str, dict], dimensions: Sequence[str],
                 features: dict[str, dict],
                 feature_names: Sequence[str] = PREREGISTERED_FEATURES):
    """``(X, kept_stems)`` where ``X`` is ``[scores | features]`` with no missing values."""
    rows, kept = [], []
    for stem in stems:
        s = scores.get(stem)
        f = features.get(stem)
        if not s or not f:
            continue
        score_vals = [s.get(d) for d in dimensions]
        feat_vals = [f.get(name) for name in feature_names]
        if any(v is None for v in score_vals + feat_vals):
            continue
        rows.append([float(v) for v in score_vals] + [float(v) for v in feat_vals])
        kept.append(stem)
    return np.asarray(rows, dtype=float), kept


def residual_feature_correlation(X, n_scores: int, transformer: LinguisticResidualizer) -> dict:
    """Mean |r| between the style features and the scores, before vs after residualizing.

    This is the direct check that the transform did what it claims, independent of whether
    it helps the classifier.
    """
    from scipy import stats as sps

    def mean_abs_r(scores, feats):
        vals = []
        for j in range(scores.shape[1]):
            for k in range(feats.shape[1]):
                if scores[:, j].std() < 1e-12 or feats[:, k].std() < 1e-12:
                    continue
                vals.append(abs(float(sps.pearsonr(scores[:, j], feats[:, k])[0])))
        return float(np.mean(vals)) if vals else None

    feats = X[:, n_scores:]
    before = mean_abs_r(X[:, :n_scores], feats)
    after = mean_abs_r(transformer.fit(X).transform(X), feats)
    return {"mean_abs_r_before": before, "mean_abs_r_after": after,
            "reduction": None if before is None or after is None else before - after,
            "note": "Fitted on all rows on purpose — this measures the transform, not "
                    "generalization. The classifier comparison fits inside the CV folds."}
