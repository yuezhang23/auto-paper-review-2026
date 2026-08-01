"""Accept/reject classification from dimension scores — the project's end metric.

Mirrors ``review_pipeline/eval/train_classifier.py`` (same models, same
``class_weight="balanced"``, same ``decision != "Reject"`` target) so numbers stay
comparable to the existing evaluation, with three changes that matter at n=22:

- **Repeated CV with a shared fold object.** ``RepeatedStratifiedKFold(5, n_repeats=20,
  seed=42)`` is constructed once and reused across every arm, so an arm-vs-arm difference
  cannot come from a lucky split. With ~4 test papers per fold a single 5-fold run has an
  accuracy resolution of about ±0.2.
- **Reference points printed alongside.** The majority-class rate and a one-feature
  rating-threshold classifier. A 7-feature model on 22 points is not identifiable; without
  those baselines an accuracy number is uninterpretable.
- **A label-permutation p-value**, answering the only question this sample can answer: is
  the model doing better than chance at all?
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from experiments.common import stats as S

SEED = 42
N_SPLITS = 5
N_REPEATS = 20
N_PERMUTATIONS = 200
#: Permutation testing runs on this model only — see evaluate_arms.
PERMUTATION_MODEL = "logreg"


def make_models() -> dict[str, Callable[[], Pipeline]]:
    """Same two models as the baseline eval script, as factories (one fit per fold)."""
    return {
        "logreg": lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                       random_state=SEED)),
        ]),
        "rforest": lambda: Pipeline([
            ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                           random_state=SEED)),
        ]),
    }


def make_cv() -> RepeatedStratifiedKFold:
    """One fold object, reused across every arm — identical splits, no split luck."""
    return RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)


def evaluate(X, y, pipeline_factory: Callable[[], Pipeline], *, cv=None,
             scoring: str = "accuracy") -> dict:
    cv = cv or make_cv()
    scores = cross_val_score(pipeline_factory(), X, y, cv=cv, scoring=scoring, n_jobs=1)
    return {"per_fold": scores.tolist(), **S.bootstrap_mean(scores, seed=SEED)}


def majority_baseline(y) -> float:
    y = np.asarray(y)
    return float(max((y == 1).mean(), (y == 0).mean()))


def rating_threshold_auc(ratings: Sequence[float], y) -> dict:
    """AUC of the single AI rating as an accept/reject score.

    At this sample size a one-feature model is the honest headline: it is identifiable
    where a 7-feature one is not.
    """
    from sklearn.metrics import roc_auc_score

    pairs = [(r, t) for r, t in zip(ratings, y) if r is not None and np.isfinite(r)]
    if len(pairs) < 4 or len({t for _, t in pairs}) < 2:
        return {"auc": None, "n": len(pairs)}
    r = np.asarray([p[0] for p in pairs], dtype=float)
    t = np.asarray([p[1] for p in pairs])
    return {"auc": float(roc_auc_score(t, r)), "n": len(pairs)}


def evaluate_arms(arms: dict[str, tuple[np.ndarray, Callable[[], Pipeline] | None]],
                  y, *, models: dict | None = None, base: str | None = None) -> dict:
    """Evaluate every arm on identical folds, with paired per-fold deltas against ``base``.

    ``arms`` maps arm name → ``(X, pipeline_factory_or_None)``. A ``None`` factory means
    "use each model in ``models``".
    """
    models = models or make_models()
    cv = make_cv()
    y = np.asarray(y)
    results: dict[str, dict] = {}

    for arm, (X, custom) in arms.items():
        entry: dict = {"n": int(len(y)), "n_features": int(np.asarray(X).shape[1])}
        for model_name, factory in models.items():
            use = (lambda f=custom, m=factory: f(m)) if custom else factory
            entry[model_name] = {
                "accuracy": evaluate(X, y, use, cv=cv, scoring="accuracy"),
                "macro_f1": evaluate(X, y, use, cv=cv, scoring="f1_macro"),
            }
        # The permutation test answers one question — is this above chance at all — so it
        # runs on the cheap linear model only, over a single non-repeated split. Running it
        # for the 300-tree forest as well would mean thousands of extra fits for an answer
        # the logistic regression already gives.
        perm_model = PERMUTATION_MODEL if PERMUTATION_MODEL in models else next(iter(models))
        perm_factory = ((lambda f=custom, m=models[perm_model]: f(m)) if custom
                        else models[perm_model])
        entry["permutation"] = {
            "model": perm_model,
            "n_perm": N_PERMUTATIONS,
            "p": S.permutation_test(
                lambda labels, _X=X, _f=perm_factory: float(
                    cross_val_score(_f(), _X, labels,
                                    cv=StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                                                       random_state=SEED),
                                    scoring="accuracy").mean()),
                y, n_perm=N_PERMUTATIONS, seed=SEED),
        }
        results[arm] = entry

    if base and base in results:
        for arm in results:
            if arm == base:
                continue
            paired = {}
            for model_name in models:
                a = results[arm][model_name]["accuracy"]["per_fold"]
                b = results[base][model_name]["accuracy"]["per_fold"]
                paired[model_name] = S.bootstrap_paired_delta(a, b, seed=SEED)
            results[arm]["paired_vs_base"] = paired

    results["_reference"] = {
        "majority_baseline": majority_baseline(y),
        "n_accept": int((y == 1).sum()),
        "n_reject": int((y == 0).sum()),
        "cv": f"RepeatedStratifiedKFold({N_SPLITS}x{N_REPEATS}, seed={SEED})",
        "caveat": (
            f"n={len(y)} with {N_SPLITS} folds leaves ~{len(y) // N_SPLITS} test papers per "
            "fold, an accuracy resolution of roughly ±0.2. A 7-feature model is not "
            "identifiable at this size; read the majority baseline and the rating-threshold "
            "AUC alongside every number here, and treat the arm comparison as a "
            "methodology dry-run pending the full 300-paper corpus."
        ),
    }
    return results
