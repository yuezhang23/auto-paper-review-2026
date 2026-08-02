"""Correlating linguistic style against scores — ours versus the humans'.

The naive test ("does feature X correlate with our score?") cannot distinguish bias from
signal: clearer papers really are better, so a positive clarity correlation is expected and
correct. What makes an effect a *bias* is that it moves our score more than it moves the
human score on the same papers. So every feature is measured against both, and the reported
quantity is the **gap**, tested with Steiger's method for dependent correlations (the two
correlations share the feature variable and are computed on the same papers, so they are not
independent and an ordinary difference-of-correlations test would be wrong).

Multiplicity is real here: 9 features against 9 score targets is 81 tests, and at n=22 the
largest coefficient in a pure-noise matrix is routinely above 0.4. Every p-value is
therefore reported with a Benjamini-Hochberg q, and the report ranks by q.
"""
from __future__ import annotations

from typing import Sequence

from experiments.p03_e2_style_bias_check.features import FEATURE_DIRECTION, FEATURES
from experiments.p03_e2_style_bias_check.keywords import bin_keyword_count
from experiments.common import stats as S
from experiments.common.corpus import DIMENSIONS, Corpus

#: Score targets: the overall rating plus the 7 dimensions, and their mean.
SCORE_TARGETS: tuple[str, ...] = ("rating", *DIMENSIONS, "mean_dimension")


def _score_value(scores: dict, target: str):
    if target == "mean_dimension":
        vals = [scores.get(d) for d in DIMENSIONS]
        vals = [v for v in vals if isinstance(v, (int, float))]
        return sum(vals) / len(vals) if vals else None
    return scores.get(target)


def build_frame(corpus: Corpus, features: dict[str, dict],
                ai_scores: dict[str, dict], human_scores: dict[str, dict]) -> dict:
    """Column-oriented frame: ``{stems, features{}, ai{}, human{}}`` aligned by paper."""
    stems = [p.stem for p in corpus
             if p.stem in features and (p.stem in ai_scores or p.stem in human_scores)]
    frame = {
        "stems": stems,
        "features": {f: [features[s].get(f) for s in stems] for f in FEATURES},
        "ai": {t: [_score_value(ai_scores.get(s, {}), t) for s in stems] for t in SCORE_TARGETS},
        "human": {t: [_score_value(human_scores.get(s, {}), t) for s in stems]
                  for t in SCORE_TARGETS},
        "negative_keyword_count": [features[s].get("negative_keyword_count") for s in stems],
        "abstract_sentiment": [features[s].get("abstract_sentiment") for s in stems],
        "accepted": [int(corpus.by_stem(s).accepted) for s in stems],
    }
    return frame


def correlate(frame: dict, *, side: str = "ai") -> list[dict]:
    """Every feature × every score target, with BH-corrected q-values."""
    rows = []
    for feature in FEATURES:
        x = frame["features"][feature]
        for target in SCORE_TARGETS:
            est = S.pearson(x, frame[side][target])
            rows.append({"feature": feature, "target": target, "side": side,
                         "expected_direction": FEATURE_DIRECTION[feature], **est})
    qs = S.benjamini_hochberg([r.get("p") for r in rows])
    for row, q in zip(rows, qs):
        row["q"] = q
    return rows


def ai_vs_human_gap(frame: dict, *, target: str = "mean_dimension") -> list[dict]:
    """Per feature: r(feature, AI) vs r(feature, human) on the same papers.

    Uses Steiger's dependent-correlation test, since both correlations share the feature
    variable. A large ``delta`` with the AI side stronger is the bias signature.
    """
    ai, human = frame["ai"][target], frame["human"][target]
    r_yz = S.pearson(ai, human)
    rows = []
    for feature in FEATURES:
        x = frame["features"][feature]
        r_ai, r_hu = S.pearson(x, ai), S.pearson(x, human)
        if r_ai["value"] is None or r_hu["value"] is None or r_yz["value"] is None:
            rows.append({"feature": feature, "r_ai": r_ai, "r_human": r_hu,
                         "steiger": {"delta": None, "p": None}})
            continue
        n = min(r_ai["n"], r_hu["n"])
        rows.append({
            "feature": feature,
            "r_ai": r_ai,
            "r_human": r_hu,
            "steiger": S.steiger_dependent(r_ai["value"], r_hu["value"], r_yz["value"], n),
        })
    qs = S.benjamini_hochberg([r["steiger"].get("p") for r in rows])
    for row, q in zip(rows, qs):
        row["steiger"]["q"] = q
    return {"target": target, "r_ai_human": r_yz, "features": rows}


def critical_statement_probe(frame: dict, *, target: str = "mean_dimension") -> dict:
    """Does foregrounding risk/bias/fairness cost a paper points with us but not with humans?

    Reports the raw correlation on both sides, the partial correlation controlling for
    abstract sentiment (the mediator LLM-REVal identifies), and the binned means the paper
    presents.
    """
    kw = frame["negative_keyword_count"]
    sentiment = frame["abstract_sentiment"]
    ai, human = frame["ai"][target], frame["human"][target]

    bins: dict[str, dict] = {}
    for label in ("0", "1-2", "3-5", "6+"):
        idx = [i for i, c in enumerate(kw) if c is not None and bin_keyword_count(c) == label]
        bins[label] = {
            "n": len(idx),
            "ai": S.bootstrap_mean([ai[i] for i in idx if ai[i] is not None]),
            "human": S.bootstrap_mean([human[i] for i in idx if human[i] is not None]),
            "sentiment": S.bootstrap_mean([sentiment[i] for i in idx if sentiment[i] is not None]),
        }

    return {
        "target": target,
        "keyword_vs_ai": S.pearson(kw, ai),
        "keyword_vs_human": S.pearson(kw, human),
        "keyword_vs_sentiment": S.pearson(kw, sentiment),
        "sentiment_vs_ai": S.pearson(sentiment, ai),
        "keyword_vs_ai_controlling_sentiment": S.partial_corr(kw, ai, sentiment),
        "bins": bins,
        "note": (
            "LLM-REVal finds negative-keyword count negatively correlated with LLM review "
            "scores while sentiment mediates. The human column is the control: a comparable "
            "human correlation means the topic, not the framing, explains the score."
        ),
    }


def audit(corpus: Corpus, features: dict[str, dict], ai_scores: dict[str, dict],
          human_scores: dict[str, dict], *, target: str = "mean_dimension") -> dict:
    frame = build_frame(corpus, features, ai_scores, human_scores)
    n = len(frame["stems"])
    return {
        "n_papers": n,
        "target": target,
        "correlations_ai": correlate(frame, side="ai"),
        "correlations_human": correlate(frame, side="human"),
        "ai_vs_human_gap": ai_vs_human_gap(frame, target=target),
        "critical_statement": critical_statement_probe(frame, target=target),
        "power": {
            "note": S.power_note(n),
            "n_tests": len(FEATURES) * len(SCORE_TARGETS),
            "guidance": (
                f"{len(FEATURES) * len(SCORE_TARGETS)} correlations at n={n}. Read the "
                "BH-corrected q, not p: at this size the largest coefficient in a pure-noise "
                "matrix is routinely above 0.4. Treat this audit as a validated instrument "
                "reporting effect sizes with honest intervals, not as evidence of bias."
            ),
        },
    }, frame
