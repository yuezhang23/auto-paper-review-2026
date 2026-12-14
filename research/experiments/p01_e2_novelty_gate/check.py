"""Does an arm's originality score track the evidence the gate found?

The gate produces ``novelty_support`` per paper — the share of the paper's **decided** novelty
claims that survived contact with its prior work. This module asks whether each arm's 1-10
``originality`` score moves with it.

A paper with no decided claims has ``novelty_support = None``, not 1.0. That distinction is
load-bearing: ``unclear`` is a statement about our candidate pool, not about the paper, and
folding it into the numerator is exactly the error that made the first version of this check
degenerate. Such papers are dropped from every estimate here and counted separately as
`n_unassessable`, so a shrinking sample is visible rather than silent.

Three quantities, in increasing order of how much they are worth:

1. **Correlation** between originality and support. Exploratory at n=22 (see
   :func:`experiments.common.stats.power_note`), and reported with its interval rather than
   a verdict.
2. **The gap against the human control.** Real reviewers scored the same papers on the same
   dimension. If their originality tracks the evidence and ours does not, the difference is
   about our scorer, not about the gate being wrong — which is the same control structure
   :mod:`experiments.p03_e2_style_bias_check` uses, and the reason either result is readable.
3. **Named failures.** Papers scored ≥8 on originality whose claims mostly did not survive,
   and papers scored ≤4 whose claims did. These are countable, they are individually
   checkable by a human, and they survive a small sample in a way a correlation does not.

(3) is the deliverable. A rate with a wide interval still points at specific papers.
"""
from __future__ import annotations

from typing import Sequence

from experiments.common import stats as S

#: An originality score at or above this, on a paper whose claims mostly did not survive,
#: is an over-credit. Set at 8 because that is where the pipeline's rubric puts "clearly
#: novel" — below it the score is already hedged.
OVERCREDIT_SCORE = 8
OVERCREDIT_SUPPORT = 0.4

#: The reverse: a low score on a paper whose claims all held up.
UNDERCREDIT_SCORE = 4
UNDERCREDIT_SUPPORT = 0.8


def _paired(scores: dict[str, dict[str, int]], support: dict[str, float | None],
            stems: Sequence[str]) -> tuple[list[float], list[float], list[str]]:
    xs, ys, kept = [], [], []
    for stem in stems:
        score = (scores.get(stem) or {}).get("originality")
        value = support.get(stem)
        if score is None or value is None:
            continue
        xs.append(float(score))
        ys.append(float(value))
        kept.append(stem)
    return xs, ys, kept


def check_arm(arm_id: str, scores: dict[str, dict[str, int]],
              support: dict[str, float | None], stems: Sequence[str],
              *, n_boot: int = 1000, seed: int = 42) -> dict:
    """One arm's originality against the gate's evidence.

    Papers the gate could not decide (``support is None``) are excluded by ``_paired`` and
    reported as ``n_unassessable`` — they carry no evidence for a score to agree with.
    """
    xs, ys, kept = _paired(scores, support, stems)
    n_unassessable = sum(1 for s in stems if support.get(s) is None
                         and (scores.get(s) or {}).get("originality") is not None)
    over = [s for s, x, y in zip(kept, xs, ys)
            if x >= OVERCREDIT_SCORE and y <= OVERCREDIT_SUPPORT]
    under = [s for s, x, y in zip(kept, xs, ys)
             if x <= UNDERCREDIT_SCORE and y >= UNDERCREDIT_SUPPORT]

    low = [x for x, y in zip(xs, ys) if y <= OVERCREDIT_SUPPORT]
    high = [x for x, y in zip(xs, ys) if y >= UNDERCREDIT_SUPPORT]

    # Bootstrapped as the mean of a per-paper 0/1 indicator rather than as an item rate: the
    # resampling unit here is the paper, and each paper contributes exactly one observation.
    over_flags = [float(s in set(over)) for s in kept]
    under_flags = [float(s in set(under)) for s in kept]

    return {
        "arm": arm_id,
        "n": len(kept),
        "n_unassessable": n_unassessable,
        "correlation": S.pearson(xs, ys),
        "rank_correlation": S.spearman(xs, ys),
        "mean_originality": S.bootstrap_mean(xs, n_boot=n_boot, seed=seed),
        "overcredit_rate": S.bootstrap_mean(over_flags, n_boot=n_boot, seed=seed),
        "overcredit_papers": over,
        "undercredit_rate": S.bootstrap_mean(under_flags, n_boot=n_boot, seed=seed),
        "undercredit_papers": under,
        # The contrast a correlation hides: does the score actually move between the papers
        # whose claims held up and the papers whose claims did not?
        "originality_low_support": S.bootstrap_mean(low, n_boot=n_boot, seed=seed),
        "originality_high_support": S.bootstrap_mean(high, n_boot=n_boot, seed=seed),
        "n_low_support": len(low),
        "n_high_support": len(high),
    }


def gap_vs_human(arm_scores: dict[str, dict[str, int]],
                 human_scores: dict[str, dict[str, int]],
                 support: dict[str, float | None], stems: Sequence[str]) -> dict | None:
    """Is the arm's originality-to-evidence correlation different from the humans'?

    Steiger's test for two dependent correlations sharing a variable — the same papers, the
    same evidence, two different scorers. Reported with its interval; at this sample size it
    will not resolve anything smaller than a large difference, and saying so is the point.
    """
    shared = [s for s in stems
              if (arm_scores.get(s) or {}).get("originality") is not None
              and (human_scores.get(s) or {}).get("originality") is not None
              and support.get(s) is not None]
    if len(shared) < 6:
        return None
    ai = [float(arm_scores[s]["originality"]) for s in shared]
    human = [float(human_scores[s]["originality"]) for s in shared]
    evidence = [float(support[s]) for s in shared]

    r_ai = S.pearson(ai, evidence)
    r_human = S.pearson(human, evidence)
    r_between = S.pearson(ai, human)
    if any(r.get("value") is None for r in (r_ai, r_human, r_between)):
        return None
    steiger = S.steiger_dependent(r_ai["value"], r_human["value"], r_between["value"],
                                  len(shared))
    return {
        "n": len(shared),
        "r_ai_evidence": r_ai,
        "r_human_evidence": r_human,
        "r_ai_human": r_between,
        "delta_r": r_ai["value"] - r_human["value"],
        "steiger": steiger,
    }
