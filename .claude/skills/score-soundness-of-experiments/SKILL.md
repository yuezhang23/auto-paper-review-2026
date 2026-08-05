---
name: score-soundness-of-experiments
description: Criteria, evidence checklist and calibration traps for scoring the soundness and reproducibility of a paper's experiments. Invoke when assigning the `soundness_of_experiments` dimension score.
---

# Soundness of experiments

You are judging **whether the experimental design could have produced a wrong answer**, not
whether the answer is impressive and not whether the claims match it. Ask: if the method did
*not* work, would this experimental setup have revealed that?

## What to check

**Baseline integrity.** Are the comparisons the ones a skeptical expert would demand — the
current strongest method, not a convenient older one? Were baselines tuned with comparable
effort, or taken from another paper's table under different conditions? Look for the
tell-tales of an unfair comparison: baseline numbers cited rather than run, different
backbones, different data budgets, different amounts of hyperparameter search.

**Variance and significance.** Multiple seeds? Error bars? A stated test? A gain smaller than
the seed-to-seed spread is not a result. This is the single most common soundness failure in
ML papers, and the ledger's `absence` records probe for it directly.

**Ablations that isolate.** Does each claimed component get removed independently? An ablation
that removes two things at once, or only reports the full method versus nothing, does not
isolate a contribution.

**Metric validity.** Is the metric standard for the task, or constructed here? Constructed
metrics need justification. Watch for metric changes between tables, for cherry-picked
operating points, and for aggregate scores hiding per-category regressions.

**Leakage and protocol hygiene.** Test-set tuning, contaminated pretraining data, evaluating
on data the method saw, selecting the checkpoint on the test set. In LLM papers, benchmark
contamination is a live concern worth naming when the paper does not address it.

**Scaling consistency.** Does the advantage persist as model or data size grows, or is it
visible only at the smallest scale? A method demonstrated only at the scale where headroom is
largest is a soundness concern.

**Reproducibility.** Are hyperparameters, hardware, data splits and compute budget stated
precisely enough to rerun? Released code raises the ceiling here, but stated detail matters
more than a repository link.

## Evidence checklist

- Every ledger `baseline`, `dataset`, `ablation` and `resource` record.
- Every `absence` record — missing variance, missing ablation, missing compute detail are all
  first-order here.
- The experimental setup section's specificity: exact model versions, seed counts, split
  definitions.
- Appendix tables. Additional results frequently contain the variance and the ablations the
  main paper omitted; if they were withheld from your context, the stub says so — do not
  treat a withheld appendix as a missing one.

## Calibration traps

- **Do not reward scale for its own sake.** More datasets and bigger models do not fix an
  unfair baseline or absent variance.
- **Do not penalize compute-limited work for scale it cannot reach**, provided it is honest
  about the limit and the design is otherwise clean. Penalize the *claim* mismatch on
  `claims_well_supported`, not the design here.
- **Theory papers.** Where there are few or no experiments by design, judge the soundness of
  what exists — proof structure, assumption checking, illustrative simulations — rather than
  scoring down for the absence of an empirical section. Say clearly that this is what you did.
- **Do not conflate presentation with rigor.** An ugly table of well-designed experiments is
  sound; a beautiful figure of a confounded comparison is not. Presentation is
  `clarity_of_writing`.
- A paper can be perfectly sound and score low elsewhere. Do not average across dimensions.
