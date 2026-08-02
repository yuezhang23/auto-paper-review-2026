"""Cross-experiment comparison: does adding a prior work produce better-aligned reviews?

Every arm in :mod:`experiments.registry` — the baseline, each prior-work ablation, the
external model, and the human ceiling — is measured on the same two axes:

**Alignment** — does the review contain what human reviewers actually said?
Issue coverage (overall / major / minor), critical miss rate, extra-concern rate, rating
agreement with the human average, and lexical overlap with the human review text.

**Prediction** — do the resulting scores predict the real accept/reject decision?
Accuracy and macro-F1 from the 7 dimensions, and the AUC of the review's own rating.

Those are separable and can disagree, which is the point of plotting them together: an arm
that raises coverage but not predictive power has improved the *review* without improving
the *area-chair signal*, and that distinction should be visible rather than averaged away.

Nothing here makes LLM calls — it reads artifacts the experiments already produced.
"""

EXPERIMENT = "compare"

__all__ = ["EXPERIMENT"]
