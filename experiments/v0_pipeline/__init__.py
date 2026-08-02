"""**v0** — the unmodified `review_pipeline`, treated as an experiment arm.

Not prior work: this is the system every prior-work experiment is measured against. It is
named `v0` everywhere — package, arm id, results directory — so a report never has to
explain which "baseline" is meant. A prior work that replaces a v0 stage produces a hybrid
arm (use case 1.2); a prior work that measures v0 produces an eval harness (use case 2).

The arm swaps no modules, which also makes it the driver's contract test: any difference
between what it emits and what `python -m review_pipeline.main` emits is a bug in
:mod:`experiments.common.driver`, not an experimental effect.
"""

EXPERIMENT = "v0_pipeline"
ARM = "v0"

__all__ = ["EXPERIMENT", "ARM"]
