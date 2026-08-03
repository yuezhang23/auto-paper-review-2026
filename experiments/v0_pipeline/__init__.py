"""**v0** — the unmodified `review_pipeline`, treated as an experiment arm.

Not prior work: this is the system every prior-work experiment is measured against. It is
named `v0_<vendor>` everywhere — arm id, cache layer, results directory — so a report never
has to explain which "baseline" is meant, nor which model produced it. A prior work that replaces a v0 stage produces a hybrid
arm (use case 1.2); a prior work that measures v0 produces an eval harness (use case 2).

The arm swaps no modules, which also makes it the driver's contract test: any difference
between what it emits and what `python -m review_pipeline.main` emits is a bug in
:mod:`experiments.common.driver`, not an experimental effect.
"""

EXPERIMENT = "v0_pipeline"
#: Arm-name prefix. The arm itself is always ``v0_<vendor>``: the model is part of the
#: identity of a baseline, and a bare ``v0`` hid which one produced a given result.
ARM = "v0"

__all__ = ["EXPERIMENT", "ARM"]
