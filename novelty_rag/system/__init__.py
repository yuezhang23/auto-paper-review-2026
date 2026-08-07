"""``system/`` — the thing under test. The ``train.py`` of karpathy/autoresearch.

Everything here is fair game for the loop to change. Everything in ``bench/`` is not. That line
is the whole design: freezing the evaluator, in autoresearch's own words, "stops the agent from
making the test easier instead of the model better."

The tunable surface is deliberately narrow and declarative — ``system/policy.yaml``, validated by
``system/policy.py``. The loop edits that file, and the file alone, for as long as tuning the
existing knobs keeps paying. Only when it stops paying does the stagnation hatch let an agent add
a new **channel module** under ``system/channels/``, which is the one place new code enters.

The pipeline, in order:

    claims.py      the target's ≤3 quote-verified novelty claims  (vendored from p01_e2)
    retrieve.py    run the policy's enabled channels, fuse, cap   → a ranked candidate pool
    adjudicate.py  the matched-setting comparability gate         (vendored from p01_e2)
    graph.py       claims × sources, typed edges with provenance  → the artifact a human reads

``adjudicate.py`` and ``claims.py`` are **vendored rather than imported**. This package may not
import ``experiments.*`` (an AST scan enforces it), and the tests *may* — which is exactly the
asymmetry that lets the vendored contract be diffed against its upstream source without the
shipped code taking the dependency.
"""
from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent

#: The single tunable file. The loop rewrites this and nothing else.
POLICY_PATH = PACKAGE_ROOT / "policy.yaml"

#: Where the stagnation hatch may add a new retrieval channel.
CHANNELS_DIR = PACKAGE_ROOT / "channels"

__all__ = ["PACKAGE_ROOT", "POLICY_PATH", "CHANNELS_DIR"]
