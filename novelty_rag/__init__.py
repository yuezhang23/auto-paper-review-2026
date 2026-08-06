"""``novelty_rag`` — a reviewer-grounded novelty tester.

Real ICLR reviewers, arguing about the 300 papers in ``review_pipeline/data/metadata_300.json``,
*named the prior work* they believed anticipated each one. That turns their reviews into a
**held-out retrieval oracle**: an answer key for what a novelty retriever should have found.

The package has two halves, and they are deliberately separate processes:

- ``bench/`` builds and scores that oracle. It is **frozen** — the ``prepare.py`` of
  karpathy/autoresearch. Nothing that tunes the system may edit it, so the system cannot be
  improved by making the test easier.
- ``system/`` is the thing under test: claim extraction, retrieval channels, and the
  adjudication contract vendored from ``experiments/p01_e2_novelty_gate``. Its only tunable
  surface is ``system/policy.yaml`` — the ``train.py`` analogue.

``loop/`` drives one against the other, keeping or discarding each change against an
append-only ledger.

Two boundaries are load-bearing:

1. **This package may import ``review_pipeline.*``; it must not import ``experiments.*``.**
   An AST scan in the tests enforces it. The one exception is the tests themselves, which
   import ``experiments.p01_e2_novelty_gate`` to prove the vendored adjudicator has not
   drifted from its source — the test may reach across the boundary precisely so the package
   does not have to.
2. **The gold set never reaches the system.** ``bench/`` writes a projected ``public.json``
   holding only what the system is allowed to know; every prompt the system sends is logged
   and scanned for gold needles before any metric is emitted.
"""
from __future__ import annotations

from pathlib import Path

#: Repo root — ``novelty_rag/`` sits directly beneath it, beside ``review_pipeline/``.
ROOT = Path(__file__).resolve().parents[1]

PACKAGE_ROOT = Path(__file__).resolve().parent
GOLDSET_DIR = PACKAGE_ROOT / "goldset"
CACHE_DIR = PACKAGE_ROOT / "cache"
RUNS_DIR = PACKAGE_ROOT / "runs"

#: Bumped when a prompt changes, so cached artifacts recompute instead of going stale.
#: Mirrors the convention in ``experiments/p01_e2_novelty_gate/__init__.py``.
PROMPT_VERSIONS: dict[str, str] = {
    "mine": "mine.v1",
    "resolve": "resolve.v1",
    "query": "query.v1",
    "hyde": "hyde.v1",
}

#: Bumped when ``system/policy.py``'s schema changes shape.
POLICY_SCHEMA_VERSION = 1

__all__ = [
    "ROOT",
    "PACKAGE_ROOT",
    "GOLDSET_DIR",
    "CACHE_DIR",
    "RUNS_DIR",
    "PROMPT_VERSIONS",
    "POLICY_SCHEMA_VERSION",
]
