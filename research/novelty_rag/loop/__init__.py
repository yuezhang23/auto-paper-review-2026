"""``loop/`` — the driver. Reads ``bench/``, edits ``system/``, keeps or discards.

    read incumbent policy
      → propose an edit
      → apply it
      → run the system over the dev split
      → score it against the frozen oracle
      → keep iff the paired delta on the headline metric clears zero
      → else revert
      → write a row to the ledger and a scorecard PNG

Two decisions here are not the obvious ones.

**The accept test reads an interval, not a point.** ``bootstrap_paired_delta(...).ci_low > 0``,
paper-paired against the incumbent. At n≈30 a positive point estimate is very often noise, and a
loop that accepts on point estimates hill-climbs the noise — it will happily run for forty
iterations producing a policy that is worse than where it started and a ledger that says
otherwise.

**Stagnation escalates the *kind* of change, not the search temperature.** After
``STAGNATION_PATIENCE`` consecutive discards, the knobs have stopped paying and turning them
harder will not help. The hatch instead lets an agent write a **new channel module** — one file,
under ``system/channels/`` — and registers it in the policy schema. That is the only path by
which new code enters the system, and it is the loop's answer to your "inject new ideas if
iteration loops do not make progress for a long time".

The loop may read the gold set; it is the human's tool, not the system. What it may **not** do is
let anything gold-derived reach a prompt, so the proposer is shown aggregates and query text —
never a gold title. The contamination firewall is the backstop, and it fires on prompts, so even
a hatch-written channel that hardcoded an answer would quarantine the paper rather than score it.
"""
from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent

#: Consecutive discards before the stagnation hatch opens. Five is a judgement call: low enough
#: that a dead end is not explored for an hour, high enough that three unlucky bootstraps in a
#: row do not trigger a code-writing agent.
STAGNATION_PATIENCE = 5

__all__ = ["PACKAGE_ROOT", "STAGNATION_PATIENCE"]
