"""``bench/`` — the frozen half. The ``prepare.py`` of karpathy/autoresearch.

Everything here defines *the test*: how a reviewer's novelty argument becomes a gold record, how
a reviewer-written name becomes a canonical paper, which papers are dev and which are test, what
the metrics are, and the seed the bootstrap runs on.

**Nothing that tunes the system may edit this directory.** That separation is the entire reason
autoresearch works — quoting its own `program.md`, freezing the evaluator "stops the agent from
making the test easier instead of the model better." Enforced three ways: ``FROZEN`` records a
sha256 per path and a test asserts they match; ``.claude/hooks/block_frozen.py`` denies edits by
tool policy; and an AST test asserts ``bench/`` imports neither ``system.policy`` nor
``system.retrieve``, so the metric cannot become a function of the thing it measures.

Two constants live here rather than in a policy, and their absence from the tunable surface is
deliberate:

- ``BOOTSTRAP_SEED`` — a tunable seed is the purest possible way to make the test easier.
- ``K_VALUES`` — strictly below any allowed candidate cap, so a policy cannot raise its recall
  by raising the cap and retrieving more of everything.
"""
from __future__ import annotations

#: Bumped when a mining or resolution prompt changes, so cached artifacts recompute rather than
#: going stale. A warm cache that answers with the *old* prompt's output would report it as the
#: new prompt's result — a silent false negative written permanently into the loop's ledger.
MINE_VERSION = "mine.v2"   # v2: identifiers backfilled from reviewer-written links
RESOLVE_VERSION = "resolve.v2"  # v2: url_id_verified channel, keyless id lookup
GOLD_VERSION = "gold.v1"
ORACLE_VERSION = "oracle.v1"
CITATIONS_VERSION = "citations.v1"

#: Frozen. The resampling seed for every bootstrap in this package.
BOOTSTRAP_SEED = 42
N_BOOTSTRAP = 2000

#: Frozen. The cutoffs every recall metric is reported at.
#:
#: ``system/policy.py`` validates ``max(K_VALUES) <= final_cap <= 60``. That bound is what closes
#: the most obvious way to game a recall metric. ``recall@k`` reads only the top *k* of the fused
#: ranking, so as long as the pool is at least *k* deep, **the cap cannot influence it at all** —
#: enlarging the pool appends candidates below rank k and changes nothing above it. Were the cap
#: allowed below 40, ``recall@40`` would silently become "recall at whatever the pool happened to
#: hold", and a policy could improve it by simply asking for more.
K_VALUES: tuple[int, ...] = (20, 40)

#: The one number the loop hill-climbs. Named here so the ledger, the report and the stopping
#: rule cannot disagree about what was being optimized.
HEADLINE_METRIC = "recall_absent_at_20"

__all__ = [
    "MINE_VERSION",
    "RESOLVE_VERSION",
    "GOLD_VERSION",
    "ORACLE_VERSION",
    "CITATIONS_VERSION",
    "BOOTSTRAP_SEED",
    "N_BOOTSTRAP",
    "K_VALUES",
    "HEADLINE_METRIC",
]
