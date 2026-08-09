"""**p04 · e1** — what does per-dimension context design actually buy?

The scorer can score a paper two ways, and until now nobody had measured the difference.
``scorer``'s grounded backend renders one context and answers every dimension in one call.
``agent_scorer`` runs one autonomous agent per dimension, each shown a different slice of the
paper according to its ``.claude/scoring-agents/score-<dimension>.md`` recipe. The second is
the older
design and the more intuitive one — a specialist reviewer per dimension, each reading what
matters to them — and ``docs/scoring-redesign.md`` argues from token counts that it is 5x the
input for tailoring that was 62-81% byte-identical.

That argument was made from *rendered context sizes*, never from scores. This package closes
the gap: it runs both backends, and the context ablations of the multi-agent one, over the same
corpus with the same evidence ledger, and reports what changed in the numbers.

**The ledger is paid once per paper and shared by every arm.** Pass A is arm-independent — the
same verified quotes serve every backend and variant — so an N-arm sweep costs one extraction
plus N judgments, not N of each. That is what makes the grid affordable, and it is also what
makes the comparison clean: every arm reasons over identical evidence, so a score difference is
attributable to the context and the prompt rather than to two different readings of the paper.

## The questions, and the arm that answers each

| question | arms compared |
| --- | --- |
| Does tailoring the context per dimension change the score at all? | `sc_agents` vs `sc_agents_fullraw` |
| Does the whole multi-agent split change the score? | `sc_grounded` vs `sc_agents_fullraw` |
| What did the old silent-drop bug cost? | `sc_agents` vs `sc_agents_silent` |
| How much grounding comes from Pass A rather than the prose? | `sc_agents` vs `sc_agents_noledger` |
| Is web access earning its cost on the two prior-art dimensions? | `sc_agents` vs `sc_agents_noweb` |

## What is measured

**Cost, in tokens rather than dollars.** The Agent SDK's CLI prices every request at Anthropic
rates whatever endpoint it is pointed at, so a dollar figure on DeepSeek is Anthropic pricing
applied to another vendor's tokens — the scorer labels it ``anthropic-cli-estimate`` for that
reason. Billed input tokens, and ``context_duplication_ratio`` (context chars over paper
chars), are vendor-invariant and are what the 5x claim is actually about.

**Groundedness.** Every arm cites ledger record ids against the same ledger, so
``quote_verified_rate``, the share of dimensions grounded in a verified quote, and the count of
invented ids are directly comparable across arms.

**Agreement.** Per-dimension deltas against the human committee scores where the corpus has
them, and pairwise arm-vs-arm deltas. At this corpus size these are directional: **an
improvement claim is not supportable here and none is made.** The bar is non-inferiority —
whether an arm's deltas sit within ±1.0 of the reference arm's.

**Inter-dimension correlation.** The honest risk of one shared context is anchoring: seven
scores drawn from one reading may correlate more than seven drawn from seven. This is free to
compute from the artifacts and is reported per arm, so the single-context design's main
theoretical weakness is measured rather than assumed away.

## Scope, stated honestly

The corpus here is small, and ``compare/run.py`` already gates its accept/reject classifier at
``len(rows) >= 10`` and reports ``—`` below that. "Does this backend predict decisions better"
is **structurally unmeasurable** at this scale; per-dimension deltas and cost are what the data
can carry. Repeat-sampling for stability (``--stability``) multiplies spend by the repeat count
and is off by default.
"""

EXPERIMENT = "p04_e1_dim_agent_ablation"

#: Bumped when a prompt changes so cached artifacts recompute instead of going stale. The
#: agent prompts live in markdown under ``.claude/scoring-agents/``, so their contribution
#: to identity
#: is the per-agent fingerprint recorded in each run's ``run.json`` rather than a version here.
PROMPT_VERSIONS = {"ledger": "ledger.v1", "agents": "agents.v2"}

__all__ = ["EXPERIMENT", "PROMPT_VERSIONS"]
