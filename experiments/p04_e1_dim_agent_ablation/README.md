# p04 · e1 — Stage 9b scoring ablation

Does scoring a paper with **one agent per dimension, each shown a tailored slice of the
paper**, produce different scores than **one shared context answering all seven at once** —
and if so, is the difference worth 4–6× the input?

`docs/scoring-redesign.md` argued from rendered context sizes that it is not, and the
single-context backend (`scorer_grounded`) shipped as the default on that basis. The argument
was never checked against actual scores. This package checks it.

```bash
# what it would do and cost — 0 API calls
python -m experiments.p04_e1_dim_agent_ablation.run --dry-run

# look before spending
python -m experiments.p04_e1_dim_agent_ablation.run --limit 2

# the default grid
python -m experiments.p04_e1_dim_agent_ablation.run

# two arms only
python -m experiments.p04_e1_dim_agent_ablation.run --arms sc_grounded sc_agents

# regenerate the report from artifacts already on disk — 0 API calls
python -m experiments.p04_e1_dim_agent_ablation.run --report-only --run-id <id>
```

## The grid

| arm | backend | what it isolates |
| --- | --- | --- |
| `sc_grounded` | grounded | The shipped default. Everything else is measured against it. |
| `sc_agents` | agents · `default` | The multi-agent design with per-dimension tailored contexts. |
| `sc_agents_fullraw` | agents · `fullraw` | Every agent sees the identical full paper. vs `sc_agents` isolates **tailoring**; vs `sc_grounded` isolates **the split**, context held constant. |
| `sc_agents_silent` | agents · `silent` | Withheld sections vanish instead of showing as stubs — the pre-redesign bug, priced in score points. |
| `sc_agents_noledger` | agents · `noledger` | How much grounding comes from Pass A rather than the prose. |
| `sc_agents_noweb` | agents · `noweb` | The one capability the agents backend has that grounded does not. |

Two single-dimension arms exist but are out of the default grid (`--arms
sc_agents_only_originality …`): they answer a different question — what a per-dimension
iteration loop costs — and a subset arm feeds nothing downstream, because
`dimension_scores.flatten` drops any paper missing a dimension rather than filling a default.

Arms are declared in `arms.py` and reachable from `registry.scoring_arms()`. They are
deliberately **not** `registry.Arm`s: an `Arm` is a review-producing system occupying a
prior-work slot, and the registry's tests enforce that every non-reference arm comes from a
paper. A scoring arm is an internal v0 configuration that produces no reviews.

## Cost control

**The evidence ledger is built once per paper and shared by every arm.** Pass A is
arm-independent, so an N-arm sweep costs one extraction (4 calls/paper) plus N judgments, not N
of each. It is cached in `results/p04_e1_dim_agent_ablation/ledger/<stem>.json` and reused
across invocations, so **adding an arm later is paid at the judgment price only**.

That sharing is also what makes the comparison clean: every arm reasons over identical
evidence, so a score difference is attributable to the context and the prompt rather than to
two different readings of the paper.

Per paper, the default grid is roughly 4 ledger calls + 1 grounded call + 35 agent runs
(5 agent arms × 7 dimensions). `--dry-run` prints the exact count before you spend it.

## Reading the report

**`Dup.`** is context chars divided by paper chars. One shared context sits near 1.0×; one
agent per dimension multiplies it by roughly the dimension count, less whatever tailoring
removes. On the sample paper the measured values are 1.0× / 3.8× / 5.6× for
grounded / tailored agents / untailored agents — which reproduces the redesign doc's 5.2×
figure independently.

**Dollar figures are deliberately absent.** The Agent SDK runs the Claude Code CLI, which
prices every request at Anthropic rates whatever endpoint it is pointed at, so a dollar figure
on DeepSeek is Anthropic pricing applied to another vendor's tokens. `run.json` records it as
`cost_basis: anthropic-cli-estimate`. Billed input tokens are the vendor-invariant currency.

**`Defaulted`** counts dimensions where the agent never submitted a score and a neutral 5 was
substituted. Those are not judgments. An arm with a high defaulted count has a reliability
problem, and its agreement numbers are pulled toward the middle by construction — check this
column before reading any delta.

**Deltas are directional.** At this corpus size an improvement claim is not supportable and
none is made. The bar is non-inferiority: `Within ±1` at or above 0.90. A high `Identical`
rate is itself a result — it means the ablated variable changed nothing.

**The anchoring check** tests the single-context design's one real theoretical weakness: seven
scores drawn from one reading may correlate more than seven drawn from seven contexts. Compare
`sc_grounded` against `sc_agents_fullraw`, which holds context constant and varies only the
split.

## Artifacts

```
results/p04_e1_dim_agent_ablation/
  ledger/<stem>.json                  Pass A, shared by every arm, reused across runs
  <run-id>/run.json                   full envelope: per-paper × per-arm cells + telemetry
  <run-id>/scores_<arm>.json          {stem: {dim: score}} — found by dimension_scores.find
  <run-id>/report.md                  the tables above
```

`scores_<arm>.json` is written only for full-7 arms, in the shape and location
`experiments.common.dimension_scores.find` globs for — so a new scoring arm becomes visible to
the novelty gate (`p01_e2`) and the comparison report with no further wiring.
