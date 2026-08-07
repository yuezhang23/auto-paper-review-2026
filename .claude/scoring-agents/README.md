# Dimension scoring agents — the control plane for Stage 9b's `agents` backend

One file per quality dimension. Each file **fully determines** how that dimension is
scored: which model runs it, what context it is shown, which tools it may use, which hooks
police those tools, and which skills carry its rules. The Python side
(`review_pipeline/modules/understanding/agent_scorer.py`) is a dispatcher — it reads these
files and runs one Claude Agent SDK agent per requested dimension, concurrently. **Changing
how a dimension is judged is a markdown edit, not a code change.** That is the point: it
makes the context design an ablation variable rather than a hardcoded prompt.

Stage 9b has two backends. `grounded`
(inline in `scorer.py`) is the **default** — all 7 dimensions in one context, one call,
each citing a verified evidence ledger. `agents` is this one. See
`review_pipeline/docs/scoring-redesign.md` for the measurement that made `grounded` the
default; this backend exists to be *measured against it*, and to make per-dimension context
design ablatable.

## File naming

`score-<dimension-key-in-kebab-case>.md`, plus optional variants
`score-<dimension>.<variant>.md`. The canonical dimension key is read from the
`dimension:` field, never inferred from the filename — so a variant can be named freely.

```
score-originality.md                   # the default agent for `originality`
score-originality.norefs.md            # variant: same dimension, different context recipe
```

Select a variant at run time with `--agent-variant norefs` (falls back to the default agent
for any dimension that has no such variant).

## Frontmatter schema

```yaml
---
name: score-originality               # required, unique
dimension: originality                # required, one of tools.DIMENSIONS
description: One line, what this agent judges.
model: inherit                        # inherit = the vendor/model from SCORE_AGENT_VENDOR
skills: [score-originality]           # skills the agent may load
tools: [WebSearch, WebFetch]          # web tools ONLY; see "Tools" below
hooks:
  PreToolUse: [block_openreview]      # script stems in .claude/hooks/
max_turns: 8
effort: low                           # low | medium | high | xhigh | max
context:
  paper_card: true                    # title/abstract + the complete section outline
  ledger: true                        # the shared verified evidence ledger
  related_work: true                  # Module 4's related-paper summaries
  sections:
    raw:  [abstract, intro, related, method, unknown]
    omit: []                          # DANGER: silently dropped, see below
---

Everything below the frontmatter is the agent's system prompt: the dimension-specific
reviewer instructions.
```

### `context.sections` — the ablation axis

Roles come from `rubric.section_role(title)`, which derives a section's role from its
heading with no LLM call. The vocabulary is:

`front abstract intro related background method experiments results ablation discussion
limitations conclusion references appendix admin unknown`

Three-way disposition, and the default is deliberately the safe one:

| listed in | the agent sees |
| --- | --- |
| `raw` | the section's full text under its real heading |
| `omit` | **nothing at all** — the section vanishes |
| neither | a **visible stub**: heading, size, subheadings, and the ledger ids that stand in for it |

**Anything not listed becomes a visible stub, never a silent drop.** This matters more than
it looks. The old scorer dropped unselected sections with a bare `continue`, so the model
could not distinguish "this paper has no ablation study" from "the ablation study was
withheld from you" — and then penalized the paper for the latter. A stub keeps the paper's
complete table of contents in view and states exactly what was withheld.

`omit` exists only so an ablation can measure what silent dropping costs. Don't use it in a
default agent.

Always include `unknown` in `raw`. An unrecognized heading is body text the role classifier
didn't know; the correct failure mode is "we sent it anyway".

### `context.ledger`

The evidence ledger (Pass A, `ledger.py`) is built **once per paper** and shared by every
agent that asks for it — it is not re-extracted per dimension. Records are verbatim quotes
located character-for-character in the paper, plus corroborated `absence` records.

Attaching the full ledger is what keeps per-dimension context slicing honest: a limitation
admitted in the conclusion still reaches `claims_well_supported` through the ledger even
when the conclusion is stubbed for that agent. The ledger's own `dimensions` field is used
for *pointing attention*, never for partitioning — an agent always sees all of it.

### Tools

`tools` may name **only** `WebSearch` and `WebFetch`. Three tools are always granted and
need not be listed: `Skill` (to load the dimension's rules), `TodoWrite`, and the
`submit_score` MCP tool the agent must call to return its verdict.

Filesystem and shell tools (`Read`, `Write`, `Edit`, `Bash`, `Grep`, `Glob`, …) are
**always denied**, by the dispatcher and again by the `block_fs` hook. This is not
tidiness: the ground-truth human reviews live in
`review_pipeline/data/metadata_300.json`, so a scoring agent that can read the repo can
read the answer key.

Granting web access costs real money — web pages are large and the SDK re-bills accumulated
context every turn. By default only `originality` and
`contextualization_relative_to_prior_work` have it, matching the dimensions where prior art
is genuinely the object of judgment.

### `hooks`

Stems of scripts in `.claude/hooks/`, run under the same stdin/stdout JSON protocol Claude
Code uses for its own command hooks — so each script works both as a per-agent hook here
and as a project hook in `settings.json`.

| hook | what it enforces |
| --- | --- |
| `block_openreview` | denies any web call mentioning OpenReview — the paper's human reviews |
| `block_web` | denies all web calls; attached to exactly those agents with no web grant |
| `block_fs` | denies filesystem/shell tools |

`block_openreview` and `block_fs` are attached to every agent whether listed or not. Listing
them is documentation, not activation; you cannot opt out.

**`block_web` is derived from `tools`, not read from the frontmatter.** An agent with an empty
`tools` always gets it; an agent holding `WebSearch`/`WebFetch` never does, however the file is
written. Listing it (as the five no-web files do) is documentation like the other two. This
used to be honoured literally, which broke in both directions: an agent that forgot to list it
silently ran with no web guard, and `variants.yaml`'s `allweb` arm — which sets `tools` and
never touches `hooks` — granted web to five agents that kept the hook denying every web call,
so the arm quietly measured `default`. `validate()` now fails any agent whose grant and guard
disagree, and the ablation runner checks every variant.

## What lives here vs. what lives in Python

| concern | home | why |
| --- | --- | --- |
| per-dimension reviewer rules, criteria, failure modes | `.claude/skills/score-<dim>/SKILL.md` | agent-facing prose, ablatable |
| per-dimension context recipe, tools, model, turns | this directory | the ablation surface |
| tool policy enforcement | `.claude/hooks/` | protocol-compatible, testable standalone |
| the 1–10 band meanings (all dimensions) | `tools.SCORE_SCALE_GUIDE` | shared by **both** backends; one source of truth |
| per-dimension numeric band anchors | `rubric.DIMENSION_ANCHORS` | shared by **both** backends; one source of truth |
| dimension key list | `tools.DIMENSIONS` | one source of truth |

The last three are deliberately **not** restated in these files or in the skills. Both
scoring backends inject them, and an earlier version of this system had the scale written
twice with different wordings in `tools.py` and `SKILL.md`, with nothing deciding which won.
If you want to ablate the scale, change it in `tools.py` and both backends move together.
