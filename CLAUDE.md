# CLAUDE.md

Guidance for Claude Code working in this repository.

This file is the **map**, not the manual. Where a subsystem has its own doc, that doc is
authoritative and this file only says enough to route you there:

| subsystem | authoritative doc |
| --- | --- |
| the research half as a whole (novelty benchmark, experiments, dashboard) | `research/README.md` |
| the novelty benchmark | `research/novelty_rag/README.md` |
| experiment packages, arms, and the conventions they hold to | `research/experiments/README.md`, `research/experiments/TRIALS.md` |
| the `agents` scoring control plane (schema, context recipes, tool policy, hooks) | `.claude/scoring-agents/README.md` |
| what a dimension's reviewer is told to look for | `.claude/skills/score-<dim>/SKILL.md` |
| shared scoring conduct + evidence rules | `.claude/skills/paper-quality-rubric/SKILL.md` |
| why `grounded` is the default scoring backend | `research/docs/scoring-redesign.md` |
| the browser view | `research/dashboard/README.md` |
| the multi-user product (accounts, billing, chatbot, review/novelty-check jobs) | `saas/README.md` |

## What this repo is

Research code for one question: **when a machine judges a paper, can you tell whether the
judgement is grounded?**

Two benchmarks answer versions of it, over a shared library of primitives. The repo splits into
three top-level pieces:

```
paperlib/        what everything needs: paper text, matching, metadata, clients, the scorer
research/        the two benchmarks — see research/README.md
  novelty_rag/     does retrieval find the work a reviewer said anticipated this paper?
  experiments/     do techniques from prior work let us check a dimension score?
  dashboard/       a read-mostly browser view over experiments/results/
  docs/            design proposals: scoring-redesign.md, llm-routing.md
  prior_work/      the papers experiments/ borrows from (PDFs git-ignored, index tracked)
  data/            the corpus (git-ignored): metadata_300.json, samples/, human_ds.json
saas/            the multi-user product built on top of the above — see saas/README.md
  review/pipeline/ the restored CLI batch tool, vendored here: markdown/PDF in, ICLR-style
                    review or dimension scores out — see below
.claude/         the scoring control plane both backends read
```

**`paperlib/` sits at the true top level, not inside `research/`,** because `saas/` depends on
it too (6 call sites) — nesting it under `research/` would have made a product dependency reach
across a directory boundary meant to separate the two halves. `research/`'s three packages
(`novelty_rag`, `experiments`, `dashboard`) stay nested there because nothing outside `research/`
imports them.

**The review-generating pipeline was removed, then restored, then merged into `saas/review/`.**
The two benchmarks (`novelty_rag/`, `experiments/`) never used it and still don't — they're built
on `paperlib/`, the newer, better-grounded primitives that were extracted from the pipeline when
it was removed (quote-verified evidence ledger, Claude-Agent-SDK dimension scorers). What came
back is the CLI batch tool itself — markdown or PDF in, ICLR-style prose review or dimension
scores out, with its own `infra/`, `modules/` and `eval/` — pulled from `origin/main` verbatim at
the user's request so `saas/` has something to wrap for review generation and OCR, and it now
lives at `saas/review/pipeline/`, alongside `saas/review/`'s own `service.py`/`tasks.py`/
`router.py` that wrap it for the product's fast path — one `review/` directory instead of two
places named for the same thing. Its internal imports are fully qualified
(`saas.review.pipeline.modules.X`), so it needs nothing beyond the repo root on `sys.path` the
way the rest of `saas/` already does.

**Most of what it duplicated from `paperlib/` was byte-identical or comment-only drift, not a
real second implementation** — `textmatch.py`, `arxiv_client.py`, `clients.py`, `scoring/
rubric.py` and `paper_prep.py` had diverged only in import paths and retired "Stage 9b"/"Module
2" wording, so the pipeline's own copies were deleted and every caller (inside the pipeline and
in `saas/papers.py`) now imports these directly from `paperlib`. What's left genuinely
**diverged** and stays a separate, frozen-at-restore copy on purpose — `paperlib/cache.py` grew
variant-suffix caching and stage aliasing the pipeline never needed, `paperlib/config.py` tunes
different retrieval-pool sizes and adds MinerU settings the pipeline doesn't use (it has its own
DeepSeek-OCR backend), and `scoring/ledger.py`, `scoring/scorer.py` and `tools.py` evolved real
new scoring logic — swapping those would change what the restored CLI pipeline actually outputs,
not just where its code lives. Nothing in `novelty_rag/` or `experiments/` depends on any of it
either way.

Three consequences worth knowing before you trust an artifact from the two benchmarks:

- **Stage numbering is retired.** "Stage 9b", "Module 3" and the rest referred to boxes in a
  flowchart that no longer exists. Prose says what a thing *is* now — *dimension scoring*, *the
  section splitter*. Old **data keys** were deliberately not renamed (`dimension_scores`,
  `paper_structure`, `ranked_papers`), because renaming them would orphan every cached artifact
  on disk.
- **Some caches can be read but no longer written.** `research/experiments/step_outputs/` and
  `research/step_outputs/` hold `ranked_papers`, `summaries` and `paper_md` from pipeline runs.
  `p01_e2_novelty_gate` reads the first as an optional enrichment (it builds its own pool from
  the paper's bibliography either way), and `paperlib.utils.load_cached_summaries` reads the
  second. Neither can be regenerated. Treat them as frozen history: **if a paper is not in
  them, the code must degrade rather than fail**, which is how both callers already behave.
  (`paperlib/` sits outside `research/`, so `utils.py` reaches into `research/step_outputs` and
  `research/experiments/step_outputs` explicitly rather than via a parent of its own path.)
- **`experiments/registry.py` records the removal.** The retired slots stay declared with
  `Status.RETIRED` and a reason. Do not "tidy" them away — the file exists to distinguish "we
  looked and there was nothing there" from "we built it and dropped it".

## Setup

Python 3.12. Secrets live in `.env` at repo root (git-ignored), loaded by `paperlib/config.py`.
Required: `TAVILY_API_KEY`, `DEEPSEEK_API_KEY`. `ANTHROPIC_API_KEY` only for the `agents`
scoring backend; `MINERU_API_TOKEN` only for PDF input. Every override — models, base URLs,
cache dir, worker counts, retrieval caps — is read from the same file; see `config.py`.

```bash
pip install -r paperlib/requirements.txt
pip install -r research/experiments/requirements.txt
pip install -r research/dashboard/requirements.txt
pip install -r saas/review/pipeline/requirements.txt   # only if running the restored CLI pipeline or saas/
pip install -r saas/requirements.txt                   # only for the saas/ product layer
```

`paperlib/` is a top-level package that both `research/` and `saas/` import unqualified
(`paperlib.X`) — no extra `PYTHONPATH` entry needed for it, since the repo root is already on
`sys.path` for any invocation run from there. `research/`'s own packages (`novelty_rag.X`,
`experiments.X`, `dashboard.X`) are imported unqualified too, so anything that isn't `pytest`
(which reads `pythonpath = ["research"]` from `pyproject.toml` automatically) needs
`export PYTHONPATH=research` before running a bare `python -m ...` command. `saas/`'s vendored
review pipeline is imported fully qualified (`saas.review.pipeline.X`), so it needs nothing
beyond the repo root itself being on the path.

The corpus in `research/data/` is git-ignored real reviewer data. Tests that need it skip when
absent — `research/experiments/tests/test_corpus.py` asserts a 22-paper sample set, so it fails
rather than skips on a *partial* local corpus.

### Markdown input format (images)

Paper markdown has the **images stripped but their positions preserved** as `![](images/2_0.jpg)`
placeholders, with the figure's in-text citation and caption kept. So anything reasoning over a
paper sees where a figure sits and what it is said to show — never the image bytes.

## `paperlib/` — the shared library

A **library, not a pipeline**: no orchestrator, no entry point, no opinion about what you do
with a paper. Every module is a primitive that at least two callers would otherwise have
re-implemented. It imports nothing first-party; `experiments/` and `novelty_rag/` import it and
never each other.

| group | modules |
| --- | --- |
| paper text | `sections` (deterministic `##` split + `normalize_heading`) over `paper_prep`; `pdf2md` |
| deterministic matching | `textmatch`, `titlematch`, `baselines`, `cutoff` |
| bibliography + metadata | `references`, `citation_match`, `arxiv_client` |
| infrastructure | `config`, `clients`, `tools`, `cache`, `utils` |
| dimension scoring | `scoring/` — `rubric` → `context` → `ledger` → `scorer` → `agent_scorer` |

The matching four are shared **because a second implementation would silently disagree with the
first**, and the disagreement would be invisible in the numbers:

- `cutoff.py` — when was the target written. Resolution order: `recorded` → explicit date → the
  target's own arXiv `published` → `max(venue_floor, bibliography_floor + 3mo)` → venue → **no
  filtering**. The bibliography is a *lower* bound and biased low, so it may only ever **loosen**
  the venue floor, never tighten it — tightening would move a year of real prior work out of
  view, silently, in the direction that flatters novelty. Everything **fails open**: an
  unresolvable date means no filter, never a guess.
- `titlematch.py` — are these two titles the same work. **Not** `textmatch.py`, which locates a
  span and carries an offset map.
- `baselines.py` — does this name refer to that paper; recognizes `LoZO` as *Low-rank
  Zeroth-Order*.

`clients.py` is the **only** place an API client is constructed (`PipelineClients.build()`), and
owns `deepseek_chat()` (OpenAI-compatible SDK, `thinking` mode, retry) and `get_tool_call()`.
`tools.py` holds the canonical `DIMENSIONS`, `DIMENSION_DESCRIPTIONS`, `SCORE_SCALE_GUIDE` and
the two scoring schemas. `config.py` loads `.env` **and a tokenizer at import**, which is why
callers import it lazily inside functions.

### `paperlib/scoring/` — dimension scoring

Integer 1–10 on each of the 7 `DIMENSIONS`, or any subset. Two backends, one evidence base, so
their outputs are comparable.

**Pass A — the evidence ledger** (`ledger.py`), used by both. One sharded read of the paper
(shards role-partitioned by `rubric.SHARDS`, run in parallel) produces `records`, each pinning a
reviewable fact to a **verbatim quote** located character-for-character by `textmatch.py`, so a
hallucinated quote is caught before any judgment reads it. Ids (`E001…`) are assigned by our
code, never by the model. `kind: "absence"` records state what the paper does *not* contain,
each corroborated by a deterministic regex probe; a record the probe contradicts is dropped. The
ledger is **paper-level, not dimension-level** — built once and shared, its `dimensions` field
pointing attention rather than partitioning.

**`grounded` (default)** — inline in `scorer.py`. One context, one structured call, every
requested dimension answered together, each citing ledger ids. `tools.grounded_score_tool(dims)`
builds the schema per call — listing all 7 as required when one was asked for makes the model
invent the other six — and enforces the ordering **ids → rationale → score**. Context order is
`paper card → body → related work → ledger → anchors`: long stable material first, short varying
instruction last.

**`agents`** — `agent_scorer.py`. One autonomous Claude Agent SDK agent per dimension, run
concurrently, **configured entirely from `.claude/scoring-agents/score-<dimension>.md`**; Python
contributes no judgment of its own. Not the default — the split renders ~4–6× the input of one
shared context — but it does two things the single-context backend structurally cannot: it makes
**per-dimension context an experimental variable**, and it lets only the two prior-art dimensions
hold web tools. It is also cheaper for a **single dimension**, so it is the right one for
iterating on a rubric.

**Both backends audit through one function**, `ledger.audit_citations`, so `grounded` and
`defaulted` mean the same thing in both artifacts and `run_info` carries `n_defaulted` on each.
An ungrounded score is reported as `grounded: false`, never silently rewritten.

**Dimension subsetting.** Both return **only** the requested keys — nothing pads a missing
dimension with a neutral 5. The subset, backend and variant all enter the cache key
(`dimension_scores@<tag>`), so two configurations can never read each other's answers.

**Vendor.** Orchestration always runs on the Agent SDK; the model behind the agents is
vendor-routed and defaults to **DeepSeek**. `SCORE_AGENT_VENDOR` selects it;
`clients.agent_sdk_target()` maps a vendor to its model plus an env dict merged into
`ClaudeAgentOptions.env`. `SCORE_AGENT_CONCURRENCY` (default 4) bounds agents in flight;
`max_turns` and `effort` come from each agent's frontmatter. `SCORE_MAX_BUDGET_USD` is **off by
default on non-Anthropic vendors** — the CLI prices any endpoint at Anthropic rates, so a small
cap trips immediately and kills agents before they submit.

**Cost is reported in tokens, not dollars,** for the same reason: a `total_cost_usd` on DeepSeek
is Anthropic pricing applied to another vendor's tokens, labelled
`cost_basis: "anthropic-cli-estimate"`. The vendor-invariant metric is
`context_duplication_ratio` (context chars ÷ paper chars): on sample 585, **1.12× grounded, 3.8×
tailored agents, 5.5–5.6× untailored**.

**Section disposition is decided without an LLM** — `rubric.section_role(title)` derives a role
from the heading by rule, and withheld sections are rendered as **visible stubs**, never dropped.
Rendering primitives are shared by both backends in `context.py`, so the two contexts differ only
where a recipe says they should.

Free introspection, no API call:

```bash
python -m paperlib.scoring --list-dimensions
python -m paperlib.scoring --validate-agents          # run after ANY .claude/ edit
```

## The `.claude/` control plane

For the `agents` scoring backend this directory **is the implementation**; `agent_scorer.py`
reads it and dispatches.

```
.claude/
  scoring-agents/     README.md (the schema — read it first), score-<dim>.md,
                      score-<dim>.<variant>.md, variants.yaml
  skills/             paper-quality-rubric/ (shared conduct + evidence rules),
                      score-<dim>/ (that dimension's criteria and calibration traps)
  hooks/              block_openreview.py, block_fs.py, block_web.py, block_frozen.py
  settings.json       project hooks for interactive sessions
```

**Why `scoring-agents/` and not `agents/`.** Claude Code globs `.claude/agents/*.md` and loads
each as one of *its* subagents under a different frontmatter schema — it reads
`name`/`description`/`tools`/`model` and ignores `dimension`, `skills`, `context` and `hooks`.
Living there, these files said one thing to `agent_scorer.py` and another to Claude Code, which
read `tools: []` as *unrestricted* and attached no hooks, making the five no-web dimensions
interactively invocable agents holding filesystem tools one directory from the answer key. One
directory name retires the whole class: one file, one schema, one reader. `skills/` and `hooks/`
stay put — the SDK needs to find those.

| you want to change | edit |
| --- | --- |
| what a dimension's reviewer looks for | `.claude/skills/score-<dim>/SKILL.md` |
| which sections a dimension sees, its tools, model, turns | `.claude/scoring-agents/score-<dim>.md` |
| a tool-policy rule | a script in `.claude/hooks/` |
| a whole-grid ablation arm | `.claude/scoring-agents/variants.yaml` |
| the 1–10 scale or a dimension's band anchors | `paperlib/tools.py` / `scoring/rubric.py` — **not** here |

## `novelty_rag/` — the reviewer-grounded novelty tester

When a real ICLR reviewer argued a paper was not novel *and named the work that anticipated it*,
does a retrieval system independently surface that work? That turns the human reviews into a
**held-out retrieval oracle** — the thing `experiments/p01_e2_novelty_gate` lacks, since its pool
is the target's own bibliography and *a paper does not cite the work that scoops it* (measured:
1 of 13, so that pool caps near **8% recall**).

Three halves — `bench/` the frozen oracle, `system/` the thing under test (tunable surface is
`policy.yaml` alone), `loop/` the propose → measure → keep-or-revert driver — which is
`karpathy/autoresearch` restated. **Freezing the evaluator is what makes the loop mean anything**,
enforced three ways: sha256 pins in `bench/FROZEN.py`, the `block_frozen` hook, and an AST scan
proving `bench/` never imports `system`.

Four invariants worth knowing before editing:

- **Standalone except for `paperlib`.** No `experiments.*` import anywhere, **tests included** —
  AST-enforced in both directions, so the two trees can move apart. The vendored p01_e2 contract
  is diffed against its source by naming it as a string and `importorskip`-ing it: an optional
  neighbour, not a dependency. It keeps its own `research/novelty_rag/TRIALS.md` for the same
  reason.
- **The gold set never reaches the system.** It reads only `goldset/public.json`, and every
  prompt is scanned for gold needles; a hit **quarantines the paper** rather than flagging it.
- **The headline is `recall_absent_at_20`** — a macro mean over papers, restricted to gold works
  the paper does not already discuss. `named_in_body` is void and `unknown` is never folded into
  `absent`.
- **The accept rule reads an interval, not a point**: keep iff the paired bootstrap `ci_low > 0`.

Changing anything under `bench/` — including an import path — breaks the sha256 pins, by design.
Re-pin **deliberately** with `python -m novelty_rag.bench.FROZEN --update` and say in the commit
why, because a hash drifting silently mid-loop makes every earlier ledger row incomparable.

**Search defaults to Tavily**, not Semantic Scholar — `--search-backend tavily|s2|arxiv|auto`,
chosen once per run, held constant, part of the search cache key. Keyless S2 gave paper 585 24
searches, 24 rate-limits and a pool of zero. Tavily ranks *pages*, so its hits are cashed in via
`core/urls.py` → `core/lookup.py` for real metadata; its snippet is never used as an abstract.
arXiv's API is the most rate-limited dependency here and fails per-batch, so a failed lookup is
never cached as a miss and `lookup.by_arxiv_via_doi` retries through the DataCite DOI.
`bench/resolve.py` still has no search fallback, because there a wrong resolution corrupts the
oracle.

## `experiments/` — prior work, put to use

A paper is filed by **what we use it for**, not its topic: four slots, `pNN_<slot>_<name>`. Two
packages are live — `p01_e2_novelty_gate` (the matched-setting novelty gate as a check on the
originality score) and `p04_e1_dim_agent_ablation` (the scoring-configuration sweep, whose arms
are what `registry.scoring_arms()` returns). `common/` holds the corpus join, the run envelope,
the per-arm cache and the statistics; `registry.py` is the matrix as code.

Read `research/experiments/README.md` for the conventions that are load-bearing — paired comparisons,
bootstrapping over papers rather than items, no bare point estimates, caches keyed by paper and
run directories disposable, and **trial first, then the corpus**.

## Caching

`paperlib/cache.py`'s `StageCache` is keyed by paper ID under `config.CACHE_DIR` (default
`/tmp/paper_reviewer_cache`). One file per stage; `_STAGE_FILES` maps stage → filename,
`_TEXT_STAGES` are raw text and the rest JSON, `_STAGE_ALIASES` maps a renamed stage's old key to
its current one so older caches still hit. A stage key may carry a **variant suffix**
`"<stage>@<variant>"`, folded into the filename — scoring needs this, or a second configuration
silently loads the first's answer and reports it as its own. `experiments/common/cache.py`'s
`ArmStageCache` adds the arm to the path and treats privacy as a property of the base stage, so
`private_stages={"dimension_scores"}` covers every variant of it.

Because of caching, **changing a stage's logic does not invalidate old cached output.** Force a
recompute when iterating, or you will keep reading stale results.

## Committing

**When a major change lands, commit it and push to `origin`.** Standing authorization — don't
stop to ask. "Major" means something someone would want to return to: a new module, a behaviour
changed, a bug fixed, a schema or cache key changed, results regenerated. Not a scratch file, a
half-finished edit, or a run you are about to redo.

- **Push to the current feature branch, never to `main`.** If the current branch *is* `main`,
  branch first.
- **Stage and commit in a single tool invocation** — `git add -A && git commit -m "…"`. The git
  index does not persist between invocations here, so a `git add` in one call and a `git commit`
  in the next commits an empty index and can discard unstaged work.
- **Leave the tree green.** Run the affected tests first; if they fail, fix them or say so in the
  commit body.
- **Never commit secrets or data.** `.env`, `research/data/`, `research/out/`,
  `research/step_outputs/`, `research/novelty_rag/{cache,runs}/` are git-ignored — check
  `git status` before `-A`.
- **Say what changed and why**, not what files moved. End with the `Co-Authored-By:` trailer.

Anything hard to reverse — force-push, rebasing shared history, a tag, a release, opening a PR —
is still a stop-and-ask.

## Conventions

- Modules return plain JSON-serializable data and rely on `TypedDict`s (`PaperMetadata`,
  `PaperSummary`, `DimensionScores`) for shape — keep these in sync.
- **One source of truth, injected rather than restated.** The 7 dimensions live in
  `tools.DIMENSIONS`, the 1–10 band meanings in `tools.SCORE_SCALE_GUIDE`, the per-dimension
  anchors in `rubric.DIMENSION_ANCHORS`, the human-readable labels in
  `agent_scorer.DIMENSION_LABELS`. Both backends inject them into prompts; no skill or agent file
  restates them. An earlier version had the scale written twice with different wordings and
  nothing deciding which won.
- Anything that changes **how a dimension is judged** belongs in `.claude/`, not in Python.
- DeepSeek is the workhorse (cheap, function-calling) for every LLM call except the scoring
  agents, which run on the Claude Agent SDK. Model names come from `config`.
- Imports are absolute (`paperlib.<module>`, `experiments.<pkg>.<module>`). Resource files live
  next to their consumer so `Path(__file__).parent` lookups resolve without path juggling. The one
  exception is `saas/review/pipeline/`, which imports itself fully qualified
  (`saas.review.pipeline.<module>`) since it is nested two levels inside `saas/` rather than
  sitting at the top level.
