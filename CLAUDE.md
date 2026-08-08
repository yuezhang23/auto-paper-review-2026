# CLAUDE.md

Guidance for Claude Code working in this repository.

This file is the **map**, not the manual. Where a subsystem has its own doc, that doc is
authoritative and this file only says enough to route you there:

| subsystem | authoritative doc |
| --- | --- |
| Stage 9b `agents` control plane (schema, context recipes, tool policy, hooks) | `.claude/scoring-agents/README.md` |
| what a dimension's reviewer is told to look for | `.claude/skills/score-<dim>/SKILL.md` |
| shared scoring conduct + evidence rules | `.claude/skills/paper-quality-rubric/SKILL.md` |
| the novelty benchmark | `novelty_rag/README.md` |
| experiment packages and arms | `experiments/README.md`, `experiments/TRIALS.md` |
| the browser view | `dashboard/README.md` |
| why `grounded` is the default backend | `review_pipeline/docs/scoring-redesign.md` |

## What this repo is

A **`review_pipeline`** that turns machine-learning papers — markdown, or a PDF it converts
first — into ICLR-style peer reviews and 7-dimension quality scores.

**Markdown is the real input.** Everything downstream of Module 1 reads markdown, and feeding
the pipeline a `.md` file is both the normal path and the free one. PDF and arXiv-ID inputs are
converted by `modules/shared/pdf2md.py`. The repo began as a fork of DeepSeek-OCR; the vendored
model code is gone, conversion is now an HTTP call, so nothing here needs a GPU or model weights.

### Package layout (`review_pipeline/`)

- **`modules/`** — the pipeline layer. Each flowchart box is its **own sub-package** holding its
  `PipelineModule` plus the stage code only that module uses: `markdown/`, `sections/` (Module 2 +
  its splitter `paper_prep.py`), `literature/` (query generation + Tavily search), `understanding/`
  (related-work summarization + ICLR review in `summarize_and_review.py`, plus the Stage 9b scoring
  pipeline: `rubric.py` → `context.py` → `ledger.py` → `scorer.py` → `agent_scorer.py`, and the
  standalone CLI `score_one.py`). Each `__init__.py` re-exports its `PipelineModule`.
  `base.py` (`PipelineContext`, `PipelineModule.stage()`), `orchestrator.py` (`ReviewPipeline`)
  and `shared/` sit at the `modules/` root.
- **`modules/shared/`** — stages used by **2+ modules** (or by `eval`), kept decoupled rather than
  folded into one box: `pdf2md`, `arxiv_client`, `relevance`, `utils.py` (`call_tool_json`,
  `build_related_work_context`, `load_cached_summaries`). Plus three deterministic **retrieval-gating**
  primitives, shared because a second implementation would silently disagree with the first:
  `cutoff.py` (when was the target written), `titlematch.py` (are these two titles the same work —
  **not** `textmatch.py`, which locates a span and carries an offset map), and `baselines.py` (does
  this name refer to that paper; recognizes `LoZO` as *Low-rank Zeroth-Order*).
- **`infra/`** — cross-cutting infrastructure. `clients.py` is the **only** place an API client is
  constructed: `PipelineClients.build()` runs once in `main.py` and is threaded through every
  stage, so no other module instantiates an Anthropic/OpenAI/Tavily client. It also owns
  `deepseek_chat()` (the OpenAI-compatible SDK with `thinking` mode + retry) and `get_tool_call()`.
  `tools.py` holds every stage's function-calling schema plus the canonical `DIMENSIONS`;
  `config.py` all tunables and keys; `cache.py` the stage cache.
- **`eval/`** — standalone analysis scripts; results land in `eval/out/`. Ground truth
  `metadata_300.json` lives in `data/`, not `eval/`.
- **`docs/`** — `reviewer_flowchart.drawio`, `scoring-redesign.md`, `llm-routing.md`.
- **`main.py`** — CLI entry point, stays at the package root.

Imports are absolute (`review_pipeline.<subpkg>.<module>`). Resource files live next to their
consumer so `Path(__file__).parent` lookups resolve without path juggling.

## Setup

Python 3.12. Secrets live in `.env` at repo root (git-ignored), loaded by `infra/config.py`.
Required: `ANTHROPIC_API_KEY`, `TAVILY_API_KEY`, `DEEPSEEK_API_KEY`. Optional overrides (models,
cache dir, worker counts, `TOP_K_PAPERS`, …) are read from the same file — see `config.py` for
the full list. Worker knobs are tuned to API rate limits; `PIPELINE_WORKERS` especially, since
each paper is ≈17 DeepSeek calls.

### Markdown input format (images)

Paper markdown has the **images stripped but their positions preserved** as `![](images/2_0.jpg)`
placeholders, and the figure's in-text citation and caption are kept. So a stage reasoning over a
paper sees where a figure sits and what it is said to show — never the image bytes.

### PDF → markdown (`modules/shared/pdf2md.py`)

Only reached for a PDF or arXiv ID. Two backends behind one `convert_pdf_to_markdown()`:

- **MinerU** (`MINERU_API_TOKEN`) — hosted API: request a pre-signed upload URL → PUT → poll →
  collect. Handled defensively because markdown arrives inline, behind a URL, or only inside a
  result zip, and the status payload nests differently per endpoint — hence `MINERU_POLL_ENDPOINTS`
  is a *list* tried in order, and a 404 means "wrong endpoint", not "batch gone".
- **Local `pypdf`** — the PDF's own text layer.

The local backend is a **fallback, not an equal**: it takes over when no token is set and when a
MinerU call fails, so a missing key degrades a run instead of ending it. Every fallback lands in
`PdfParseResult.warning` and is printed by Module 1. Set `MINERU_ALLOW_LOCAL_FALLBACK=0` for an
experiment sweep, where a silently degraded paper would enter the results as if comparable.

`promote_headings()` is why the local path is usable: Module 2's splitter keys on `##`, so a raw
text layer would parse as one giant section. The dashboard's parse window imports the same
function rather than keeping a copy.

## Running the pipeline

All commands run from the **repo root**.

```bash
# one markdown file → one review
python -m review_pipeline.main --markdown review_pipeline/test_files/505.md --output out/505.md

# batch: every .md under a dir, parallelized
python -m review_pipeline.main --markdown-dir review_pipeline/data/mds_a --output-dir out/

# 7 quality dimensions instead of a prose review
python -m review_pipeline.main --markdown-dir review_pipeline/data/mds_a --output-dir out/ --score-dimensions

# one dimension, one agent — the cheap loop for iterating on a rubric
python -m review_pipeline.main --markdown paper.md --score-dimensions \
    --score-backend agents --dimensions originality --output out/x.json

# score one paper standalone, either backend, with a --dry-run that costs nothing
python -m review_pipeline.modules.understanding.score_one paper.md \
    --backend agents --dimensions originality --dry-run
```

Key flags: `--force-rerun`, `--skip-fulltext-related` (abstracts only for related papers),
`--skip-related-work` (skip Modules 3+4 entirely), `--workers N`, `--venue`,
`--cutoff-date YYYY-MM-DD`, `--migrate-cache`. Keys can be overridden with
`--anthropic-api-key` / `--deepseek-api-key` / `--tavily-api-key`.

Stage 9b: `--score-backend grounded|agents`, `--dimensions a,b`, `--agent-variant NAME`, plus two
free introspection flags, `--list-dimensions` and `--validate-agents`.

Batch mode skips papers whose output exists, so reruns are resumable. In `--score-dimensions`
batch mode every paper appends to one shared scores JSON whose **filename encodes the scoring
configuration** (`out/ai_results.json`, else `out/ai_results.<backend>.<dims>.<variant>.json`) —
so two configurations neither mix results nor trigger each other's already-scored skip.

## Pipeline architecture

Each flowchart box is a `PipelineModule` running cached steps via
`self.stage(ctx, stage_key, compute, label=…)`, threading state through a shared
`PipelineContext.data` blackboard. The flow is linear: **`1 → 2 → [3 → 4]?optional → 5 → output`**.

1. **`MarkdownModule`** — PDF/markdown → `paper_md`.
2. **`SectionParseModule`** — deterministic split into `paper_structure`
   (`{"sections": [{"title", "raw"}, …]}`). Always runs, no LLM.
3. **`LiteratureSearchModule`** — `queries → search_results → arxiv_metadata → ranked_papers`.
   Queries are grounded on Module 2's structure via `sections.build_query_context` (references +
   appendices dropped), so Module 3 depends on Module 2; relevance ranking still uses full
   `paper_md`. Candidates come from **two sources** merged and deduped by arXiv id: the Tavily
   search (Stage 4a) and the paper's **own cited references** (Stage 4b,
   `references.fetch_reference_metadata`, arXiv-id entries only). They have no data dependency, so
   they **run in parallel**. Cited references are the paper's baselines — the strongest novelty
   signal — so they fill the pool first up to `MAX_CITED_REFERENCES`, Tavily fills the rest up to
   `MAX_RELATED_CANDIDATES`, and after ranking `_select_with_cited_cap` caps cited references at
   `MAX_CITED_RATIO` (0.6) of the final set so Tavily-found work always keeps a share.
4. **`RelatedUnderstandingModule`** — *optional* — one learning note per related paper
   (`summarization_plan` + `summaries`). Runs **before** Module 5.
5. **`TargetUnderstandingModule`** — the **terminal** module, in one of two modes: review
   (`review`, Stage 9a) or score (`dimension_scores`, Stage 9b). Consumes Module 4's `summaries`
   (empty when related work is skipped).

`ReviewPipeline` (`orchestrator.py`) sequences the modules; `main.run_pipeline` is a thin adapter
that builds the context, runs it, and persists the output (the batch-safe `_append_scores_json`
lock stays in `main`).

The stages are deliberately thin:

- **3 — Query generation** (`literature.py`): DeepSeek → arXiv search queries.
- **4a — Search** (`literature.py`) ∥ **4b — Cited references** (`references.py`).
- **5 — Metadata** (`shared/arxiv_client.py`): the `arxiv` library, falling back to the Semantic
  Scholar batch API on rate limits.
- **6 — Relevance ranking** (`shared/relevance.py`): DeepSeek scores all candidates in one call.
  `RelevanceScore` carries `published` / `abstract` / `source` forward — dropping them once made
  the novelty gate's date filter a no-op on every retrieved candidate.
- **7 — Summarization plan**: which related papers get full text vs. abstract only, capped by
  `MAX_FULL_TEXT_PAPERS`. Fetches no PDF; there is deliberately **no pre-download step**.
- **8 — Summaries**: the **only** place a related PDF is downloaded, and only for papers Stage 7
  marked `full_text`, via `arxiv_client.download` into the `<cache>/related/` dir it converts from
  and reuses across targets.
- **9a — Review** (`summarize_and_review.py`): ICLR-style review with rating + confidence
  (`RATING_LABELS` / `CONFIDENCE_LABELS`).
- **9b — Scoring** (`scorer.py`): integer 1–10 on each of the 7 `DIMENSIONS`, or any subset.

### Temporal gating (Module 3)

Retrieval used to return work from the future: **15 of 120 retrieved papers (12%) postdated
submission**, on 9 of 12 papers.

`shared/cutoff.py` resolves one date per paper: `recorded` → `--cutoff-date` → the target's own
arXiv `published` → `max(venue_floor, bibliography_floor + 3mo)` → venue → **no filtering**. The
bibliography is a *lower* bound and biased low, so it may only ever **loosen** the venue floor,
never tighten it — tightening would move a year of real prior work out of view, silently, in the
direction that flatters novelty. Everything **fails open**: an unresolvable date means no filter,
never a guess.

Enforced twice — first on the **arXiv id alone** (`YYMM` is fixed at v1, so this is exact) before
Stage 5 spends a metadata call, then on the authoritative `published` field. **Tavily's
`end_date` is deliberately unused**: it filters on a page crawl date that for an arXiv abs page
reflects the *latest* version, so a 2019 paper with a 2026 v4 would vanish. Excluded work is
reported in `retrieval_excluded`, never silently dropped; the cutoff is cached as
`retrieval_cutoff` so `p01_e2_novelty_gate` replays the pipeline's answer instead of deriving its
own. Self-retrievals are dropped using the same `titlematch.same_title` predicate `eval/` uses.

### Stage 9b — dimension scoring

`scorer.py` is a **backend router**. Both backends score from the same verified evidence ledger,
so their outputs are comparable. Select with `--score-backend` / `SCORE_BACKEND`.

**Pass A — the evidence ledger** (`ledger.py`), used by both. One sharded read of the paper
(shards role-partitioned by `rubric.SHARDS`, run in parallel) produces `records`, each pinning a
reviewable fact to a **verbatim quote** located character-for-character by `shared/textmatch.py`,
so a hallucinated quote is caught before any judgment reads it. Ids (`E001…`) are assigned by our
code, never by the model. `kind: "absence"` records state what the paper does *not* contain, each
corroborated by a deterministic regex probe; a record the probe contradicts is dropped. The ledger
is **paper-level, not dimension-level** — built once and shared, its `dimensions` field pointing
attention rather than partitioning.

**`grounded` (default)** — inline in `scorer.py`. One context, one structured call, every requested
dimension answered together, each citing ledger ids. `tools.grounded_score_tool(dims)` builds the
schema per call — listing all 7 as required when one was asked for makes the model invent the other
six — and enforces the ordering **ids → rationale → score**. Context order is
`paper card → body → related work → ledger → anchors`: long stable material first, short varying
instruction last.

**`agents`** — `agent_scorer.py`. One autonomous Claude Agent SDK agent per dimension, run
concurrently, **configured entirely from `.claude/scoring-agents/score-<dimension>.md`**; Python
contributes no judgment of its own. Not the default — the split renders ~4–6× the input of one
shared context — but it does two things the single-context backend structurally cannot: it makes
**per-dimension context an experimental variable**, and it lets only the two prior-art dimensions
hold web tools. It is also cheaper for a **single dimension**, so it is the right one for iterating
on a rubric. Everything about how it is configured lives in `.claude/scoring-agents/README.md`.

**Both backends audit through one function**, `ledger.audit_citations`, so `grounded` and
`defaulted` mean the same thing in both artifacts and `run_info` carries `n_defaulted` on each. An
ungrounded score is reported as `grounded: false`, never silently rewritten.

**Dimension subsetting.** Both backends return **only** the requested keys — nothing pads a missing
dimension with a neutral 5. The subset, backend and variant all enter the cache key
(`dimension_scores@<tag>`) and the batch filename, so two configurations can never read each
other's answers.

**Vendor.** The orchestration always runs on the Agent SDK, but the model behind the agents is
vendor-routed and defaults to **DeepSeek**. `SCORE_AGENT_VENDOR` selects it;
`clients.agent_sdk_target()` maps a vendor to its model plus an env dict merged into
`ClaudeAgentOptions.env`, pointing the SDK's CLI at that vendor's Anthropic-compatible endpoint.
`SCORE_AGENT_BASE_URL` / `SCORE_AGENT_API_KEY` drive any custom gateway;
`SCORE_DIMENSION_MODEL` overrides the model name; `SCORE_AGENT_CONCURRENCY` (default 4) bounds
agents in flight; `max_turns` and `effort` come from each agent's frontmatter.
`SCORE_MAX_BUDGET_USD` is **off by default on non-Anthropic vendors** — the CLI prices any endpoint
at Anthropic rates, so a small cap trips immediately and kills agents before they submit.

**Cost is reported in tokens, not dollars,** for the same reason: a `total_cost_usd` on DeepSeek is
Anthropic pricing applied to another vendor's tokens, and is labelled
`cost_basis: "anthropic-cli-estimate"`. The vendor-invariant metric is `context_duplication_ratio`
(context chars ÷ paper chars): on sample 585, **1.12× grounded, 3.8× tailored agents, 5.5–5.6×
untailored**.

**Section disposition is decided without an LLM** — `rubric.section_role(title)` derives a role
from the heading by rule, and withheld sections are rendered as **visible stubs**, never dropped.
Rendering primitives are shared by both backends in `context.py` (`paper_card`, `render_body`,
`reference_facts`, `describe_disposition`), so the two contexts differ only where a recipe says
they should.

**Ablation variants** are declared in `.claude/scoring-agents/variants.yaml` and swept by
`experiments/p04_e1_dim_agent_ablation/`.

### Adding or changing a stage

Add the tool schema to `infra/tools.py`, write a thin stage function taking a vendor/client and
returning plain JSON-serializable data, and register a cache filename in `infra/cache.py`'s
`_STAGE_FILES`. Put that function **inside the owning module's sub-package** when one module
consumes it, in `modules/shared/` only when 2+ do. Then call it through the cache envelope —
`self.stage(ctx, "<stage_key>", lambda: compute(...), label="…")` — reading from and writing to
`ctx.data`; wire a new box into `ReviewPipeline.run()`.

## Caching — important

Two layers, both keyed by paper ID:

- **`StageCache`** (`infra/cache.py`) — primary, under `config.CACHE_DIR`
  (default `/tmp/paper_reviewer_cache`). One file per stage; `_STAGE_FILES` maps stage → filename,
  `_TEXT_STAGES` (`paper_md`, `review`) are raw text and the rest JSON. `_STAGE_ALIASES` maps a
  renamed stage's old key to its current one (`ocr` → `paper_md`) so caches written before a rename
  still hit. A stage key may carry a **variant suffix** `"<stage>@<variant>"`, folded into the
  filename — Stage 9b needs this, or a second configuration silently loads the first's answer and
  reports it as its own. `ArmStageCache` treats privacy as a property of the base stage, so
  `private_stages={"dimension_scores"}` covers every variant of it.
- **`_PersistentStageCache`** (`main.py`) — mirrors every stage to
  `step_outputs/<paper_id>/<stage>.json`, surviving a `/tmp` wipe and re-hydrating the primary cache
  on load. `--migrate-cache` backfills it from an existing primary cache.

Because of caching, **changing a stage's logic does not invalidate old cached output** — use
`--force-rerun` when iterating, or you will keep reading stale results.

## Evaluation / analysis

Run standalone as `python -m review_pipeline.eval.<script>`, not via `main.py`. Ground truth is
`review_pipeline/data/metadata_300.json`; results land in `eval/out/`.

- **`review_scoring`** — maps real ICLR reviewer comments (`official_values`) onto the 7 dimensions
  via DeepSeek, producing the same `DimensionScores` shape as `scorer.py`. This is how human reviews
  become comparable to AI scores.
- **`align_review_4_standard`** — the simulated 4-reviewer files in `out/review_4_standard/`,
  through the same alignment.
- **`compare_distributions`** — score distributions across deepReview / deepseek / human.
- **`train_classifier`** — sklearn classifiers mapping the 7 scores to accept/reject.
- **`find_novelty_rejections`** — flags `Reject` papers rejected primarily on novelty grounds.
- **`compare_scores`** — one paper's scores across vendors vs. the human committee. Lives here, not
  beside the scorer: it is analysis over finished artifacts, spends no API call, and reads
  `experiments.common.corpus` — a direction the pipeline packages deliberately do not import in.
- **`retrieval_overlap`** — evaluates Modules 1–3 off cached `ranked_papers`: is each retrieved
  paper already cited in the target's References, and does it trace into the body? No API calls.

Data dirs under `review_pipeline/`: `data/mds_a/` + `data/mds_r/` (accepted/rejected inputs),
`test_files/`, `step_outputs/`, `out/` — all git-ignored.

## The `.claude/` control plane

For the Stage 9b `agents` backend this directory **is the implementation**; `agent_scorer.py` reads
it and dispatches.

```
.claude/
  scoring-agents/     README.md (the schema — read it first), score-<dim>.md,
                      score-<dim>.<variant>.md, variants.yaml
  skills/             paper-quality-rubric/ (shared conduct + evidence rules),
                      score-<dim>/ (that dimension's criteria and calibration traps)
  hooks/              block_openreview.py, block_fs.py, block_web.py, block_frozen.py
  settings.json       project hooks for interactive sessions
```

**Why `scoring-agents/` and not `agents/`.** Claude Code globs `.claude/agents/*.md` and loads each
as one of *its* subagents under a different frontmatter schema — it reads `name`/`description`/
`tools`/`model` and ignores `dimension`, `skills`, `context` and `hooks`. Living there, these files
said one thing to `agent_scorer.py` and another to Claude Code, which read `tools: []` as
*unrestricted* and attached no hooks, making the five no-web dimensions interactively invocable
agents holding filesystem tools one directory from the answer key. One directory name retires the
whole class: one file, one schema, one reader. `skills/` and `hooks/` stay put — the SDK needs to
find those.

Which file to edit for which change:

| you want to change | edit |
| --- | --- |
| what a dimension's reviewer looks for | `.claude/skills/score-<dim>/SKILL.md` |
| which sections a dimension sees, its tools, model, turns | `.claude/scoring-agents/score-<dim>.md` |
| a tool-policy rule | a script in `.claude/hooks/` |
| a whole-grid ablation arm | `.claude/scoring-agents/variants.yaml` |
| the 1–10 scale or a dimension's band anchors | `infra/tools.py` / `rubric.py` — **not** here |

Run `python -m review_pipeline.main --validate-agents` after any edit — it costs nothing and
catches schema errors, missing skills, missing hooks, and any grant/guard mismatch.

## Dashboard (`dashboard/`)

`python -m dashboard` (http://127.0.0.1:8000). FastAPI serving one static HTML/CSS/JS trio, no
build step. Three windows: a paper's Module 2 section split, the PDFs in `prior_work/` against the
registry's slots, and `experiments/results/` in tabs. **Read-mostly** — it never runs the pipeline
and never spends an API call; its only writes are prior-work PDFs, never overwriting. Tabs, arms
and slots derive from `experiments/registry.py`.

## `novelty_rag/` — the reviewer-grounded novelty tester

A separate top-level package. When a real ICLR reviewer argued a paper was not novel *and named the
work that anticipated it*, does a retrieval system independently surface that work? That turns the
human reviews into a **held-out retrieval oracle** — the thing `experiments/p01_e2_novelty_gate`
lacks, since its pool is the target's own bibliography and *a paper does not cite the work that
scoops it* (measured: 1 of 13, so that pool caps near **8% recall**).

Three halves — `bench/` the frozen oracle, `system/` the thing under test (tunable surface is
`policy.yaml` alone), `loop/` the propose → measure → keep-or-revert driver — which is
`karpathy/autoresearch` restated. **Freezing the evaluator is what makes the loop mean anything**,
enforced three ways: sha256 pins in `bench/FROZEN.py`, the `block_frozen` hook, and an AST scan
proving `bench/` never imports `system`.

Four invariants worth knowing before editing:

- **Standalone except for `review_pipeline`.** No `experiments.*` import anywhere, **tests
  included** — AST-enforced in both directions, so the two trees can move apart. The vendored
  p01_e2 contract is still diffed against its source, but by naming it as a string and
  `importorskip`-ing it: an optional neighbour, not a dependency. It keeps its own
  `novelty_rag/TRIALS.md` for the same reason.
- **The gold set never reaches the system.** It reads only `goldset/public.json`, and every prompt
  is scanned for gold needles; a hit **quarantines the paper** rather than flagging it.
- **The headline is `recall_absent_at_20`** — a macro mean over papers, restricted to gold works the
  paper does not already discuss. `named_in_body` is void and `unknown` is never folded into
  `absent`.
- **The accept rule reads an interval, not a point**: keep iff the paired bootstrap `ci_low > 0`.

**Search defaults to Tavily**, not Semantic Scholar — `--search-backend tavily|s2|arxiv|auto`,
chosen once per run, held constant, and part of the search cache key. Keyless S2 gave paper 585 24
searches, 24 rate-limits and a pool of zero, so the default is the backend this repo can actually
reach. Tavily ranks *pages*, so its hits are cashed in via `core/urls.py` → `core/lookup.py` for
real metadata; its snippet is never used as an abstract. arXiv's API is the most rate-limited
dependency here and fails per-batch, so a failed lookup is never cached as a miss and
`lookup.by_arxiv_via_doi` retries through the DataCite DOI. `bench/resolve.py` still has no search
fallback, because there a wrong resolution corrupts the oracle.

Details, including how reviewer-written links are mined by regex rather than by the model, are in
`novelty_rag/README.md`; its paid runs are logged in `novelty_rag/TRIALS.md`.

## Committing

**When a major change lands, commit it and push to `origin`.** Standing authorization — don't stop
to ask. "Major" means something someone would want to return to: a new module, a stage's behaviour
changed, a bug fixed, a schema or cache key changed, results regenerated. Not a scratch file, a
half-finished edit, or a run you are about to redo.

- **Push to the current feature branch, never to `main`.** If the current branch *is* `main`,
  branch first.
- **Stage and commit in a single tool invocation** — `git add -A && git commit -m "…"`. The git
  index does not persist between invocations here, so a `git add` in one call and a `git commit` in
  the next commits an empty index and can discard unstaged work.
- **Leave the tree green.** Run the affected tests first; if they fail, fix them or say so in the
  commit body.
- **Never commit secrets or data.** `.env`, `review_pipeline/data/`, `out/`, `step_outputs/`,
  `novelty_rag/{cache,runs}/` are git-ignored — check `git status` before `-A`.
- **Say what changed and why**, not what files moved. End with the `Co-Authored-By:` trailer.

Anything hard to reverse — force-push, rebasing shared history, a tag, a release, opening a PR — is
still a stop-and-ask.

## Conventions

- Stage modules return plain JSON-serializable data and rely on `TypedDict`s (`PaperMetadata`,
  `RelevanceScore`, `PaperSummary`, `DimensionScores`) for shape — keep these in sync.
- **One source of truth, injected rather than restated.** The 7 dimensions live in
  `tools.DIMENSIONS`, the 1–10 band meanings in `tools.SCORE_SCALE_GUIDE`, the per-dimension anchors
  in `rubric.DIMENSION_ANCHORS`, the human-readable labels in `agent_scorer.DIMENSION_LABELS`. Both
  backends inject them into prompts; no skill or agent file restates them. An earlier version had
  the scale written twice with different wordings and nothing deciding which won.
- Anything that changes **how a dimension is judged** belongs in `.claude/`, not in Python.
- DeepSeek is the workhorse (cheap, function-calling) for every stage **except 9b**, which runs on
  the Claude Agent SDK. Model names come from `config`.
</content>
</invoke>
