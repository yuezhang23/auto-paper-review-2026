# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A **`review_pipeline`** that turns machine-learning papers — markdown, or a PDF it
converts first — into ICLR-style peer reviews and 7-dimension quality scores.

**Markdown is the real input.** Everything downstream of Module 1 reads markdown, and
feeding the pipeline a `.md` file is both the normal path and the free one. PDF and arXiv-ID
inputs exist, and are converted by `modules/shared/pdf2md.py` (MinerU's API, falling back to
the PDF's own text layer) — see "PDF → markdown" below.

This repo began as a fork of DeepSeek-OCR, which supplied that conversion stage. The
vendored model code is gone: conversion is now an HTTP call, so the pipeline needs no GPU,
no vLLM and no model weights, and runs anywhere.

### Package layout (`review_pipeline/`)
The package is organized into subpackages by role:
- **`modules/`** — the object-oriented pipeline layer. Each flowchart box is its **own
  sub-package** holding its `PipelineModule` and the stage code only that module uses:
  `markdown/` (`markdown.py`), `sections/` (`sections.py` — Module 2, splits `paper_md` into
  the major-section JSON `paper_structure`; owns the section splitter `paper_prep.py`),
  `literature/`
  (`literature.py` — query generation + Tavily search inline), and `understanding/`
  (`summarize_and_review.py` — related-work summarization + ICLR review inline; plus the
  single-owner **Stage 9b scoring pipeline**, four modules in dependency order: `rubric.py`
  the LLM-free section-role classifier + Pass A shards + band anchors, `context.py` the shared
  renderer, `ledger.py` Pass A + the shared citation audit, `scorer.py` the router *and* the
  default `grounded` backend, dispatching to `agent_scorer.py` — the `.claude/scoring-agents/`
  control plane and its Agent SDK dispatcher. Plus `score_one.py`, the standalone CLI). Each
  package's `__init__.py` re-exports its
  `PipelineModule`, so `from review_pipeline.modules.<box> import <Module>` still resolves.
  `base.py` (`PipelineContext`, `PipelineModule` + its `stage()` cache envelope),
  `orchestrator.py` (`ReviewPipeline`), and `shared/` sit at the `modules/` root. See "Pipeline
  architecture" below.
- **`modules/shared/`** — stage implementations **shared across 2+ modules** (or with `eval`),
  kept decoupled here rather than folded into one box: `pdf2md` (Modules 1 + 4, and the
  dashboard's parse window),
  `arxiv_client` / `relevance` (Modules 3 + 4), and `utils.py` — the small
  helpers used across nearly every module (`call_tool_json`, the
  `vendor.chat → get_tool_call → json.loads` boilerplate, `build_related_work_context`, and
  `load_cached_summaries`). Plus the three **retrieval-gating** primitives, all deterministic
  and free, all shared because a second implementation would silently disagree with the first:
  `cutoff.py` (when was the target written — see "Temporal gating" below), `titlematch.py`
  (are these two titles the same work; **not** `textmatch.py`, which locates a span and carries
  an offset map), and `baselines.py` (does this name refer to that paper — the acronym and
  prefix-blend matcher that recognizes `LoZO` as *Low-rank Zeroth-Order*).
- **`infra/`** — cross-cutting infrastructure: `clients.py`, `config.py`, `tools.py`,
  `cache.py`.
- **`eval/`** — standalone analysis scripts (`review_scoring`, `align_review_4_standard`,
  `compare_scores`,
  `compare_distributions`, `train_classifier`, `find_novelty_rejections`, `retrieval_overlap`);
  their results land in `eval/out/`. The ground-truth `metadata_300.json` lives in `data/` (not `eval/`).
- **`docs/`** — `reviewer_flowchart.drawio`.
- **`main.py`** — CLI entry point (`python -m review_pipeline.main`), stays at the package root.

Imports are absolute (`review_pipeline.<subpkg>.<module>`). Resource files live next to their
consumer so `Path(__file__).parent` lookups resolve without path juggling.

## Setup

- Python 3.12. Secrets live in `.env` at repo root (git-ignored), loaded by
  `review_pipeline/config.py` via `python-dotenv`. Required keys: `ANTHROPIC_API_KEY`,
  `TAVILY_API_KEY`, `DEEPSEEK_API_KEY`. Optional overrides (models, cache dir, worker
  counts, `TOP_K_PAPERS`, etc.) are also read from `.env` — see `config.py` for the full list.
- PDF→markdown conversion is optional and needs no GPU. `MINERU_API_TOKEN` enables the
  MinerU API; without it the pipeline reads the PDF's own text layer via `pypdf`. Feeding
  pre-converted `.md`/`.mmd` files skips the stage entirely, which is the common path.

### Markdown input format (images)
The paper markdown files have the **inserted images stripped out**, but each image's
**original position is preserved as a placeholder** of the form `![](images/2_0.jpg)`. The
number in the image filename matches the figure indexing in the text, and both the figure's
in-text **citation and its explanatory caption/discussion are preserved** in the markdown.
So a placeholder marks where a figure sits, but the actual image bytes are absent — any
stage reasoning over a paper sees the surrounding text and caption, not the image itself.

### PDF → markdown (`modules/shared/pdf2md.py`)

Only reached when the input is a PDF or an arXiv ID. Two backends behind one
`convert_pdf_to_markdown()`:

- **MinerU** (`MINERU_API_TOKEN`) — the hosted parsing API: apply for a pre-signed upload
  URL → PUT the bytes → poll the batch → collect markdown. The response is handled
  defensively because markdown can arrive inline, behind a URL, or only inside a result zip,
  and the status payload nests differently depending on which polling endpoint answers — so
  `MINERU_POLL_ENDPOINTS` is a *list* tried in order, and a 404 from one spelling is treated
  as "wrong endpoint", not "batch gone".
- **Local `pypdf`** — the PDF's own text layer, with headings recognized by shape.

The local backend is a **fallback, not an equal**. It takes over when no token is set and
when a MinerU call fails, so a missing key degrades a run instead of ending it; every
fallback is recorded in `PdfParseResult.warning`, logged, and printed by Module 1.
`MINERU_ALLOW_LOCAL_FALLBACK=0` makes those cases raise instead — the right setting for an
experiment sweep, where a silently degraded paper would enter the results as if comparable.

`promote_headings()` is why the local path is usable at all: Module 2's splitter keys on
`##`, so a text layer dumped verbatim would parse as one giant section and every downstream
stage would see a structureless paper. The dashboard's parse window imports the same
function rather than keeping its own copy — two implementations would drift and then
disagree about what counts as a section.

## Running the pipeline

All commands run from the **repo root** (the package is imported as `review_pipeline`):

```bash
# Single markdown file → one review
python -m review_pipeline.main --markdown review_pipeline/test_files/505.md --output out/505.md

# Batch: every .md found recursively under a dir, parallelized
python -m review_pipeline.main --markdown-dir review_pipeline/data/mds_a --output-dir out/

# Score on 7 quality dimensions instead of writing a prose review
python -m review_pipeline.main --markdown-dir review_pipeline/data/mds_a --output-dir out/ --score-dimensions

# Single PDF (converted via MinerU, or the local text layer)
python -m review_pipeline.main --pdf paper.pdf --output out/paper.md
```

Key flags: `--force-rerun` (ignore all caches), `--skip-fulltext-related` (abstracts-only
for related papers, so their PDFs are never downloaded or converted),
`--skip-related-work` (skip the whole optional
related-work path — Literature Search + Related Understanding — and review/score the target
paper alone), `--workers N` (batch parallelism), `--venue`, `--cutoff-date YYYY-MM-DD` (the
target's submission date; related work published after it is excluded from retrieval and
reported — default is inferred, see "Temporal gating" below),
and `--migrate-cache` (one-shot backfill, see Caching below). API keys can be passed as
`--anthropic-api-key` / `--deepseek-api-key` / `--tavily-api-key` to override `.env`.

Stage 9b flags (see Stage 9b below): `--score-backend grounded|agents`, `--dimensions a,b`
(score a subset), `--agent-variant NAME` (an ablation arm, `agents` backend only), plus two
zero-cost introspection flags — `--list-dimensions` and `--validate-agents`.

```bash
# score every dimension with the default single-context backend
python -m review_pipeline.main --markdown paper.md --score-dimensions --output out/x.json

# one dimension, one agent — the cheap loop for iterating on a rubric
python -m review_pipeline.main --markdown paper.md --score-dimensions \
    --score-backend agents --dimensions originality --output out/x.json

# score one paper standalone, on either backend, with a --dry-run that costs nothing
python -m review_pipeline.modules.understanding.score_one paper.md \
    --backend agents --dimensions originality --dry-run
```

Batch mode auto-skips papers whose output already exists, so reruns are resumable. In
`--score-dimensions` batch mode every paper appends to one shared scores JSON whose filename
encodes the scoring configuration (`out/ai_results.json` for the default, otherwise
`out/ai_results.<backend>.<dims>.<variant>.json`) — so two configurations neither mix their
results nor trigger each other's already-scored skip.

## Pipeline architecture (the big picture)

**Object-oriented layer (`review_pipeline/modules/`).** The pipeline is organized as the
flowchart modules (`reviewer_flowchart.drawio`), each a `PipelineModule` subclass that
runs one or more cached steps via `self.stage(ctx, stage_key, compute, label=…)` and threads
state through a shared `PipelineContext` (`.data` blackboard). (The former Module 2, Paper
Classification, was removed; the slot is now reused by Section Parsing below.)

1. `MarkdownModule` (`markdown.py`) — Module 1: PDF/markdown → `paper_md` (`paper_md` stage,
   named `ocr` before the MinerU switch; reads still accept the old key, see Caching).
2. `SectionParseModule` (`sections.py`) — Module 2: deterministic split of `paper_md` into the
   major-section JSON `paper_structure` (`{"sections": [{"title", "raw"}, ...]}`, `paper_structure`
   stage). Always runs; no LLM. Reuses the paper-tuned splitter in `sections/paper_prep.py`.
3. `LiteratureSearchModule` (`literature.py`) — Module 3: `queries → search_results →
   arxiv_metadata → ranked_papers`. Query generation is grounded on the query-relevant sections
   of Module 2's `paper_structure` (via `sections.build_query_context` — references + appendices
   dropped), so Module 3 depends on Module 2. Relevance ranking still uses the full `paper_md`.
   Related work is drawn from **two sources**, merged (deduped by arXiv id) into one candidate
   pool before ranking: the **Tavily arXiv search** (Stage 4a) and the **cited references** in
   the paper's own References section (Stage 4b, `references.fetch_reference_metadata` —
   arXiv-id entries only). 4a and 4b have no data dependency (Tavily can't exclude arXiv ids at
   query time; cited-ref exclusion is a post-filter), so they **run in parallel**. Cited
   references are the paper's baselines (the strongest novelty signal), so they
   fill the pool first up to `config.MAX_CITED_REFERENCES`; Tavily fills the rest up to
   `config.MAX_RELATED_CANDIDATES`. After Stage 6 ranks the whole pool, the final
   `ranked_papers` caps cited references at `config.MAX_CITED_RATIO` (default 0.6) of the set
   (via `_select_with_cited_cap`) so Tavily-found work always keeps a share of the slots
   (relaxed only when Tavily under-delivers).
4. `RelatedUnderstandingModule` (`summarize_and_review.py`) — *optional* — build a learning note
   (summary) per related paper: `summarization_plan`+`summaries` (+ related-PDF pre-download).
   Runs **before** Module 5.
5. `TargetUnderstandingModule` (`summarize_and_review.py`) — the **terminal** module: understand +
   evaluate the target paper and emit the final artifact in one of **two modes** —
   review (`review` stage, 9a) or score (in score mode it reuses Module 2's `paper_structure`
   as the target-paper note and computes the `section_selections` plan, then the
   `dimension_scores` stage, 9b — summarizing `1`-marked sections on demand). Consumes Module 4's
   `summaries` (empty when related work is skipped).

The flow is linear: `1 → 2 → [3 → 4]?optional → 5 → output`. Modules 3 + 4 are the
optional related-work path, skipped together by `--skip-related-work` (default off); Module 5 then
reviews/scores the target paper with no related-work context.

`ReviewPipeline` (`orchestrator.py`) sequences the modules; `PipelineModule.stage()` owns the
`force_rerun`/`exists`/`load`/`save` caching envelope (a cached value is reused only when it
exists *and* is truthy). `main.run_pipeline` is now a thin adapter: it builds a
`PipelineContext` + `ReviewPipeline`, runs it, and persists the output file (the batch-safe
`_append_scores_json` lock stays in `main`). The thin stage functions below are unchanged —
each module delegates to them.

The stages themselves are deliberately thin and single-purpose:

1. **Stage 2 — PDF → markdown** (`modules/shared/pdf2md.py`): skipped entirely when a
   `--markdown` file is supplied, which is the usual case. See "PDF → markdown" below.
2. **Stage 3 — Query generation** (`modules/literature/literature.py`): DeepSeek generates arXiv search queries from the query-relevant sections of `paper_structure` (`sections.build_query_context` drops references + appendices), not the full paper text.
3. **Stage 4a — Search** (`modules/literature/literature.py`): Tavily search → candidate arXiv IDs. Runs in parallel with **Stage 4b — Cited references** (`modules/literature/references.py`): the paper's own arXiv-id references → `reference_metadata`.
4. **Stage 5 — Metadata** (`modules/shared/arxiv_client.py`): fetch title/abstract/authors from the
   `arxiv` library, falling back to the Semantic Scholar batch API on rate-limits.
5. **Stage 6 — Relevance ranking** (`modules/shared/relevance.py`): DeepSeek scores all candidates in one
   call; `literature._select_with_cited_cap` then keeps the top `config.TOP_K_RELATED` with cited
   references capped at `config.MAX_CITED_RATIO` of the final set. `RelevanceScore` carries
   `published` / `abstract` / `source` forward from the metadata it already holds — these used
   to be dropped here, which made the novelty gate's date filter a **no-op on every retrieved
   candidate** and left its baseline matcher seeing titles with no abstracts.

### Temporal gating (Module 3)

Retrieval used to have no notion of when the target was written, and returned work from the
future: measured over `eval/out/retrieval_overlap.json`, **15 of 120 retrieved papers (12%)
postdate submission**, on 9 of 12 papers — including paper 585's top-ranked hit (April 2026,
seven months late) and paper 575's own later arXiv posting.

`modules/shared/cutoff.py` resolves one date per paper: `recorded` → `--cutoff-date` → the
target's own arXiv `published` → `max(venue_floor, bibliography_floor + 3mo)` → venue → **no
filtering**. The bibliography is a *lower* bound and biased low (0–19 months early across the 8
samples), so it may only ever **loosen** the venue floor, never tighten it — tightening would
move a year of real prior work out of view, silently, in the direction that flatters novelty.
Everything fails open: an unresolvable date means no filter, never a guess.

Enforced twice. First on the **arXiv id alone** (`YYMM` is assigned at v1 submission and never
changes, so this is exact, not an estimate) before Stage 5 spends a metadata call. Then on the
authoritative `published` field after it. **Tavily's `end_date` is deliberately not used** — it
filters on a page-level crawl date that for an arXiv abs page reflects the *latest* version, so
a 2019 paper with a 2026 v4 would vanish. Excluded work is reported in the `retrieval_excluded`
stage, never silently dropped; the cutoff itself is cached as `retrieval_cutoff` so
`p01_e2_novelty_gate` replays the pipeline's answer instead of deriving a different one.

Self-retrievals are dropped in the pipeline too (they were previously excluded only in `eval/`),
using the same `titlematch.same_title` predicate the eval reports `is_self` with.
6. **Stage 7 — Summarization plan** (`understanding.plan_summarization`): decide which related
   papers get full-text treatment vs. abstract-only (capped by `MAX_FULL_TEXT_PAPERS`).
   No PDF is fetched here — there is deliberately **no pre-download step**. An earlier one
   fetched *every* ranked paper into `related_pdfs/<paper_id>/` under a filename no consumer
   ever read, so it re-downloaded on each run, ignored `--skip-fulltext-related`, and wrote
   404 bodies to disk as `.pdf`.
7. **Stage 8 — Summaries** (`understanding.build_all_summaries`): per-paper related-work
   summaries. This is the **only** place a related PDF is downloaded, and only for the papers
   Stage 7 marked `full_text` — via `arxiv_client.download` (timeout, retries,
   `raise_for_status`) into the same `<cache>/related/` dir it converts from and reuses across
   targets.
8. **Stage 9a — Review** (`modules/understanding/summarize_and_review.py`): final ICLR-style
   review with rating + confidence (label scales defined as `RATING_LABELS` /
   `CONFIDENCE_LABELS`), OR
   **Stage 9b — Scoring** (`modules/understanding/scorer.py`): integer 1–10 on each of the 7
   `DIMENSIONS`, or on any subset. `scorer.py` is a **backend router**; the work happens in one
   of two backends, and both score from the same verified evidence ledger so their outputs are
   comparable. Select with `--score-backend` / `SCORE_BACKEND`.

   **Stage 9b Pass A — the evidence ledger** (`modules/understanding/ledger.py`), used by both
   backends. One sharded read of the paper (shards are role-partitioned by
   `rubric.SHARDS`, run in parallel) produces `records`, each pinning a reviewable fact to a
   **verbatim quote** that is then located character-for-character in the markdown by
   `modules/shared/textmatch.py` — so a hallucinated quote is caught before any judgment reads
   it. Ids (`E001…`) are assigned by our code, never by the model. `kind: "absence"` records
   state what the paper does *not* contain (no error bars, no released code) and carry no
   quote; each is corroborated by a deterministic regex probe, and a record the probe
   contradicts is dropped. The ledger is **paper-level, not dimension-level** — it is built
   once and shared, and its `dimensions` field points attention rather than partitioning.

   **Backend `grounded` (default)** — inline in `modules/understanding/scorer.py`. Pass B: one
   context, one structured call, every requested dimension answered together, each citing
   ledger ids. `tools.grounded_score_tool(dims)` builds the schema per call (restricted to the
   requested dimensions, because listing all 7 as required when one was asked for makes the
   model invent the other six) and enforces the ordering **ids → rationale → score**. Context
   order is `paper card → body → related work → ledger → anchors`: long stable material first,
   short varying instruction last. `_audit()` resolves every citation and reports
   `grounded: false` rather than silently rewriting an ungrounded score.

   **Both backends audit through one function**, `ledger.audit_citations`, so `grounded` and
   `defaulted` mean the same thing in both artifacts and `run_info` carries `n_defaulted` on
   each. They had drifted: `grounded` substituted a 5 for an unreturned score without recording
   it, while `agents` set a `defaulted` flag — and `p04_e1_dim_agent_ablation` compares the
   backends on exactly that field, so the grounded arm reported a structural zero defaults
   whatever actually happened.

   **Backend `agents`** — `modules/understanding/agent_scorer.py`. One autonomous Claude Agent
   SDK agent per requested dimension, run concurrently, each **configured entirely from
   `.claude/scoring-agents/score-<dimension>.md`** — model, tool grant, hooks, skills, and
   the recipe choosing which section roles it sees raw / as a visible stub / omitted. Python
   contributes no judgment of its own; changing how a dimension is scored is a markdown edit.
   See `.claude/scoring-agents/README.md` for the frontmatter schema. Not the default: the
   split renders
   ~4–6× the input of one shared context (measured, see below). It is kept because it does two
   things the single-context backend structurally cannot — it makes **per-dimension context an
   experimental variable**, and it lets only the two prior-art dimensions hold web tools. It is
   also the cheaper backend for a **single dimension** (one agent, vs. re-sending the whole
   paper), so it is the right one for iterating on one dimension's rubric.

   **Dimension subsetting.** Both backends accept `--dimensions a,b` and return **only** the
   requested keys — nothing pads a missing dimension with a neutral 5. The subset, the backend
   and the agent variant all enter the `dimension_scores` cache key (`dimension_scores@<tag>`,
   see Caching) and the batch output filename, so two configurations can never read each
   other's answers.

   **Ablation variants.** `.claude/scoring-agents/variants.yaml` declares mechanical
   transforms applied to all 7 agents (`fullraw` = no tailoring, `silent` = the pre-redesign
   silent-drop behaviour, `noledger`, `noweb`, `ledgeronly`, …), selected with
   `--agent-variant`. A
   hand-written `score-<dim>.<variant>.md` overrides the transform for that one dimension. The
   sweep harness is `experiments/p04_e1_dim_agent_ablation/`.

   **Contamination control** (both backends' concern; enforced on the agents path). The
   ground-truth human reviews are on disk in `data/metadata_300.json`, so filesystem tools are
   absent from every allowlist, listed in `disallowed_tools`, denied by `can_use_tool`, and
   denied again by the `block_fs` hook. `block_openreview` denies web calls mentioning
   OpenReview. `block_web` is attached to exactly those agents with no web grant — **derived
   from `tools`, not read from the frontmatter**, so it is also *removed* when a variant grants
   web. Both directions used to be wrong: an agent that forgot to list it ran unguarded, and the
   `allweb` arm granted web to five agents that kept the hook denying every web call, so it
   measured `default`. `validate()` now rejects any grant/guard mismatch. Hook scripts live in
   `.claude/hooks/` and speak Claude Code's own command-hook protocol (PreToolUse JSON on
   stdin, decision on stdout), so each works both as a per-agent hook and in `settings.json`,
   and can be tested with `echo '{...}' | python block_web.py`. `AskUserQuestion` is
   auto-resolved (no human is watching a batch run).

   **Vendor.** The `agents` orchestration always runs on the Agent SDK, but the model behind
   the agents is vendor-routed and defaults to **DeepSeek** (not Anthropic). `SCORE_AGENT_VENDOR`
   (default `deepseek`) selects it; `clients.agent_sdk_target()` maps the vendor to the model
   + an env dict merged into `ClaudeAgentOptions.env` that points the SDK's Claude Code CLI at
   that vendor's Anthropic-compatible endpoint (DeepSeek → `…/anthropic`, auth via
   `DEEPSEEK_API_KEY`). `SCORE_AGENT_VENDOR=anthropic` runs Claude natively via
   `ANTHROPIC_API_KEY`; `SCORE_AGENT_BASE_URL`/`SCORE_AGENT_API_KEY` drive any custom
   Anthropic-compatible gateway. `SCORE_DIMENSION_MODEL` overrides the model name.
   `SCORE_AGENT_CONCURRENCY` (default 4) bounds agents in flight. Per-agent `max_turns` and
   `effort` come from each agent's frontmatter. `SCORE_MAX_BUDGET_USD` is a hard
   `--max-budget-usd` ceiling, **off by default on non-Anthropic vendors** — the CLI prices at
   Anthropic rates whatever endpoint it is pointed at, so a small cap trips immediately and
   kills agents before they submit.

   **Cost is reported in tokens, not dollars.** For the same reason: any `total_cost_usd` on
   DeepSeek is Anthropic pricing applied to another vendor's tokens, and is labelled
   `cost_basis: "anthropic-cli-estimate"`. The vendor-invariant metric is
   `context_duplication_ratio` (context chars ÷ paper chars): measured on sample 585 it is
   **1.12× grounded, 3.8× tailored agents, 5.5–5.6× untailored agents**, which independently
   reproduces the 5.2× figure in `review_pipeline/docs/scoring-redesign.md`.

   **Section disposition is decided without an LLM.** `rubric.section_role(title)` derives a
   section's role from its heading by rule. This replaced the old `section_control` 0/1/2
   reading plan, which cost a call per paper and cached into a git-tracked
   `selection_strategy.md` that worker threads mutated at runtime — making the reading plan,
   and therefore the score, a function of the order papers happened to be processed in. That
   machinery (`section_prep.py`, `selection_strategy.md`, `scorer.md`, `tools`'
   `SECTION_IMPORTANCE_TOOL`, and `score_paper`'s ignored `selections=` argument) is deleted.
   Withheld sections are rendered as **visible stubs** (heading, size, subheadings, the ledger
   ids standing in for them) rather than dropped, so the model can always tell "this paper has
   no ablation study" from "the ablation study was withheld from you".

   Rendering primitives are shared by both backends in `modules/understanding/context.py`
   (`paper_card`, `render_body`, `reference_facts`, `describe_disposition`) — one
   implementation, so the two backends' contexts differ only where a recipe says they should.

Cross-cutting modules (all in `infra/`):
- **`infra/clients.py`** — the *only* place API clients are constructed. `PipelineClients.build()`
  is created once in `main.py` and threaded through every stage; no other module should
  instantiate Anthropic/OpenAI/Tavily clients. `deepseek_chat()` is the shared DeepSeek
  wrapper (DeepSeek uses the OpenAI-compatible SDK with `thinking` mode + retry).
  `get_tool_call()` extracts structured function-call results.
- **`infra/tools.py`** — centralized OpenAI-style function-calling tool schemas for every stage
  (`QUERY_TOOL`, `RELEVANCE_TOOL`, `PLAN_TOOL`, `REVIEW_TOOL`, `SCORE_TOOL`) plus the
  canonical `DIMENSIONS` list. Structured output on the DeepSeek/`LLMVendor` stages goes
  through these schemas. (Note on Stage 9b: the `grounded` backend uses
  `grounded_score_tool(dims)`, built per call so the schema names exactly the requested
  dimensions; the `agents` backend uses its own in-process MCP `submit_score` tool with the
  same ids → rationale → score ordering. `SCORE_TOOL` is now used only by
  `eval/review_scoring.py`. `DIMENSIONS` and `SCORE_SCALE_GUIDE` remain the single source of
  truth for every path — the per-dimension band anchors likewise live once, in
  `rubric.DIMENSION_ANCHORS`, and are injected into both backends' prompts rather than restated
  in the skills.)
- **`infra/config.py`** — all tunables and keys. Note the worker knobs are tuned to API rate
  limits: `TAVILY_SEARCH_WORKERS`, `SUMMARY_WORKERS` (per-paper), `PIPELINE_WORKERS`
  (papers in parallel — each paper ≈17 DeepSeek calls, so keep small).

### Adding or changing a stage
Add the tool schema to `infra/tools.py`, write a thin stage function that takes a
vendor/client and returns plain JSON-serializable data, and register a cache filename in
`infra/cache.py`'s `_STAGE_FILES`. Put that function **inside the owning module's sub-package**
(e.g. `modules/literature/`) when a single module consumes it; put it in `modules/shared/` only
when 2+ modules (or `eval`) share it. Then call it from the owning `PipelineModule.run()` through the cache envelope —
`result = self.stage(ctx, "<stage_key>", lambda: <compute>(...), label="…")` — reading inputs
from / writing outputs to `ctx.data`; if it's a new box, wire the module into
`ReviewPipeline.run()`. `PipelineModule.stage()` handles the
`exists()/load()/save()`/`force_rerun` envelope (a cached value is reused only when truthy),
so the `compute` callable only needs the actual work.

## Caching — important

Two layers, both keyed by paper ID:
- **`StageCache`** (`infra/cache.py`) — primary cache under `config.CACHE_DIR`
  (default `/tmp/paper_reviewer_cache`). One file per stage; `_STAGE_FILES` maps stage →
  filename, `_TEXT_STAGES` (`paper_md`, `review`) are stored as raw text, the rest as JSON.
  `_STAGE_ALIASES` maps a renamed stage's old key to its current one (`ocr` → `paper_md`),
  so caches written before a rename still hit instead of being silently re-spent.
  A stage key may carry a **variant suffix**, `"<stage>@<variant>"` (`split_stage` /
  `stage_filename`), which is folded into the filename. Stage 9b uses it: the same paper
  scored by two backends, on a dimension subset, or under an ablation arm must land in
  separate files, or the second configuration silently loads the first's answer and reports it
  as its own. `ArmStageCache` treats privacy as a property of the base stage, so
  `private_stages={"dimension_scores"}` also covers every variant of it.
- **`_PersistentStageCache`** (`main.py`) — wraps `StageCache` and mirrors every stage to
  `step_outputs/<paper_id>/<stage>.json`. This survives a `/tmp` wipe (server restart,
  ephemeral storage) and re-hydrates the primary cache on load, so no API calls are
  re-spent. Use `--migrate-cache` to backfill `step_outputs/` from an existing primary
  cache after the wrapper was introduced.

Because of caching, **changing a stage's logic does not invalidate old cached output** —
use `--force-rerun` (or delete the relevant cache/`step_outputs` files) when iterating on
a stage, or you'll keep seeing stale results.

## Evaluation / analysis (separate from the pipeline)

These compare pipeline output against real ICLR reviews and are run standalone (as
`python -m review_pipeline.eval.<script>`), not via `main.py`. Ground-truth lives in
`review_pipeline/data/metadata_300.json`; results land in `review_pipeline/eval/out/`.

- **`eval/review_scoring.py`** — maps real ICLR reviewer comments (the `official_values` in
  `metadata_300.json`) onto the 7 scoring dimensions via DeepSeek, producing the same
  `DimensionScores` shape as `scorer.py`. This is how human reviews become comparable to AI scores.
- **`eval/align_review_4_standard.py`** — parses the simulated 4-reviewer files in
  `out/review_4_standard/` and runs them through the same alignment.
- **`eval/compare_distributions.py`** — plots score distributions across deepReview / deepseek /
  human sources (`out/distribution_comparison.png`).
- **`eval/train_classifier.py`** — trains sklearn classifiers mapping the 7 dimension scores to
  ICLR accept/reject decisions.
- **`eval/find_novelty_rejections.py`** — scans `data/metadata_300.json` for `Reject` papers and
  uses DeepSeek to flag those rejected primarily on novelty/originality grounds.
- **`eval/compare_scores.py`** — tabulates one paper's dimension scores across vendors against
  the human committee, from whatever `score_one` wrote. Lives here, not beside the scorer: it
  is analysis over finished artifacts, spends no API call, and reads `experiments.common.corpus`
  for the human column — a direction the pipeline packages deliberately do not import in.
- **`eval/retrieval_overlap.py`** — evaluates Modules 1-3: for each sample paper it runs Module 1
  (read markdown) + Module 2 (`extract_sections`, live) and loads the cached Module 3
  `ranked_papers` from `step_outputs/<id>/`, then checks whether each retrieved paper is already
  cited in the target's References (by inline arXiv id or title) and traces cited works into the
  body sections (Baselines/Experiments/Background) via their author-year key. Self-retrievals are
  excluded; the headline metric is the overlap rate. Emits a comparison table
  (`out/retrieval_overlap.md` + `.json`). No API calls — runs entirely off cached Module 3 output.

The **Stage 9b ablation** lives in the experiments tree rather than in `eval/`, because it
sweeps arms and needs the run-envelope machinery:
`python -m experiments.p04_e1_dim_agent_ablation.run` compares the two scoring backends and the
`agents` backend's context variants over one corpus, on cost (token duplication), groundedness
(citations resolved against the shared ledger), agreement (paired deltas), and inter-dimension
correlation (the anchoring risk of one shared context). **The evidence ledger is built once per
paper and shared by every arm**, so an N-arm sweep costs one Pass A plus N judgments and adding
an arm later is paid at the judgment price only. `--dry-run` prints the plan and the call count
for free. See `experiments/p04_e1_dim_agent_ablation/README.md`. Its arms are declared in that
package and surfaced by `registry.scoring_arms()` — deliberately separate from `registry.Arm`,
which is for review-producing systems occupying a prior-work slot.

Data directories under `review_pipeline/`: `data/mds_a/` and `data/mds_r/`
(accepted/rejected paper markdown inputs),
`test_files/` (sample inputs), `step_outputs/` (the persistent cache mirror), `out/`
(reviews, scores, plots). All of `out/`, `data/`, `test_files/`, and `step_outputs/` are
git-ignored.

## The `.claude/` control plane (Stage 9b `agents` backend)

Not just Claude Code configuration — for the `agents` scoring backend this directory **is the
implementation**. `agent_scorer.py` reads it and dispatches; it contributes no judgment of its
own.

```
.claude/
  scoring-agents/                 NOT `agents/` — see below
    README.md                     the frontmatter schema — read this first
    score-<dimension>.md          one per dimension: model, tools, hooks, skills,
                                  context recipe (frontmatter) + reviewer rules (body)
    score-<dimension>.<var>.md    optional per-dimension variant override
    variants.yaml                 mechanical ablation transforms applied to all 7 agents
  skills/                         discovered by the SDK — must stay at this path
    paper-quality-rubric/         shared conduct + evidence rules (no scale — see Conventions)
    score-<dimension>/            that dimension's criteria, evidence checklist, calibration traps
  hooks/
    block_openreview.py           deny web calls mentioning OpenReview  (mandatory)
    block_fs.py                   deny filesystem/shell tools           (mandatory)
    block_web.py                  deny all web calls (attached iff the agent has no web grant)
  settings.json                   project hooks for interactive Claude Code sessions
```

**Why `scoring-agents/` and not `agents/`.** Claude Code globs `.claude/agents/*.md` and loads
each as one of *its* subagents, under a frontmatter schema that is not this one: it reads
`name`/`description`/`tools`/`model` and ignores `dimension`, `skills`, `max_turns`, `effort`,
`context` and `hooks`. Living there, the seven files said one thing to `agent_scorer.py` and
another to Claude Code, which read `tools: []` as *unrestricted* and attached no hooks at all —
so the five no-web dimensions became interactively invocable agents holding filesystem tools
with no `block_fs`, one directory from the answer key in `data/metadata_300.json`. The scoring
pipeline was never exposed (its agents hold no `Task` tool and cannot dispatch a subagent), but
an interactive session in this repo was. One directory name retires the whole class: one file,
one schema, one reader. `skills/` and `hooks/` stay put — the SDK *does* need to find those.

Which file to edit for which change:

| you want to change | edit |
| --- | --- |
| what a dimension's reviewer is told to look for | `.claude/skills/score-<dim>/SKILL.md` |
| which sections a dimension's agent sees | `context.sections` in its `score-<dim>.md` |
| whether a dimension gets web / the ledger / related work | that file's frontmatter |
| a tool-policy rule | a script in `.claude/hooks/` |
| a whole-grid ablation arm | `.claude/scoring-agents/variants.yaml` |
| the 1–10 scale or a dimension's band anchors | `infra/tools.py` / `rubric.py` — **not** here |

Two invariants worth knowing before editing. **Section roles not listed in a recipe become
visible stubs, never silent drops** — `omit` exists only so an ablation can measure what silent
dropping costs, and `agent_scorer.validate()` fails a default agent that uses it. And
`block_openreview` + `block_fs` are attached to every agent whether listed or not; listing them
is documentation, not activation. Run `python -m review_pipeline.main --validate-agents` after
any edit — it costs nothing and catches schema errors, missing skills, and missing hooks.

## Dashboard (`dashboard/`)

A browser view over the pipeline and the experiments — `python -m dashboard`
(http://127.0.0.1:8000; deps in `dashboard/requirements.txt`). FastAPI (`app.py`) serving one
static HTML/CSS/JS trio, no build step and no frontend dependencies. Three windows: upload a
paper and see its Module 2 section split, manage the PDFs in `prior_work/` against the
registry's four slots, and browse `experiments/results/` in tabs (comparison, one per
generation package, one per evaluation package, plus an arms overview with a review browser).

It is **read-mostly**: it never runs the pipeline and never spends an API call. Its only
writes are the prior-work PDFs it accepts into `prior_work/` (never overwriting). Tabs, arms
and slots are derived from `experiments/registry.py`, so a newly registered prior work shows
up with no frontend change. See `dashboard/README.md`.

## `novelty_rag/` — the reviewer-grounded novelty tester

A **separate top-level package**, beside `review_pipeline/` and `experiments/`. It answers a
question neither of them can: when a real ICLR reviewer argued a paper was not novel *and named
the work that anticipated it*, does a retrieval system independently surface that work, and does a
judge given it reach the reviewer's conclusion?

That turns the human reviews in `review_pipeline/data/metadata_300.json` into a **held-out
retrieval oracle**, and it exists because `experiments/p01_e2_novelty_gate` has no way to know
whether it works. Its own `REFERENCE.md` names the gap: the candidate pool is the target's own
bibliography, and *a paper does not cite the work that scoops it*. Measured — 1 of 13 id-carrying
reviewer-named works appears in its target's references, so that pool caps near **8% recall**.

Three halves, and the separation is the design (it is `karpathy/autoresearch`, restated):

| | | |
| --- | --- | --- |
| `bench/` | the frozen oracle | autoresearch's `prepare.py` |
| `system/` | the thing under test; tunable surface is `policy.yaml` alone | its `train.py` |
| `loop/` | propose → measure → keep or revert, with an append-only ledger | its driver |

**Freezing the evaluator is what makes the loop mean anything** — otherwise the agent improves
the test instead of the system. Enforced three independent ways: `bench/FROZEN.py` pins a sha256
per path (a test asserts it), `.claude/hooks/block_frozen.py` denies the edit by tool policy, and
an AST scan proves `bench/` never imports `system`.

Four invariants worth knowing before editing:

- **The package may import `review_pipeline.*` but never `experiments.*`** — AST-enforced. The
  *tests* may, which is exactly how the vendored p01_e2 adjudication contract
  (`system/vendored_contract.json`, generated mechanically) is diffed against its source without
  the shipped code taking the dependency.
- **The gold set never reaches the system.** It reads only `goldset/public.json` — stem, title,
  has-markdown, split — and every prompt it sends is scanned for gold needles. A hit
  **quarantines the paper** rather than flagging it.
- **The headline is `recall_absent_at_20`**, a macro mean over papers, restricted to gold works
  the paper does *not* already discuss. `named_in_body` is void (the answer is in the input;
  paper 505 is the worked example) and `unknown` is never folded into `absent`.
- **The accept rule reads an interval, not a point**: keep iff the paired bootstrap `ci_low > 0`.

Cost: retuning a fusion weight, `fusion.k` or `final_cap` re-spends **nothing** — no sub-hash
moves and the iteration re-fuses cached channel output. See `novelty_rag/README.md`; the first
paid run is written up in `experiments/TRIALS.md`.

**A free `SEMANTIC_SCHOLAR_API_KEY` is close to mandatory.** Keyless, paper 585 got 24 searches,
24 rate-limits and a pool of zero. `core/search.py` falls back to arXiv (recorded, held constant
per run, never mixed into one comparison), but `bench/resolve.py` deliberately does not — there a
wrong resolution corrupts the oracle, so unresolvable names are dropped.

**Reviewer-written links are mined by regex, not by the model** (`core/urls.py` +
`core/lookup.py`). Five kinds — `arxiv`, `doi`, `acl`, `openreview`, `corpus` — each with a free
keyless resolver, which is what keeps the oracle buildable without an S2 key. Attribution of a
link to a name is tiered (`in_name` > `markdown_link` > `reference_marker` > `proximity`) and the
tier is recorded; `proximity` refuses outright when two ids sit in its window, because a coin flip
there is a permanent wrong answer nothing downstream can detect. OpenReview's API is behind a bot
challenge, so a forum id is resolved by a web search whose hit must carry the **exact** id in its
URL. Worth +9 points of name resolution on the smoke corpus.

## Committing

**When a major change lands, commit it and push to `origin`.** Standing authorization — don't
stop to ask. "Major" means a change someone would want to be able to return to: a new module or
package, a stage's behaviour changed, a bug fixed, a schema or cache key changed, an experiment's
results regenerated. Not: a scratch file, a half-finished edit, or a run you are about to redo.

The rules that make this safe:

- **Push to the current feature branch, never to `main`.** If the current branch *is* `main`,
  branch first.
- **Stage and commit in a single tool invocation** — `git add -A && git commit -m "…"`. The git
  index does not persist between invocations in this environment, so a `git add` in one call and
  a `git commit` in the next commits an empty index and can discard unstaged work.
- **Leave the tree green.** Run the affected tests first; if they fail, fix or say so in the
  commit body rather than committing silently over them.
- **Never commit secrets or data.** `.env`, `review_pipeline/data/`, `out/`, `step_outputs/`,
  `novelty_rag/{cache,runs}/` are git-ignored — check `git status` before `-A`.
- **Say what changed and why**, not what files moved. End the message with the
  `Co-Authored-By:` trailer.

Anything hard to reverse — force-push, rebasing shared history, a tag, a release, opening a PR —
is still a stop-and-ask.

## Conventions

- Stage modules return plain JSON-serializable data and rely on `TypedDict`s
  (`PaperMetadata`, `RelevanceScore`, `PaperSummary`, `DimensionScores`) for shape — keep
  these in sync when changing payloads.
- The 7 quality dimensions are defined once in `tools.py` (`DIMENSIONS`); `agent_scorer.py`
  provides the human-readable `DIMENSION_LABELS` (re-exported from `scorer.py`). Don't
  redefine the list ad hoc. Likewise the 1–10 band meanings live once in
  `tools.SCORE_SCALE_GUIDE` and the per-dimension anchors once in `rubric.DIMENSION_ANCHORS`;
  both are injected into prompts, never restated in a skill or an agent file. An earlier
  version had the scale written twice with different wordings and nothing deciding which won.
- Anything that changes **how a dimension is judged** belongs in `.claude/`, not in Python —
  see the next section.
- DeepSeek is the workhorse model (cheap, function-calling) and drives generation for every
  stage **except 9b**; Anthropic/Tavily clients exist in `PipelineClients`. Model names come
  from `config`. The one exception is dimensional scoring (Stage 9b, `scorer.py`), which runs
  on the Claude Agent SDK (multi-agent) via `ANTHROPIC_API_KEY` — see Stage 9b above.
