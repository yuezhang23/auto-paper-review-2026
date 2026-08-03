# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A fork of DeepSeek's open-source **DeepSeek-OCR** project, extended with a custom
**`review_pipeline`** that turns research-paper PDFs (or pre-converted markdown) into
ICLR-style peer reviews and 7-dimension quality scores. The OCR model is used as one
stage (PDF → markdown); the bulk of the original work lives in the top-level
`review_pipeline/` package.

Two layers coexist:
- **Upstream OCR code** — `DeepSeek-OCR-master/DeepSeek-OCR-vllm/` (vLLM backend, GPU)
  and `DeepSeek-OCR-master/DeepSeek-OCR-hf/` (transformers backend). Largely unmodified
  from upstream; the README at repo root documents install/inference for these.
- **The review pipeline** — `review_pipeline/` at the repo root. This is where almost
  all custom work happens.

### Package layout (`review_pipeline/`)
The package is organized into subpackages by role:
- **`modules/`** — the object-oriented pipeline layer. Each flowchart box is its **own
  sub-package** holding its `PipelineModule` and the stage code only that module uses:
  `markdown/` (`markdown.py`), `sections/` (`sections.py` — Module 2, splits `paper_md` into
  the major-section JSON `paper_structure`; owns the section splitter `paper_prep.py`),
  `literature/`
  (`literature.py` — query generation + Tavily search inline), and `understanding/`
  (`understanding.py` — related-work summarization + ICLR review inline; plus the single-owner
  scoring cluster `scorer.py` / `section_prep.py` and the runtime resources
  `scorer.md` + `selection_strategy.md`). Each package's `__init__.py` re-exports its
  `PipelineModule`, so `from review_pipeline.modules.<box> import <Module>` still resolves.
  `base.py` (`PipelineContext`, `PipelineModule` + its `stage()` cache envelope),
  `orchestrator.py` (`ReviewPipeline`), and `shared/` sit at the `modules/` root. See "Pipeline
  architecture" below.
- **`modules/shared/`** — stage implementations **shared across 2+ modules** (or with `eval`),
  kept decoupled here rather than folded into one box: `ocr` (Modules 1 + 4),
  `arxiv_client` / `relevance` (Modules 3 + 4), and `utils.py` — the small
  helpers used across nearly every module (`call_tool_json`, the
  `vendor.chat → get_tool_call → json.loads` boilerplate, and `build_related_work_context`).
- **`infra/`** — cross-cutting infrastructure: `clients.py`, `config.py`, `tools.py`,
  `cache.py`.
- **`eval/`** — standalone analysis scripts (`review_scoring`, `align_review_4_standard`,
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
- OCR (PDF→markdown) requires a GPU + vLLM and the DeepSeek-OCR model weights. The
  pipeline can skip OCR entirely by feeding it pre-converted `.md`/`.mmd` files, which is
  the common path during development on non-GPU machines.

### Markdown input format (images)
The paper markdown files have the **inserted images stripped out**, but each image's
**original position is preserved as a placeholder** of the form `![](images/2_0.jpg)`. The
number in the image filename matches the figure indexing in the text, and both the figure's
in-text **citation and its explanatory caption/discussion are preserved** in the markdown.
So a placeholder marks where a figure sits, but the actual image bytes are absent — any
stage reasoning over a paper sees the surrounding text and caption, not the image itself.

## Running the pipeline

All commands run from the **repo root** (the package is imported as `review_pipeline`):

```bash
# Single markdown file → one review
python -m review_pipeline.main --markdown review_pipeline/test_files/505.md --output out/505.md

# Batch: every .md found recursively under a dir, parallelized
python -m review_pipeline.main --markdown-dir review_pipeline/data/mds_a --output-dir out/

# Score on 7 quality dimensions instead of writing a prose review
python -m review_pipeline.main --markdown-dir review_pipeline/data/mds_a --output-dir out/ --score-dimensions

# Single PDF (runs OCR — needs GPU)
python -m review_pipeline.main --pdf paper.pdf --output out/paper.md
```

Key flags: `--force-rerun` (ignore all caches), `--skip-ocr-related` (abstracts-only for
related papers, no GPU OCR of references), `--skip-related-work` (skip the whole optional
related-work path — Literature Search + Related Understanding — and review/score the target
paper alone), `--workers N` (batch parallelism), `--venue`,
and `--migrate-cache` (one-shot backfill, see Caching below). API keys can be passed as
`--anthropic-api-key` / `--deepseek-api-key` / `--tavily-api-key` to override `.env`.

Batch mode auto-skips papers whose output already exists, so reruns are resumable. In
`--score-dimensions` batch mode every paper appends to one shared `out/ai_results.json`.

## Pipeline architecture (the big picture)

**Object-oriented layer (`review_pipeline/modules/`).** The pipeline is organized as the
flowchart modules (`reviewer_flowchart.drawio`), each a `PipelineModule` subclass that
runs one or more cached steps via `self.stage(ctx, stage_key, compute, label=…)` and threads
state through a shared `PipelineContext` (`.data` blackboard). (The former Module 2, Paper
Classification, was removed; the slot is now reused by Section Parsing below.)

1. `MarkdownModule` (`markdown.py`) — Module 1: PDF/markdown → `paper_md` (`ocr` stage).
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
4. `RelatedUnderstandingModule` (`understanding.py`) — *optional* — build a learning note
   (summary) per related paper: `summarization_plan`+`summaries` (+ related-PDF pre-download).
   Runs **before** Module 5.
5. `TargetUnderstandingModule` (`understanding.py`) — the **terminal** module: understand +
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

1. **Stage 2 — OCR** (`modules/shared/ocr.py` → `run_dpsk_ocr_pdf.py`): PDF → markdown.
   Lazily imported so the GPU model only loads when actually needed; skipped when a
   `--markdown` file is supplied. `build_ocr_engine()` warms the vLLM model once so it's
   reused across papers in a batch. Note: `ocr.py` resolves the backend at
   `<review_pipeline>/DeepSeek-OCR-vllm/run_dpsk_ocr_pdf.py` (three parents up from
   `modules/shared/ocr.py`), but the upstream code actually lives at
   `DeepSeek-OCR-master/DeepSeek-OCR-vllm/` — so a GPU/OCR run needs that dir reachable there
   (move/symlink it).
2. **Stage 3 — Query generation** (`modules/literature/literature.py`): DeepSeek generates arXiv search queries from the query-relevant sections of `paper_structure` (`sections.build_query_context` drops references + appendices), not the full paper text.
3. **Stage 4a — Search** (`modules/literature/literature.py`): Tavily search → candidate arXiv IDs. Runs in parallel with **Stage 4b — Cited references** (`modules/literature/references.py`): the paper's own arXiv-id references → `reference_metadata`.
4. **Stage 5 — Metadata** (`modules/shared/arxiv_client.py`): fetch title/abstract/authors from the
   `arxiv` library, falling back to the Semantic Scholar batch API on rate-limits.
5. **Stage 6 — Relevance ranking** (`modules/shared/relevance.py`): DeepSeek scores all candidates in one
   call; `literature._select_with_cited_cap` then keeps the top `config.TOP_K_RELATED` with cited
   references capped at `config.MAX_CITED_RATIO` of the final set.
6. **Stage 7 — Summarization plan** (`understanding.plan_summarization`): decide which related
   papers get full-text treatment vs. abstract-only (capped by `MAX_FULL_TEXT_PAPERS`).
   `run_pipeline` then pre-downloads needed PDFs into `related_pdfs/<paper_id>/`.
7. **Stage 8 — Summaries** (`understanding.build_all_summaries`): per-paper related-work
   summaries (full-text papers are OCR'd here too).
8. **Stage 9a — Review** (`modules/understanding/understanding.py`): final ICLR-style review with rating + confidence
   (label scales defined as `RATING_LABELS` / `CONFIDENCE_LABELS`), OR
   **Stage 9b — Scoring** (`modules/understanding/scorer.py`): integer 1–10 on each of 7 `DIMENSIONS`.
   9b is a **multi-agent orchestration on the Claude Agent SDK** (`claude-agent-sdk`): one
   autonomous agent per dimension (each with the `paper-quality-rubric` skill, web
   search, and an in-process MCP `submit_score` tool), run concurrently, then their 7
   `{rationale, score}` results are assembled directly into the merged `DimensionScores`
   (no separate judge/reconciliation agent). A PreToolUse hook blocks any web search/fetch
   touching OpenReview (and filesystem tools are disabled) so agents can't read the paper's
   human reviews; `AskUserQuestion` is auto-resolved when no human answers.
   **Vendor:** the orchestration always runs on the Agent SDK, but the model behind the
   agents is vendor-routed and defaults to **DeepSeek** (not Anthropic). `SCORE_AGENT_VENDOR`
   (default `deepseek`) selects it; `clients.agent_sdk_target()` maps the vendor to the model
   + an env dict merged into `ClaudeAgentOptions.env` that points the SDK's Claude Code CLI at
   that vendor's Anthropic-compatible endpoint (DeepSeek → `…/anthropic`, auth via
   `DEEPSEEK_API_KEY`). `SCORE_AGENT_VENDOR=anthropic` runs Claude natively via
   `ANTHROPIC_API_KEY`; `SCORE_AGENT_BASE_URL`/`SCORE_AGENT_API_KEY` drive any custom
   Anthropic-compatible gateway. `SCORE_DIMENSION_MODEL` optionally overrides the model name.
   Models/concurrency/cost are env tunable (`SCORE_AGENT_CONCURRENCY` default 4). Cost
   controls (the SDK is conversational, so each turn re-bills accumulated context — these
   bound spend): `SCORE_MAX_TURNS` (default 8), `SCORE_MAX_BUDGET_USD` (default 0.20, a hard
   per-agent `--max-budget-usd` ceiling — only enforced on the Anthropic vendor, since the CLI
   needs model pricing), `SCORE_EFFORT` (default `low`), and `SCORE_WEB_DIMENSIONS` (default
   `originality,contextualization_relative_to_prior_work` — only these agents get
   WebSearch/WebFetch; the other 5 score from paper text + related-work summaries only).
   Per-paper total cost is logged as `[scorer] paper scored: $X total`. The skill lives
   at `.claude/skills/paper-quality-rubric/SKILL.md` (discovered via
   `setting_sources=["project"]`).
   **Stage 9-prep — shared section prep** (`modules/understanding/section_prep.py`): the section-prep
   layer is written to serve the shipped Claude scorer (`scorer.py`) **and** a planned DeepSeek/LangGraph
   backend (`scorer_deepseek.py`, referenced in the docstrings/tool schemas but **not yet present in the
   tree**) from one implementation. Both consume the same two artifacts — `paper_sections` and
   `selections`. `paper_sections` is **reused directly from Module 2's deterministic `paper_structure`**
   (`sections.extract_sections` / `_split_major_sections`; raw sections only — no second split, no eager
   summarization), and `selections` is the `section_control` plan (picks raw/summary/omit per section per
   dimension, learning unknown section types into `selection_strategy.md`).
   `section_prep.prepare_paper_sections(paper_sections, vendor, cache=…)` takes the already-split sections
   and computes/caches only `selections` (the `section_selections` stage), so reruns and a switch between
   backends reuse the work instead of re-spending DeepSeek calls. `section_control` lives in `section_prep`
   (which has no Claude dependency) and is re-exported from `scorer` for backward compatibility.
   Per-section **summaries are generated on demand inside the scorer** (Stage 9b, not a prep step):
   `scorer._attach_needed_summaries` summarizes (via the DeepSeek `vendor`) only the sections a dimension's
   plan marks as `1`, once, reused across all 7 dimensions. The scorer exposes
   `score_paper(paper_sections, summaries, vendor, selections=None)` — `main.run_pipeline` passes
   the cached `selections`; when omitted, `score_paper` computes them itself.

Cross-cutting modules (all in `infra/`):
- **`infra/clients.py`** — the *only* place API clients are constructed. `PipelineClients.build()`
  is created once in `main.py` and threaded through every stage; no other module should
  instantiate Anthropic/OpenAI/Tavily clients. `deepseek_chat()` is the shared DeepSeek
  wrapper (DeepSeek uses the OpenAI-compatible SDK with `thinking` mode + retry).
  `get_tool_call()` extracts structured function-call results.
- **`infra/tools.py`** — centralized OpenAI-style function-calling tool schemas for every stage
  (`QUERY_TOOL`, `RELEVANCE_TOOL`, `PLAN_TOOL`, `REVIEW_TOOL`, `SCORE_TOOL`) plus the
  canonical `DIMENSIONS` list. Structured output on the DeepSeek/`LLMVendor` stages goes
  through these schemas. (Note: `modules/understanding/scorer.py` no longer uses `SCORE_TOOL` — it moved to the
  Claude Agent SDK with its own MCP `submit_score` tool; `SCORE_TOOL` is still used by the
  `eval/review_scoring.py` script. `DIMENSIONS` remains the single source of truth for both
  paths.)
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
  filename, `_TEXT_STAGES` (`ocr`, `review`) are stored as raw text, the rest as JSON.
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
- **`eval/retrieval_overlap.py`** — evaluates Modules 1-3: for each sample paper it runs Module 1
  (read markdown) + Module 2 (`extract_sections`, live) and loads the cached Module 3
  `ranked_papers` from `step_outputs/<id>/`, then checks whether each retrieved paper is already
  cited in the target's References (by inline arXiv id or title) and traces cited works into the
  body sections (Baselines/Experiments/Background) via their author-year key. Self-retrievals are
  excluded; the headline metric is the overlap rate. Emits a comparison table
  (`out/retrieval_overlap.md` + `.json`). No API calls — runs entirely off cached Module 3 output.

Data directories under `review_pipeline/`: `data/mds_a/` and `data/mds_r/`
(accepted/rejected paper markdown inputs), `data/related_pdfs/` (downloaded references),
`test_files/` (sample inputs), `step_outputs/` (the persistent cache mirror), `out/`
(reviews, scores, plots). All of `out/`, `data/`, `test_files/`, and `step_outputs/` are
git-ignored.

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

## Conventions

- Stage modules return plain JSON-serializable data and rely on `TypedDict`s
  (`PaperMetadata`, `RelevanceScore`, `PaperSummary`, `DimensionScores`) for shape — keep
  these in sync when changing payloads.
- The 7 quality dimensions are defined once in `tools.py` (`DIMENSIONS`); `scorer.py`
  provides the human-readable `DIMENSION_LABELS`. Don't redefine the list ad hoc.
- DeepSeek is the workhorse model (cheap, function-calling) and drives generation for every
  stage **except 9b**; Anthropic/Tavily clients exist in `PipelineClients`. Model names come
  from `config`. The one exception is dimensional scoring (Stage 9b, `scorer.py`), which runs
  on the Claude Agent SDK (multi-agent) via `ANTHROPIC_API_KEY` — see Stage 9b above.
