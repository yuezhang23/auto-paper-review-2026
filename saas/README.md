# `saas/` — the multi-user product

**What this is.** A FastAPI backend (plus a dependency-free static frontend) that turns the
research primitives in `paperlib/` (top-level, shared with `research/`) and `research/
novelty_rag/` into a product four people could actually use: a customer-service chatbot, a
pre-submission triage gate, full peer-review generation, and a premium retrieval-grounded
novelty checker. Its own restored CLI review pipeline is vendored inside it at
`saas/review/pipeline/`. It is new as of this build and is not yet exercised end to end against
live Postgres/Redis — see Verification below for exactly what has and hasn't been run.

**What this is not.** It is not `research/dashboard/` (a read-only, single-user, no-DB viewer
over `research/experiments/results/`) and it does not replace `saas/review/pipeline/`'s CLI batch tool —
it wraps pieces of it. It does not touch `novelty_rag/bench/`, the frozen evaluator; the novelty
checker calls only `novelty_rag/system/`.

## Architecture

One infra layer, four decoupled feature packages. A feature's router and service are the only
files other code may import; a feature calling another feature's capability goes through that
feature's `service.py` (or a registered chat tool) in-process, never back through this
process's own HTTP layer.

```
settings.py       every env-driven setting, one file (mirrors paperlib/config.py's convention)
db/                SQLAlchemy models + Alembic migrations (Postgres)
auth/               email+password, JWT
cache.py            Redis: rate limiting, per-paper content-hash locks, hot metadata cache
jobs.py             arq job queue: enqueue/status/backpressure, progress pub/sub
usage.py            per-call token/cost logging (UsageEvent) + optional Braintrust tracing
vendor.py           per-user model-switch resolution ("auto" routes through llm/; a pinned
                    vendor bypasses it entirely), without mutating process-wide env vars
llm/                the model-agnostic gateway — see "Model gateway" below
papers.py           paper ingestion (arXiv/PDF/markdown) + the content-hash cache, shared by
                    presubmission/review/novelty
papers_router.py    HTTP surface for the above
billing/            Stripe test-mode Checkout + webhook
toolrag/            the chatbot's tool registry + top-K embedding retrieval
chat/               the customer-service agent (Claude Agent SDK) + its persistence
presubmission/      the five-check triage gate (synchronous, no job queue — meant to answer
                    in well under a minute)
review/             full review generation (arq job; long-paper compaction; watchdog timeouts).
                    review/pipeline/ is the vendored CLI batch tool (restored from origin/main)
                    that service.py/tasks.py wrap — see its own section below
novelty/            the premium novelty checker (arq job; wraps novelty_rag/system/)
usage_ui/           token-usage aggregation, model-switch endpoint, job-progress SSE
app.py              mounts every router + the static frontend
worker.py            the arq worker process (run_review_job, run_novelty_job)
static/              app.html+app.js: the chat + collapsible report-canvas shell every feature
                    opens into; papers/billing/usage.html are satellite settings pages
```

## Model gateway (`saas/llm/`)

Model-agnostic and auto-switching, in two unrelated senses that got conflated in the ask until
they were pulled apart:

- **Vendor auto-failover**, for plain completions (presubmission, review, novelty, revise —
  anywhere a feature calls `saas.vendor.vendor_for(...)`). `registry.py` lists every text vendor
  with a configured key as a LiteLLM deployment under one group, `"text-default"`; `gateway.py`
  wraps a `litellm.Router` over that group behind the exact `client.chat.completions.create`
  shape `paperlib.clients.LLMVendor.chat` already calls, so **no call site outside `saas/`
  changed** — `vendor_for(preferred_vendor, stage)` only swaps in this shim when
  `preferred_vendor == "auto"` (now in `settings.AVAILABLE_VENDORS`); a pinned vendor
  (`"deepseek"`, `"openai"`, `"anthropic"`) is unchanged, untouched, zero new risk to it. When
  one deployment in the group errors or rate-limits, the Router cools it down and tries the
  next on the next call — this is the actual "auto switch between models."
- **Vision capability-switching**, for chat image attachments only. This repo strips image
  bytes out of every paper before any model sees it (CLAUDE.md's markdown convention), so there
  is no existing path where a *paper's* content needs a vision model. There is now one new
  path: a user attaches an image in the chat widget (📎 button, `app.js`); `chat/service.py`
  detects it and calls `gateway.describe_image()` against the `"vision-default"` group
  *before* the turn reaches the text agent (the Claude Agent SDK's CLI-backed agent cannot see
  an image passed through its string prompt), folding the vision model's description into the
  text the agent actually reasons over. One turn, two models, chosen by content rather than by
  vendor health.
- **MCP.** The gateway registers one more chat tool the same way every feature already does —
  `list_available_models` (`saas/llm/tools.py`), so the agent can answer "what models can you
  use" by calling a tool instead of the registry being baked into its system prompt. Verified
  live: asking the chat this dispatches `mcp__saas__list_available_models` and answers from the
  real registry.
- **What this does not change.** The chat agent's own underlying model (the thing orchestrating
  tool calls) is still chosen by `vendor.agent_sdk_target_for()`, unchanged — the Claude Agent
  SDK shells out to the Claude Code CLI, which only speaks the Anthropic Messages API, so it
  cannot be put behind a cross-provider LiteLLM router the way a plain completion call can.
  `"auto"` there still falls back to the platform default, as it always did.

## The 8 infra problems, and where each one actually lives

1. **Long papers.** `review/service.py:_compact_paper` — past `LONG_PAPER_CHARS`, the review is
   generated from `paperlib.scoring.context`'s paper-card/body rendering plus the
   `paperlib.scoring.ledger` evidence ledger, instead of raw markdown. Same map-reduce the
   7-dimension scorer already pays for.
2. **<5 minute reviews.** No related-work search in the fast path (the single biggest latency
   risk — a deliberate scope cut from `review/pipeline`'s CLI shape, see `review/service.py`'s
   docstring), plus per-stage watchdog timeouts in `review/tasks.py`.
3. **Latency control under traffic spikes.** Every paper-processing request is an arq job, not
   inline in the request (`jobs.py`); `check_backpressure` returns `429` past
   `JOB_QUEUE_BACKPRESSURE_DEPTH` in-flight jobs.
4. **Rate limiting.** `cache.py:rate_limit` (per-account, tiered by subscription for reviews)
   and `acquire_paper_lock` (per-paper content hash, prevents concurrent regenerate).
5. **Metadata caching.** `papers.py` keys every on-disk cache entry by the markdown's content
   hash via `paperlib.cache.StageCache`, not by `Paper.id` — a re-uploaded identical paper is a
   cache hit regardless of which row or user touched it.
6. **Intermediate-output visibility.** `usage.py:JobTrace` — a Braintrust span per pipeline
   stage when `BRAINTRUST_API_KEY` is set; a complete no-op otherwise.
7. **Agent framework.** Claude Agent SDK only, for the chatbot (`chat/agent.py`) and the
   existing dimension scorers (`paperlib/scoring/agent_scorer.py`) — no second framework.
8. **Token usage + model switching.** Every LLM call logs a `UsageEvent` row (`usage.py`);
   `/api/usage` aggregates it; `vendor.py` + `/api/me/vendor` let a user pick which vendor their
   calls run on, independent of every other concurrent user's choice.

## Setup

All commands run from the repo root. `paperlib/`, `saas/` and `saas/review/pipeline/` (via its
fully qualified `saas.review.pipeline.*` imports) all resolve with nothing beyond the repo root
on `sys.path`. The one exception is the novelty checker (`saas/novelty/`), which imports
`novelty_rag` (unqualified, under `research/`) lazily inside its functions — set
`PYTHONPATH=research` before starting `app`/`worker` if you exercise that feature outside
Docker (the image's `Dockerfile` already sets it).

```bash
pip install -r paperlib/requirements.txt
pip install -r saas/review/pipeline/requirements.txt
pip install -r saas/requirements.txt
docker compose up -d postgres redis
python -m alembic -c saas/alembic.ini upgrade head
uvicorn saas.app:app --reload --port 8000          # terminal 1
arq saas.worker.WorkerSettings                      # terminal 2
```

Open `http://127.0.0.1:8000/static/index.html`. `.env` needs, beyond what `paperlib/config.py`
already requires: `SAAS_JWT_SECRET`, `STRIPE_SECRET_KEY` / `STRIPE_WEBHOOK_SECRET` /
`STRIPE_PRICE_ID_PREMIUM` (test-mode keys from the Stripe dashboard), and optionally
`BRAINTRUST_API_KEY`, `OPENAI_API_KEY` (Tool-RAG embeddings; falls back to a hash vector
without it).

For the Stripe webhook locally: `stripe listen --forward-to localhost:8000/api/billing/webhook`.

**Known gap:** arXiv/PDF ingestion (`papers.py:ingest_arxiv/ingest_pdf`) calls the review
pipeline's DeepSeek-OCR backend (`saas/review/pipeline/modules/shared/ocr.py`), which needs
vLLM + a GPU that `docker-compose.yml` does not provision. For local dev without a GPU, use
`POST /api/papers/markdown` (the `papers.html` page's "Add from markdown" form) instead.

## Verification done so far

The full stack has been run live — `docker compose up -d --build` (Postgres on host port 5433,
since 5432 was already taken by an unrelated native Postgres on the build machine; Redis;
`app`; `worker`) — and exercised with real vendor credentials, not mocks:

- The Alembic migration runs clean against the live Postgres container (not just the earlier
  SQLite check): `migrate` exits 0 before `app`/`worker` are allowed to start
  (`depends_on: condition: service_completed_successfully`).
- Signup → add a paper via markdown → a real pre-submission check (DeepSeek call through the
  full evidence ledger) → a full review queued through `/api/review/generate`, picked up by
  the `worker` container, and polled to `status: done` (~18s wall clock) — all against the
  running stack. This caught and fixed two real bugs: a missing `email-validator` dependency
  (pydantic's `EmailStr` needs it; the app container was crash-looping on import) and a missing
  shared volume between `app` and `worker` (two separate container filesystems — a job only
  gets a paper's content hash, not its markdown, and 404'd reading back a file `app` had
  written to its own container; fixed with the `saas_paper_cache` volume in
  `docker-compose.yml`).
- `saas/llm/`'s gateway: `vendor_for("auto", ...)` through `paperlib.utils.call_tool_json`
  (function calling, not just plain completion) against the live `"text-default"` group;
  `switch to "auto"` via `PATCH /api/me/vendor` then a real presubmission check under it;
  `describe_image()` against a real 1×1 PNG through both vision deployments; a live chat
  message with an attached image correctly switching to a vision model and answering from it;
  and a live chat message asking "what models are available" correctly dispatching
  `mcp__saas__list_available_models` and answering from the real registry.
- The static frontend (`app.html`/`app.js`) was checked byte-for-byte against what the running
  container serves (matching checksums), confirming no stale build.

Not yet exercised live: the Stripe checkout/webhook flow (needs real test-mode keys configured
and a `stripe listen` tunnel) and the novelty checker's full job path (needs Tavily + a longer
run; the 402 paywall path alone has been verified).

## What's deliberately out of scope here

A real deployment target (this is a `docker-compose` dev stack, same "runs on a laptop" posture
as `research/dashboard/`), OAuth, and a second agent/observability framework (LangGraph/LangSmith) —
all decided with the user before this was built. See the approved plan at
`~/.claude/plans/pasted-content-id-36ae-provided-exisitn-agile-heron.md` for the full rationale.
