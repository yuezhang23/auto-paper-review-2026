# `saas/` — the multi-user product

**What this is.** A FastAPI backend (plus a dependency-free static frontend) that turns the
research primitives in `paperlib/`, `review_pipeline/` and `novelty_rag/` into a product four
people could actually use: a customer-service chatbot, a pre-submission triage gate, full
peer-review generation, and a premium retrieval-grounded novelty checker. It is new as of this
build and is not yet exercised end to end against live Postgres/Redis — see Verification below
for exactly what has and hasn't been run.

**What this is not.** It is not `dashboard/` (a read-only, single-user, no-DB viewer over
`experiments/results/`) and it does not replace `review_pipeline/`'s CLI batch tool — it wraps
pieces of it. It does not touch `novelty_rag/bench/`, the frozen evaluator; the novelty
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
vendor.py           per-user model-switch resolution, without mutating process-wide env vars
papers.py           paper ingestion (arXiv/PDF/markdown) + the content-hash cache, shared by
                    presubmission/review/novelty
papers_router.py    HTTP surface for the above
billing/            Stripe test-mode Checkout + webhook
toolrag/            the chatbot's tool registry + top-K embedding retrieval
chat/               the customer-service agent (Claude Agent SDK) + its persistence
presubmission/      the five-check triage gate (synchronous, no job queue — meant to answer
                    in well under a minute)
review/             full review generation (arq job; long-paper compaction; watchdog timeouts)
novelty/            the premium novelty checker (arq job; wraps novelty_rag/system/)
usage_ui/           token-usage aggregation, model-switch endpoint, job-progress SSE
app.py              mounts every router + the static frontend
worker.py            the arq worker process (run_review_job, run_novelty_job)
static/              vanilla HTML/CSS/JS, one page per feature
```

## The 8 infra problems, and where each one actually lives

1. **Long papers.** `review/service.py:_compact_paper` — past `LONG_PAPER_CHARS`, the review is
   generated from `paperlib.scoring.context`'s paper-card/body rendering plus the
   `paperlib.scoring.ledger` evidence ledger, instead of raw markdown. Same map-reduce the
   7-dimension scorer already pays for.
2. **<5 minute reviews.** No related-work search in the fast path (the single biggest latency
   risk — a deliberate scope cut from `review_pipeline`'s CLI shape, see `review/service.py`'s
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

```bash
pip install -r paperlib/requirements.txt
pip install -r review_pipeline/requirements.txt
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

**Known gap:** arXiv/PDF ingestion (`papers.py:ingest_arxiv/ingest_pdf`) calls
`review_pipeline`'s DeepSeek-OCR backend, which needs vLLM + a GPU that `docker-compose.yml`
does not provision. For local dev without a GPU, use `POST /api/papers/markdown` (the
`papers.html` page's "Add from markdown" form) instead.

## Verification done so far

- Every `saas/` module `py_compile`s and the SQLAlchemy models import cleanly
  (`python -m saas.db.models` style check — 10 tables, matching the migration).
- `saas/db/migrations/versions/0001_init.py` was verified against SQLite (`alembic upgrade
  head` then `downgrade base`, both clean) and its resulting table set diffed against
  `Base.metadata.tables` — identical. It has **not** yet been run against a live Postgres
  (Docker was unavailable in the build environment at the time); do that before trusting it
  in anger — `docker compose up -d postgres && python -m alembic -c saas/alembic.ini upgrade head`.
- The FastAPI app was smoke-tested end to end with `TestClient` against SQLite + `fakeredis`
  (signup → `/me` → add a paper via markdown → papers list → billing status → vendors list →
  vendor switch → usage → review templates → root/static → novelty check correctly 402s
  pre-subscription) — all passed. This is **not** a substitute for a live Postgres/Redis run:
  do that next — `docker compose up -d`, run the migration, start `uvicorn` and `arq`, and walk
  through signup → add a paper → pre-submission check → full review (job queue + progress SSE)
  → chat (tool dispatch) → billing checkout (test card `4242 4242 4242 4242`) → novelty check.
  The job bodies (presubmission/review/novelty LLM calls, the chat agent) need real vendor
  credentials and haven't been exercised against a live model yet.

## What's deliberately out of scope here

A real deployment target (this is a `docker-compose` dev stack, same "runs on a laptop" posture
as `dashboard/`), OAuth, and a second agent/observability framework (LangGraph/LangSmith) —
all decided with the user before this was built. See the approved plan at
`~/.claude/plans/pasted-content-id-36ae-provided-exisitn-agile-heron.md` for the full rationale.
