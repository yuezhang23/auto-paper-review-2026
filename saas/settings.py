"""Every env-driven setting the SaaS layer reads, and the default it falls back to.

Loaded once at import, same convention as ``paperlib/config.py`` and
``saas/review/pipeline/infra/config.py`` — a ``.env`` at the repo root is read first, so pointing
this layer at a different DB/Redis/Stripe/Braintrust account never needs a code edit.
"""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def _flag(name: str, default: str) -> str:
    return os.getenv(name, default).strip().lower()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


# ── storage ───────────────────────────────────────────────────────────────────────
DATABASE_URL: str = os.getenv(
    "SAAS_DATABASE_URL", "postgresql+psycopg://saas:saas@localhost:5432/saas"
)
REDIS_URL: str = os.getenv("SAAS_REDIS_URL", "redis://localhost:6379/0")

# ── auth ──────────────────────────────────────────────────────────────────────────
JWT_SECRET: str = os.getenv("SAAS_JWT_SECRET", "dev-secret-change-me")
JWT_ALGORITHM: str = "HS256"
JWT_EXPIRE_MINUTES: int = _int("SAAS_JWT_EXPIRE_MINUTES", 60 * 24 * 7)

# ── billing (Stripe test mode) ───────────────────────────────────────────────────
STRIPE_SECRET_KEY: str = os.getenv("STRIPE_SECRET_KEY", "")
STRIPE_WEBHOOK_SECRET: str = os.getenv("STRIPE_WEBHOOK_SECRET", "")
STRIPE_PRICE_ID_PREMIUM: str = os.getenv("STRIPE_PRICE_ID_PREMIUM", "")
#: Where Stripe Checkout sends the browser back to. The frontend pages are static files
#: served by this same app, so these default to local paths rather than a public domain.
BILLING_SUCCESS_URL: str = os.getenv("SAAS_BILLING_SUCCESS_URL", "/static/billing.html?status=success")
BILLING_CANCEL_URL: str = os.getenv("SAAS_BILLING_CANCEL_URL", "/static/billing.html?status=cancelled")

# ── observability ─────────────────────────────────────────────────────────────────
BRAINTRUST_API_KEY: str = os.getenv("BRAINTRUST_API_KEY", "")
BRAINTRUST_PROJECT: str = os.getenv("BRAINTRUST_PROJECT", "auto-paper-review-saas")

# ── rate limits (Redis token buckets; see saas/cache.py) ─────────────────────────
#: Full reviews per rolling 24h, by subscription tier.
REVIEW_QUOTA_FREE: int = _int("SAAS_REVIEW_QUOTA_FREE", 3)
REVIEW_QUOTA_PREMIUM: int = _int("SAAS_REVIEW_QUOTA_PREMIUM", 50)
#: Chat messages per rolling 10 minutes, any tier — the chatbot is cheap per call but a
#: runaway client loop should not be able to fan out into the LLM vendors unbounded.
CHAT_RATE_WINDOW_SECONDS: int = _int("SAAS_CHAT_RATE_WINDOW_SECONDS", 600)
CHAT_RATE_LIMIT: int = _int("SAAS_CHAT_RATE_LIMIT", 30)
#: Seconds a paper-content-hash lock is held while a review/pre-submission job runs for it,
#: so two concurrent "regenerate" requests on the same paper can't double-spend.
PAPER_LOCK_TTL_SECONDS: int = _int("SAAS_PAPER_LOCK_TTL_SECONDS", 60 * 10)

# ── latency / job-queue backpressure ─────────────────────────────────────────────
#: Review jobs considered "fast path": abstract-only related work, grounded (not agents)
#: scoring backend, watchdog timeouts per stage. This is what keeps a review under 5 minutes.
REVIEW_STAGE_TIMEOUT_OCR: int = _int("SAAS_STAGE_TIMEOUT_OCR", 90)
REVIEW_STAGE_TIMEOUT_LITERATURE: int = _int("SAAS_STAGE_TIMEOUT_LITERATURE", 90)
REVIEW_STAGE_TIMEOUT_GENERATE: int = _int("SAAS_STAGE_TIMEOUT_GENERATE", 90)
#: Queue depth (jobs enqueued, not yet picked up) past which new review requests are refused
#: with 429 rather than queued indefinitely — the traffic-spike backpressure valve.
JOB_QUEUE_BACKPRESSURE_DEPTH: int = _int("SAAS_JOB_QUEUE_BACKPRESSURE_DEPTH", 25)
JOB_RETRY_AFTER_SECONDS: int = _int("SAAS_JOB_RETRY_AFTER_SECONDS", 30)

# ── Tool-RAG ──────────────────────────────────────────────────────────────────────
#: How many tool schemas the chatbot's system prompt actually carries per turn, out of the
#: full registry — the lever that cuts per-call tool-schema tokens.
TOOLRAG_TOP_K: int = _int("SAAS_TOOLRAG_TOP_K", 6)

# ── model switching (per-user LLM preference) ────────────────────────────────────
#: Vendors a user may switch their review/chat generation to — the same preset keys
#: `saas.review.pipeline.infra.clients` / `paperlib.clients` already resolve, plus "auto": routes
#: plain completion calls (presubmission/review/novelty, not the chat agent itself — see
#: saas/llm/gateway.py's docstring) through saas.llm's LiteLLM Router, which fails over across
#: every vendor with a configured key instead of pinning one.
AVAILABLE_VENDORS: tuple[str, ...] = ("auto", "deepseek", "openai", "anthropic")
DEFAULT_VENDOR: str = os.getenv("SAAS_DEFAULT_VENDOR", "deepseek")

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
