"""The arq-backed job queue — infra problem #3 (latency control under traffic spikes).

Every paper-processing request (review generation, pre-submission check, novelty check) runs
as a background arq job on Redis rather than inline in the HTTP request: the endpoint enqueues
and returns a ``job_id`` immediately, and progress streams over SSE from a Redis pub/sub
channel the worker publishes to (``saas/usage_ui/router.py``'s ``/api/jobs/{id}/events``).

Backpressure: :func:`check_backpressure` is a FastAPI dependency a router calls before
enqueueing. Past ``settings.JOB_QUEUE_BACKPRESSURE_DEPTH`` jobs in flight, new requests get
``429`` + ``Retry-After`` instead of queueing indefinitely — the valve that keeps a traffic
spike from turning into unbounded worker fan-out (which is what would actually exhaust the
downstream LLM vendor's rate limit).
"""
from __future__ import annotations

from functools import lru_cache

from arq import create_pool
from arq.connections import ArqRedis, RedisSettings
from arq.jobs import Job, JobStatus
from fastapi import HTTPException, status

from saas import settings
from saas.cache import get_redis

#: Tracked ourselves rather than introspected from arq's internal queue structure — one INCR/
#: DECR pair around enqueue/finish is simpler and more portable than depending on arq's
#: private key layout, and it is exactly the number the backpressure check needs.
_INFLIGHT_KEY = "saas:jobs:inflight"

_redis_settings = None


def _arq_redis_settings() -> RedisSettings:
    global _redis_settings
    if _redis_settings is None:
        _redis_settings = RedisSettings.from_dsn(settings.REDIS_URL)
    return _redis_settings


_pool: ArqRedis | None = None


async def get_pool() -> ArqRedis:
    global _pool
    if _pool is None:
        _pool = await create_pool(_arq_redis_settings())
    return _pool


def inflight_count() -> int:
    raw = get_redis().get(_INFLIGHT_KEY)
    return int(raw) if raw else 0


def check_backpressure() -> None:
    """FastAPI dependency: raises 429 past the configured in-flight job ceiling."""
    if inflight_count() >= settings.JOB_QUEUE_BACKPRESSURE_DEPTH:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            detail="the review queue is at capacity; try again shortly",
            headers={"Retry-After": str(settings.JOB_RETRY_AFTER_SECONDS)},
        )


def mark_job_started() -> None:
    get_redis().incr(_INFLIGHT_KEY)


def mark_job_finished() -> None:
    r = get_redis()
    if int(r.get(_INFLIGHT_KEY) or 0) > 0:
        r.decr(_INFLIGHT_KEY)


async def enqueue(func_name: str, **kwargs) -> str:
    pool = await get_pool()
    job = await pool.enqueue_job(func_name, **kwargs)
    get_redis().incr(_INFLIGHT_KEY)
    return job.job_id


async def job_status(job_id: str) -> dict:
    pool = await get_pool()
    job = Job(job_id, pool)
    status_ = await job.status()
    out: dict = {"job_id": job_id, "status": status_.value if status_ else "not_found"}
    if status_ == JobStatus.complete:
        info = await job.result_info()
        out["result"] = info.result if info else None
    return out


# ── progress pub/sub (SSE source) ──────────────────────────────────────────────────

def publish_progress(job_id: str, stage: str, detail: str = "") -> None:
    """Called by a worker mid-job. The SSE endpoint subscribes to this same channel."""
    get_redis().publish(f"progress:{job_id}", f"{stage}|{detail}")


def progress_channel(job_id: str) -> str:
    return f"progress:{job_id}"
