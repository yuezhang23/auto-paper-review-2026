"""Redis: rate limiting, a hot per-paper metadata cache, and content-hash paper locks.

One module, three jobs, because all three are "a small value in Redis with a TTL" and splitting
them into separate files would scatter the one connection pool for no reason. Infra problems
#4 (rate limiting) and #5 (metadata caching) both live here.
"""
from __future__ import annotations

import hashlib
import json
import time
from functools import lru_cache

import redis

from saas import settings


@lru_cache(maxsize=1)
def get_redis() -> redis.Redis:
    return redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)


def content_hash(markdown: str) -> str:
    """The cross-user, cross-row cache key for a paper's text (infra problem #5) — identical
    text hits the same cache entry regardless of who uploaded it or which Paper row owns it."""
    return hashlib.sha256(markdown.encode("utf-8")).hexdigest()


# ── rate limiting (token bucket, fixed window) ──────────────────────────────────────

def rate_limit(key: str, limit: int, window_seconds: int) -> tuple[bool, int]:
    """Returns ``(allowed, retry_after_seconds)``.

    A fixed-window counter, not a sliding log: good enough for the two things this protects
    (per-account review quota, per-account chat spam) and one INCR + one EXPIRE per call
    rather than a sorted-set per key.
    """
    r = get_redis()
    bucket = f"ratelimit:{key}:{int(time.time()) // window_seconds}"
    count = r.incr(bucket)
    if count == 1:
        r.expire(bucket, window_seconds)
    if count > limit:
        ttl = r.ttl(bucket)
        return False, max(ttl, 1)
    return True, 0


# ── per-paper content-hash lock ──────────────────────────────────────────────────────

def acquire_paper_lock(content_hash_key: str, ttl_seconds: int | None = None) -> bool:
    """True if this caller now holds the lock for this paper's content. Prevents two
    concurrent "regenerate the review" requests on the same text from double-spending."""
    r = get_redis()
    ttl = ttl_seconds or settings.PAPER_LOCK_TTL_SECONDS
    return bool(r.set(f"paperlock:{content_hash_key}", "1", nx=True, ex=ttl))


def release_paper_lock(content_hash_key: str) -> None:
    get_redis().delete(f"paperlock:{content_hash_key}")


# ── hot metadata cache (title/authors/abstract), in front of the on-disk StageCache ─────

_METADATA_TTL_SECONDS = 60 * 60 * 24  # a day is plenty; the on-disk cache is the real backstop


def get_cached_metadata(content_hash_key: str) -> dict | None:
    raw = get_redis().get(f"metadata:{content_hash_key}")
    return json.loads(raw) if raw else None


def set_cached_metadata(content_hash_key: str, metadata: dict) -> None:
    get_redis().set(
        f"metadata:{content_hash_key}", json.dumps(metadata), ex=_METADATA_TTL_SECONDS
    )
