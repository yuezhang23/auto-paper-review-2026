"""The arq worker process — every background job function the platform's routers and
chatbot tools enqueue, in one place so ``arq saas.worker.WorkerSettings`` is the one command
that starts it. Run with::

    arq saas.worker.WorkerSettings
"""
from __future__ import annotations

from arq.connections import RedisSettings

from saas import settings
from saas.novelty.tasks import run_novelty_job
from saas.review.tasks import run_review_job


class WorkerSettings:
    functions = [run_review_job, run_novelty_job]
    redis_settings = RedisSettings.from_dsn(settings.REDIS_URL)
    #: Matches the backpressure ceiling in saas/settings.py — the worker itself should never
    #: accept more concurrent jobs than the HTTP layer promises to admit.
    max_jobs = settings.JOB_QUEUE_BACKPRESSURE_DEPTH
    #: arq's own default (300s) sat silently under tasks.py's inner asyncio.wait_for budget
    #: (SAAS_STAGE_TIMEOUT_GENERATE + _LITERATURE), so a slow job could get killed by arq itself
    #: before the inner timeout ever fired its own clean "timeout" status. Kept a fixed margin
    #: above the inner budget so the inner timeout is always the one that trips first.
    job_timeout = settings.REVIEW_STAGE_TIMEOUT_GENERATE + settings.REVIEW_STAGE_TIMEOUT_LITERATURE + 60
