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
