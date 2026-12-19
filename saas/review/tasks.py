"""The arq job function for full review generation — registered in ``saas/worker.py``'s
``WorkerSettings.functions``. This is where infra problem #2's watchdog timeouts live: a stage
that overruns its budget degrades the job to an error state rather than hanging a worker slot
forever (which is what would actually turn one slow paper into a traffic-spike problem).
"""
from __future__ import annotations

import asyncio
import datetime as dt
import time

from saas import jobs, papers, settings, usage, vendor as vendor_mod
from saas.cache import release_paper_lock
from saas.db.models import Review
from saas.db.session import session_scope
from saas.review import service


async def run_review_job(
    ctx,
    *,
    review_id: str,
    paper_content_hash: str,
    template: str,
    preferred_vendor: str | None,
    user_id: str | None,
    paper_id: str | None,
) -> dict:
    db = session_scope()
    trace = usage.JobTrace("review", review_id=review_id, template=template)
    try:
        review = db.get(Review, review_id)
        if review is None:
            return {"status": "error", "error": "review row missing"}
        review.status = "running"
        db.commit()
        jobs.publish_progress(review_id, "started")

        start = time.monotonic()
        try:
            jobs.publish_progress(review_id, "loading_paper")
            with usage.traced_stage(trace, "load_paper"):
                markdown = papers.load_markdown(paper_content_hash)
            llm_vendor = vendor_mod.vendor_for(preferred_vendor, "review")

            # Runs on the worker thread generate_full_review executes in (asyncio.to_thread),
            # so it's a plain synchronous call back onto the main thread's event loop's Redis
            # client — publish_progress is a quick fire-and-forget call, safe to make from
            # there the same way it already is from this coroutine.
            on_stage = lambda stage: jobs.publish_progress(review_id, stage)  # noqa: E731
            with usage.traced_stage(trace, "generate_review"):
                result = await asyncio.wait_for(
                    asyncio.to_thread(
                        service.generate_full_review, markdown, llm_vendor,
                        template=template, user_id=user_id, paper_id=paper_id,
                        on_stage=on_stage,
                    ),
                    timeout=settings.REVIEW_STAGE_TIMEOUT_GENERATE + settings.REVIEW_STAGE_TIMEOUT_LITERATURE,
                )

            review.status = "done"
            review.review_md = result["markdown"]
            review.structured = result["structured"]
            review.wall_clock_seconds = time.monotonic() - start
            review.finished_at = dt.datetime.now(dt.timezone.utc)
            db.commit()
            jobs.publish_progress(review_id, "done")
            return {"status": "done", "review_id": review_id, "wall_clock_seconds": review.wall_clock_seconds}
        except asyncio.TimeoutError:
            review.status = "error"
            review.error = "review generation exceeded its time budget"
            db.commit()
            jobs.publish_progress(review_id, "timeout")
            return {"status": "error", "error": "timeout"}
        except Exception as exc:  # noqa: BLE001 — a job failure is reported, never crashes the worker
            review.status = "error"
            review.error = str(exc)
            db.commit()
            jobs.publish_progress(review_id, "error", str(exc))
            return {"status": "error", "error": str(exc)}
    finally:
        trace.close()
        release_paper_lock(paper_content_hash)
        db.close()
        jobs.mark_job_finished()
