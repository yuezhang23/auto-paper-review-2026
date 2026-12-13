"""The arq job for the premium novelty checker. Retrieval (Tavily) plus two LLM calls per
paper, so this gets the same watchdog pattern as review generation."""
from __future__ import annotations

import asyncio
import datetime as dt
import time

from saas import jobs, papers, settings, usage, vendor as vendor_mod
from saas.db.models import NoveltyCheck
from saas.db.session import session_scope
from saas.novelty import service


async def run_novelty_job(
    ctx,
    *,
    check_id: str,
    paper_content_hash: str,
    paper_title: str | None,
    preferred_vendor: str | None,
    user_id: str | None,
    paper_id: str | None,
) -> dict:
    db = session_scope()
    trace = usage.JobTrace("novelty", check_id=check_id)
    try:
        check = db.get(NoveltyCheck, check_id)
        if check is None:
            return {"status": "error", "error": "novelty-check row missing"}
        check.status = "running"
        db.commit()
        jobs.publish_progress(check_id, "started")

        try:
            markdown = papers.load_markdown(paper_content_hash)
            llm_vendor = vendor_mod.vendor_for(preferred_vendor, "score")

            with usage.traced_stage(trace, "run_paper"):
                result = await asyncio.wait_for(
                    asyncio.to_thread(
                        service.run_novelty_check, markdown, llm_vendor,
                        stem=paper_content_hash[:16], title=paper_title,
                        user_id=user_id, paper_id=paper_id,
                    ),
                    timeout=settings.REVIEW_STAGE_TIMEOUT_LITERATURE + settings.REVIEW_STAGE_TIMEOUT_GENERATE,
                )

            check.status = "done"
            check.graph = result.get("graph")
            check.finished_at = dt.datetime.now(dt.timezone.utc)
            db.commit()
            jobs.publish_progress(check_id, "done")
            return {"status": "done", "check_id": check_id}
        except asyncio.TimeoutError:
            check.status = "error"
            check.error = "novelty check exceeded its time budget"
            db.commit()
            jobs.publish_progress(check_id, "timeout")
            return {"status": "error", "error": "timeout"}
        except Exception as exc:  # noqa: BLE001
            check.status = "error"
            check.error = str(exc)
            db.commit()
            jobs.publish_progress(check_id, "error", str(exc))
            return {"status": "error", "error": str(exc)}
    finally:
        trace.close()
        db.close()
        jobs.mark_job_finished()
