"""Chatbot tools for this feature. ``run_novelty_check`` is premium-gated here too, not just on
the HTTP route — a tool call is a second front door and must honor the same gate.
``search_external`` is the chatbot's "search for external data" action and reuses
``novelty_rag.core.search``'s existing Tavily-backed search rather than reimplementing
retrieval; it needs no subscription tier."""
from __future__ import annotations

import anyio

from saas.db.models import NoveltyCheck, Paper, User
from saas.db.session import session_scope
from saas.jobs import enqueue, mark_job_started
from saas.toolrag.registry import ToolSpec, register


async def _handle_run_novelty_check(user: User, payload: dict) -> dict:
    def _is_premium() -> bool:
        # A fresh session, not the caller's: ``user`` was loaded on a request-scoped session
        # that may already be closed by the time an async tool handler runs.
        db = session_scope()
        try:
            fresh = db.get(type(user), user.id)
            sub = fresh.subscription if fresh else None
            return bool(sub and sub.is_premium)
        finally:
            db.close()

    if not await anyio.to_thread.run_sync(_is_premium):
        return {
            "error": "novelty checking is a premium feature",
            "checkout_url": "/api/billing/checkout-session",
        }

    def _prepare() -> dict:
        db = session_scope()
        try:
            paper = db.get(Paper, payload.get("paper_id"))
            if paper is None or paper.user_id != user.id:
                return {"error": "paper not found"}
            nc = NoveltyCheck(paper_id=paper.id, status="queued")
            db.add(nc)
            db.commit()
            db.refresh(nc)
            return {"check_id": nc.id, "content_hash": paper.content_hash, "title": paper.title, "paper_id": paper.id}
        finally:
            db.close()

    prepared = await anyio.to_thread.run_sync(_prepare)
    if "error" in prepared:
        return prepared

    job_id = await enqueue(
        "run_novelty_job", check_id=prepared["check_id"], paper_content_hash=prepared["content_hash"],
        paper_title=prepared["title"], preferred_vendor=user.preferred_vendor,
        user_id=user.id, paper_id=prepared["paper_id"],
    )
    mark_job_started()
    return {"check_id": prepared["check_id"], "status": "queued", "job_id": job_id}


async def _handle_search_external(_user: User, payload: dict) -> dict:
    def _run() -> dict:
        from novelty_rag.core.search import SearchService

        hits = SearchService().search(payload.get("query", ""), limit=int(payload.get("limit") or 10))
        return {"results": hits}

    return await anyio.to_thread.run_sync(_run)


register(ToolSpec(
    name="run_novelty_check",
    description="Queue a premium novelty check (retrieval-grounded originality verification) on one of the user's papers.",
    input_schema={
        "type": "object",
        "required": ["paper_id"],
        "properties": {"paper_id": {"type": "string"}},
    },
    handler=_handle_run_novelty_check,
))

register(ToolSpec(
    name="search_external",
    description="Search the web for papers or context related to a query (Tavily-backed retrieval).",
    input_schema={
        "type": "object",
        "required": ["query"],
        "properties": {
            "query": {"type": "string"},
            "limit": {"type": "integer", "description": "Max results, default 10."},
        },
    },
    handler=_handle_search_external,
))
