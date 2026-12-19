"""Infra problem #8 (token usage + model switching) and the SSE half of #3 (progress
streaming for a running job) — both are "read what's already recorded elsewhere", so they
share one small router rather than needing their own feature package.
"""
from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from saas.auth.deps import get_current_user
from saas.cache import get_redis
from saas.db.models import Paper, UsageEvent, User
from saas.db.session import get_db
from saas.jobs import progress_channel
from saas.settings import AVAILABLE_VENDORS

router = APIRouter(prefix="/api", tags=["usage"])


@router.get("/usage")
def usage_summary(
    paper_id: str | None = None, user: User = Depends(get_current_user), db: Session = Depends(get_db),
) -> dict:
    """Per-paper, per-stage, per-vendor token/cost/latency aggregates for the current user —
    the ``usage.html`` dashboard's only data source.

    Grouped by ``(paper_id, feature, stage, vendor, model)`` rather than just
    ``(feature, vendor, model)`` so usage can be tracked per paper (pass ``paper_id`` to filter
    to one) and visualized at the *intermediate* stage granularity (a review's ``loading_paper``
    / ``building_ledger`` / ``generating_review`` stay distinct rows instead of one lumped
    "review" total) — see ``saas/review/service.py``'s ``on_stage`` callback and
    ``saas/jobs.publish_progress`` for where those stage names come from. A ``paper_id`` of
    ``None`` on a row means the call wasn't tied to a paper (a plain chat turn with no active
    paper, say); the frontend labels that "(no paper)".

    ``cost_basis`` flags the estimate for what it is: see ``saas/usage.py``'s docstring on why
    a non-Anthropic vendor's cost is a label, not ground truth.
    """
    q = db.query(
        UsageEvent.paper_id, UsageEvent.feature, UsageEvent.stage, UsageEvent.vendor, UsageEvent.model,
        func.count(UsageEvent.id).label("n_calls"),
        func.sum(UsageEvent.tokens_in).label("tokens_in"),
        func.sum(UsageEvent.tokens_out).label("tokens_out"),
        func.avg(UsageEvent.latency_ms).label("avg_latency_ms"),
        func.sum(UsageEvent.cost_usd_estimate).label("cost_usd_estimate"),
    ).filter(UsageEvent.user_id == user.id)
    if paper_id is not None:
        q = q.filter(UsageEvent.paper_id == paper_id)
    rows = q.group_by(
        UsageEvent.paper_id, UsageEvent.feature, UsageEvent.stage, UsageEvent.vendor, UsageEvent.model,
    ).all()

    paper_ids = {r.paper_id for r in rows if r.paper_id}
    titles = {
        p.id: p.title or p.id[:8]
        for p in db.query(Paper.id, Paper.title).filter(Paper.id.in_(paper_ids)).all()
    } if paper_ids else {}

    return {
        "cost_basis": "anthropic-rate-estimate",
        "rows": [
            {
                "paper_id": r.paper_id, "paper_title": titles.get(r.paper_id) if r.paper_id else None,
                "feature": r.feature, "stage": r.stage, "vendor": r.vendor, "model": r.model,
                "n_calls": r.n_calls,
                "tokens_in": int(r.tokens_in or 0), "tokens_out": int(r.tokens_out or 0),
                "avg_latency_ms": round(float(r.avg_latency_ms or 0), 1),
                "cost_usd_estimate": round(float(r.cost_usd_estimate or 0), 4),
            }
            for r in rows
        ],
    }


@router.get("/usage/papers")
def usage_papers(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    """Papers this user has at least one usage event for — populates the usage page's paper
    filter without the frontend having to cross-reference the full ``/api/papers`` list against
    usage rows itself."""
    rows = (
        db.query(Paper.id, Paper.title)
        .join(UsageEvent, UsageEvent.paper_id == Paper.id)
        .filter(UsageEvent.user_id == user.id)
        .distinct()
        .all()
    )
    return {"papers": [{"id": r.id, "title": r.title or r.id[:8]} for r in rows]}


class VendorIn(BaseModel):
    vendor: str
    #: "generation" (review/pre-submission/novelty, the default) or "chat" — the two are
    #: decoupled per-user preferences (saas/db/models.py's User.preferred_vendor vs.
    #: preferred_chat_vendor); this field picks which one this call updates.
    scope: str = "generation"


@router.get("/vendors")
def vendors() -> dict:
    return {"available": list(AVAILABLE_VENDORS)}


@router.patch("/me/vendor")
def set_vendor(body: VendorIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    if body.vendor not in AVAILABLE_VENDORS:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"unknown vendor {body.vendor!r}")
    if body.scope not in ("generation", "chat"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"unknown scope {body.scope!r}")
    if body.scope == "chat":
        user.preferred_chat_vendor = body.vendor
    else:
        user.preferred_vendor = body.vendor
    db.commit()
    return {"preferred_vendor": user.preferred_vendor, "preferred_chat_vendor": user.preferred_chat_vendor}


@router.get("/jobs/{job_id}/events")
async def job_events(job_id: str, request: Request, _user: User = Depends(get_current_user)) -> StreamingResponse:
    """Server-sent events, one line per stage transition, sourced from the Redis pub/sub
    channel the worker publishes to (``saas/jobs.py:publish_progress``) — this is what lets
    the frontend show "parsing... searching... scoring..." instead of a blank spinner for up
    to 5 minutes."""

    async def _stream():
        pubsub = get_redis().pubsub()
        pubsub.subscribe(progress_channel(job_id))
        try:
            while True:
                if await request.is_disconnected():
                    break
                message = pubsub.get_message(timeout=1.0)
                if message and message["type"] == "message":
                    stage, _, detail = message["data"].partition("|")
                    yield f"data: {json.dumps({'stage': stage, 'detail': detail})}\n\n"
                    if stage in ("done", "error", "timeout"):
                        break
                else:
                    await asyncio.sleep(0.5)
        finally:
            pubsub.close()

    return StreamingResponse(_stream(), media_type="text/event-stream")
