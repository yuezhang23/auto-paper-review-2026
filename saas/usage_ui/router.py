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
from saas.db.models import UsageEvent, User
from saas.db.session import get_db
from saas.jobs import progress_channel
from saas.settings import AVAILABLE_VENDORS

router = APIRouter(prefix="/api", tags=["usage"])


@router.get("/usage")
def usage_summary(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    """Per-feature, per-vendor token/cost/latency aggregates for the current user — the
    ``usage.html`` dashboard's only data source. ``cost_basis`` flags the estimate for what
    it is: see ``saas/usage.py``'s docstring on why a non-Anthropic vendor's cost is a label,
    not ground truth."""
    rows = (
        db.query(
            UsageEvent.feature, UsageEvent.vendor, UsageEvent.model,
            func.count(UsageEvent.id).label("n_calls"),
            func.sum(UsageEvent.tokens_in).label("tokens_in"),
            func.sum(UsageEvent.tokens_out).label("tokens_out"),
            func.avg(UsageEvent.latency_ms).label("avg_latency_ms"),
            func.sum(UsageEvent.cost_usd_estimate).label("cost_usd_estimate"),
        )
        .filter(UsageEvent.user_id == user.id)
        .group_by(UsageEvent.feature, UsageEvent.vendor, UsageEvent.model)
        .all()
    )
    return {
        "cost_basis": "anthropic-rate-estimate",
        "rows": [
            {
                "feature": r.feature, "vendor": r.vendor, "model": r.model, "n_calls": r.n_calls,
                "tokens_in": int(r.tokens_in or 0), "tokens_out": int(r.tokens_out or 0),
                "avg_latency_ms": round(r.avg_latency_ms or 0, 1),
                "cost_usd_estimate": round(r.cost_usd_estimate or 0, 4),
            }
            for r in rows
        ],
    }


class VendorIn(BaseModel):
    vendor: str


@router.get("/vendors")
def vendors() -> dict:
    return {"available": list(AVAILABLE_VENDORS)}


@router.patch("/me/vendor")
def set_vendor(body: VendorIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    if body.vendor not in AVAILABLE_VENDORS:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"unknown vendor {body.vendor!r}")
    user.preferred_vendor = body.vendor
    db.commit()
    return {"preferred_vendor": user.preferred_vendor}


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
