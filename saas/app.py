"""The FastAPI app — mounts every feature's router and the static frontend.

This file does no feature work itself, same rule ``dashboard/app.py`` follows: it stays thin
because every router owns its own request/response shapes, and every router's service owns
the logic. Run with::

    uvicorn saas.app:app --reload --port 8000
"""
from __future__ import annotations

from fastapi import FastAPI
from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope

from saas import settings
from saas.auth.router import router as auth_router
from saas.billing.router import router as billing_router
from saas.chat.router import router as chat_router
from saas.llm.http import router as llm_router
from saas.novelty.router import router as novelty_router
from saas.papers_router import router as papers_router
from saas.presubmission.router import router as presubmission_router
from saas.review.router import router as review_router
from saas.usage_ui.router import router as usage_router

app = FastAPI(title="Paper review SaaS")

for router in (
    auth_router, papers_router, presubmission_router, review_router,
    novelty_router, billing_router, chat_router, usage_router, llm_router,
):
    app.include_router(router)

class _NoCacheStaticFiles(StaticFiles):
    """Plain StaticFiles sends no Cache-Control at all, so browsers are free to serve a stale
    app.js/styles.css straight from their own cache after a deploy, without even revalidating —
    confusing during active frontend iteration. This is the only place that should ever change;
    a real deployment would want long-lived caching instead, but there is only this one
    environment so far.
    """

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-store"
        return response


app.mount("/static", _NoCacheStaticFiles(directory=settings.STATIC_DIR, html=True), name="static")


@app.get("/")
def root() -> dict:
    return {"name": "Paper review SaaS", "docs": "/docs", "app": "/static/index.html"}
