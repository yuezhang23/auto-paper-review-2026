"""The FastAPI app — mounts every feature's router and the static frontend.

This file does no feature work itself, same rule ``dashboard/app.py`` follows: it stays thin
because every router owns its own request/response shapes, and every router's service owns
the logic. Run with::

    uvicorn saas.app:app --reload --port 8000
"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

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

app.mount("/static", StaticFiles(directory=settings.STATIC_DIR, html=True), name="static")


@app.get("/")
def root() -> dict:
    return {"name": "Paper review SaaS", "docs": "/docs", "app": "/static/index.html"}
