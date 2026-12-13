"""Chatbot tools for this feature: ``regenerate_review`` enqueues the same arq job the HTTP
endpoint does (calling ``saas.jobs.enqueue`` directly, never ``POST /api/review/generate``),
``revise_section`` runs the targeted rewrite in a thread since it's one short LLM call.
"""
from __future__ import annotations

import anyio

from saas.cache import acquire_paper_lock, content_hash
from saas.db.models import Paper, PaperVersion, Review, User
from saas.db.session import session_scope
from saas.jobs import enqueue, mark_job_started
from saas.papers import load_markdown, record_paper
from saas.review import service
from saas.toolrag.registry import ToolSpec, register
from saas.vendor import vendor_for


async def _handle_regenerate(user: User, payload: dict) -> dict:
    def _prepare() -> dict:
        db = session_scope()
        try:
            paper = db.get(Paper, payload.get("paper_id"))
            if paper is None or paper.user_id != user.id:
                return {"error": "paper not found"}
            if not acquire_paper_lock(paper.content_hash):
                return {"error": "a review is already running for this paper"}
            review = Review(
                paper_id=paper.id, mode="review",
                template=payload.get("template", "iclr"), status="queued",
            )
            db.add(review)
            db.commit()
            db.refresh(review)
            return {
                "review_id": review.id, "content_hash": paper.content_hash,
                "template": review.template, "paper_id": paper.id,
            }
        finally:
            db.close()

    prepared = await anyio.to_thread.run_sync(_prepare)
    if "error" in prepared:
        return prepared

    job_id = await enqueue(
        "run_review_job",
        review_id=prepared["review_id"], paper_content_hash=prepared["content_hash"],
        template=prepared["template"], preferred_vendor=user.preferred_vendor,
        user_id=user.id, paper_id=prepared["paper_id"],
    )
    mark_job_started()

    def _attach_job_id() -> None:
        db = session_scope()
        try:
            review = db.get(Review, prepared["review_id"])
            review.job_id = job_id
            db.commit()
        finally:
            db.close()

    await anyio.to_thread.run_sync(_attach_job_id)
    return {"review_id": prepared["review_id"], "status": "queued", "job_id": job_id}


async def _handle_revise_section(user: User, payload: dict) -> dict:
    def _run() -> dict:
        db = session_scope()
        try:
            paper = db.get(Paper, payload.get("paper_id"))
            if paper is None or paper.user_id != user.id:
                return {"error": "paper not found"}
            vendor = vendor_for(user.preferred_vendor, "review")
            markdown = load_markdown(paper.content_hash)
            try:
                new_markdown, diff_summary = service.revise_section(
                    markdown, vendor,
                    section_title=payload.get("section_title", ""),
                    instruction=payload.get("instruction", ""),
                )
            except ValueError as exc:
                return {"error": str(exc)}

            new_paper = record_paper(db, user.id, new_markdown, title=paper.title, arxiv_id=paper.arxiv_id)
            prior_versions = db.query(PaperVersion).filter(PaperVersion.paper_id == paper.id).count()
            db.add(PaperVersion(
                paper_id=new_paper.id, version_num=prior_versions + 1,
                content_hash=content_hash(new_markdown),
                revised_section=payload.get("section_title"), diff_summary=diff_summary,
            ))
            db.commit()
            return {"new_paper_id": new_paper.id, "diff_summary": diff_summary}
        finally:
            db.close()

    return await anyio.to_thread.run_sync(_run)


register(ToolSpec(
    name="regenerate_review",
    description="Queue a fresh full peer review of one of the user's papers, optionally with a different template.",
    input_schema={
        "type": "object",
        "required": ["paper_id"],
        "properties": {
            "paper_id": {"type": "string"},
            "template": {"type": "string", "enum": list(service.TEMPLATES.keys())},
        },
    },
    handler=_handle_regenerate,
))

register(ToolSpec(
    name="revise_section",
    description="Rewrite one named section of the user's paper per their instruction, producing a new paper version.",
    input_schema={
        "type": "object",
        "required": ["paper_id", "section_title", "instruction"],
        "properties": {
            "paper_id": {"type": "string"},
            "section_title": {"type": "string"},
            "instruction": {"type": "string"},
        },
    },
    handler=_handle_revise_section,
))


async def _handle_list_reviews(user: User, payload: dict) -> dict:
    def _run() -> dict:
        db = session_scope()
        try:
            q = db.query(Review).join(Paper, Review.paper_id == Paper.id).filter(Paper.user_id == user.id)
            if payload.get("paper_id"):
                q = q.filter(Review.paper_id == payload["paper_id"])
            rows = q.order_by(Review.created_at.desc()).limit(10).all()
            return {"reviews": [
                {"id": r.id, "paper_id": r.paper_id, "mode": r.mode, "status": r.status,
                 "created_at": r.created_at.isoformat()}
                for r in rows
            ]}
        finally:
            db.close()

    return await anyio.to_thread.run_sync(_run)


async def _handle_get_paper_status(user: User, payload: dict) -> dict:
    def _run() -> dict:
        db = session_scope()
        try:
            paper = db.get(Paper, payload.get("paper_id"))
            if paper is None or paper.user_id != user.id:
                return {"error": "paper not found"}
            latest = (
                db.query(Review).filter(Review.paper_id == paper.id)
                .order_by(Review.created_at.desc()).first()
            )
            return {
                "paper_id": paper.id, "title": paper.title, "status": paper.status,
                "latest_review": {"id": latest.id, "status": latest.status} if latest else None,
            }
        finally:
            db.close()

    return await anyio.to_thread.run_sync(_run)


register(ToolSpec(
    name="list_reviews",
    description="List the user's recent reviews, optionally filtered to one paper.",
    input_schema={"type": "object", "properties": {"paper_id": {"type": "string"}}},
    handler=_handle_list_reviews,
))

register(ToolSpec(
    name="get_paper_status",
    description="Look up a paper's ingestion/processing status and its latest review's status.",
    input_schema={
        "type": "object",
        "required": ["paper_id"],
        "properties": {"paper_id": {"type": "string"}},
    },
    handler=_handle_get_paper_status,
))
