from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from saas.auth.deps import get_current_user
from saas.cache import acquire_paper_lock, rate_limit, release_paper_lock
from saas.db.models import Paper, Review, User
from saas.db.session import get_db
from saas.jobs import check_backpressure, enqueue, job_status, mark_job_started
from saas.review import service

router = APIRouter(prefix="/api/review", tags=["review"])


class GenerateRequest(BaseModel):
    paper_id: str
    template: str = "iclr"


class ReviewOut(BaseModel):
    id: str
    status: str
    job_id: str | None
    review_md: str | None
    structured: dict | None
    error: str | None
    wall_clock_seconds: float | None


def _out(review: Review) -> ReviewOut:
    return ReviewOut(
        id=review.id, status=review.status, job_id=review.job_id, review_md=review.review_md,
        structured=review.structured, error=review.error, wall_clock_seconds=review.wall_clock_seconds,
    )


@router.get("/templates")
def templates() -> dict:
    return {"templates": list(service.TEMPLATES.keys())}


@router.post("/generate", response_model=ReviewOut, dependencies=[Depends(check_backpressure)])
async def generate(
    body: GenerateRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)
) -> ReviewOut:
    paper = db.get(Paper, body.paper_id)
    if paper is None or paper.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "paper not found")
    if body.template not in service.TEMPLATES:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"unknown template {body.template!r}")

    tier = user.subscription.tier if user.subscription else "free"
    from saas import settings
    quota = settings.REVIEW_QUOTA_PREMIUM if tier == "premium" else settings.REVIEW_QUOTA_FREE
    allowed, retry_after = rate_limit(f"review:{user.id}", quota, 60 * 60 * 24)
    if not allowed:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS, "daily review quota reached for your plan",
            headers={"Retry-After": str(retry_after)},
        )
    if not acquire_paper_lock(paper.content_hash):
        raise HTTPException(status.HTTP_409_CONFLICT, "a review is already running for this paper's text")

    review = Review(paper_id=paper.id, mode="review", template=body.template, status="queued")
    db.add(review)
    db.commit()
    db.refresh(review)

    try:
        job_id = await enqueue(
            "run_review_job",
            review_id=review.id, paper_content_hash=paper.content_hash, template=body.template,
            preferred_vendor=user.preferred_vendor, user_id=user.id, paper_id=paper.id,
        )
        mark_job_started()
    except Exception:
        release_paper_lock(paper.content_hash)
        raise
    review.job_id = job_id
    db.commit()
    db.refresh(review)
    return _out(review)


@router.get("/{review_id}", response_model=ReviewOut)
def get_review(review_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> ReviewOut:
    review = db.get(Review, review_id)
    if review is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "review not found")
    paper = db.get(Paper, review.paper_id)
    if paper is None or paper.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "review not found")
    # No arq lookup needed here: the job itself writes status/result straight onto this row
    # (saas/review/tasks.py), so a plain read is always current — polling this endpoint is
    # exactly as fresh as polling the job.
    return _out(review)
