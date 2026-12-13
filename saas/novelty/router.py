from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from saas.auth.deps import require_premium
from saas.db.models import NoveltyCheck, Paper, User
from saas.db.session import get_db
from saas.jobs import check_backpressure, enqueue, mark_job_started

router = APIRouter(prefix="/api/novelty", tags=["novelty"])


class CheckRequest(BaseModel):
    paper_id: str


class CheckOut(BaseModel):
    id: str
    status: str
    job_id: str | None
    graph: dict | None
    error: str | None


def _out(check: NoveltyCheck) -> CheckOut:
    return CheckOut(id=check.id, status=check.status, job_id=check.job_id, graph=check.graph, error=check.error)


@router.post("/check", response_model=CheckOut, dependencies=[Depends(check_backpressure)])
async def check(
    body: CheckRequest, user: User = Depends(require_premium), db: Session = Depends(get_db)
) -> CheckOut:
    paper = db.get(Paper, body.paper_id)
    if paper is None or paper.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "paper not found")

    nc = NoveltyCheck(paper_id=paper.id, status="queued")
    db.add(nc)
    db.commit()
    db.refresh(nc)

    job_id = await enqueue(
        "run_novelty_job", check_id=nc.id, paper_content_hash=paper.content_hash,
        paper_title=paper.title, preferred_vendor=user.preferred_vendor,
        user_id=user.id, paper_id=paper.id,
    )
    mark_job_started()
    nc.job_id = job_id
    db.commit()
    db.refresh(nc)
    return _out(nc)


@router.get("/{check_id}", response_model=CheckOut)
def get_check(check_id: str, user: User = Depends(require_premium), db: Session = Depends(get_db)) -> CheckOut:
    nc = db.get(NoveltyCheck, check_id)
    if nc is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "novelty check not found")
    paper = db.get(Paper, nc.paper_id)
    if paper is None or paper.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "novelty check not found")
    return _out(nc)
