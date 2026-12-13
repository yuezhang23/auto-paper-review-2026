from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from saas.auth.deps import get_current_user
from saas.cache import rate_limit
from saas.db.models import Paper, User
from saas.db.session import get_db
from saas.papers import load_markdown
from saas.presubmission import service
from saas.vendor import vendor_for

router = APIRouter(prefix="/api/presubmission", tags=["presubmission"])

#: Deliberately generous and tier-independent — this is meant to be a free, cheap gate a user
#: hits repeatedly while fixing a paper, unlike the full-review quota in saas/review/router.py.
_LIMIT = 20
_WINDOW_SECONDS = 600


class CheckRequest(BaseModel):
    paper_id: str


@router.post("/check")
def check(body: CheckRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    allowed, retry_after = rate_limit(f"presubmission:{user.id}", _LIMIT, _WINDOW_SECONDS)
    if not allowed:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS, "too many pre-submission checks; slow down",
            headers={"Retry-After": str(retry_after)},
        )
    paper = db.get(Paper, body.paper_id)
    if paper is None or paper.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "paper not found")

    vendor = vendor_for(user.preferred_vendor, "score")
    markdown = load_markdown(paper.content_hash)
    return service.run_presubmission_check(markdown, vendor, user_id=user.id, paper_id=paper.id)
