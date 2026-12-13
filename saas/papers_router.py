"""Paper intake endpoints. Kept as its own router (not a feature package under the plan's
four-feature list) because ingestion is infra three features share, not a feature of its own —
mirrors why ``saas/papers.py`` lives at the top level next to ``cache.py``/``usage.py``."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from saas import papers as papers_service
from saas.auth.deps import get_current_user
from saas.db.models import Paper, User
from saas.db.session import get_db

router = APIRouter(prefix="/api/papers", tags=["papers"])


class PaperOut(BaseModel):
    id: str
    title: str | None
    arxiv_id: str | None
    content_hash: str
    status: str


def _out(paper: Paper) -> PaperOut:
    return PaperOut(id=paper.id, title=paper.title, arxiv_id=paper.arxiv_id,
                    content_hash=paper.content_hash, status=paper.status)


class ArxivIn(BaseModel):
    arxiv_id: str


class MarkdownIn(BaseModel):
    markdown: str
    title: str | None = None


@router.post("/arxiv", response_model=PaperOut)
def from_arxiv(body: ArxivIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> PaperOut:
    try:
        paper = papers_service.ingest_arxiv(db, user.id, body.arxiv_id)
    except Exception as exc:  # noqa: BLE001 — OCR/network failures surface as a clear 502
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"could not fetch/convert {body.arxiv_id}: {exc}") from exc
    return _out(paper)


@router.post("/markdown", response_model=PaperOut)
def from_markdown(body: MarkdownIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> PaperOut:
    paper = papers_service.ingest_markdown(db, user.id, body.markdown, title=body.title)
    return _out(paper)


@router.post("/upload", response_model=PaperOut)
async def from_pdf(file: UploadFile, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> PaperOut:
    data = await file.read()
    try:
        paper = papers_service.ingest_pdf(db, user.id, data, file.filename or "upload.pdf")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"could not OCR {file.filename}: {exc}") from exc
    return _out(paper)


@router.get("", response_model=list[PaperOut])
def list_papers(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> list[PaperOut]:
    rows = db.query(Paper).filter(Paper.user_id == user.id).order_by(Paper.created_at.desc()).all()
    return [_out(p) for p in rows]


@router.get("/{paper_id}", response_model=PaperOut)
def get_paper(paper_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> PaperOut:
    paper = db.get(Paper, paper_id)
    if paper is None or paper.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "paper not found")
    return _out(paper)
