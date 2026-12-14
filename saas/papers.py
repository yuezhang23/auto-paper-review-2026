"""Paper ingestion and the content-hash-keyed cache — shared by presubmission, review and
novelty (three callers, so this earns its place as shared infra rather than living in one of
them). Turns an arXiv id, a pasted markdown string, or an uploaded PDF into a ``Paper`` row
plus cached markdown text.

Every stage this module and the feature services touch is keyed by the markdown's **content
hash**, via :mod:`paperlib.cache` directly — not by paper row id — which is infra problem #5:
a re-uploaded or re-fetched identical paper hits the same on-disk cache entry regardless of
which user or ``Paper`` row triggered it.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from sqlalchemy.orm import Session

from paperlib import config as paperlib_config
from paperlib.cache import StageCache
from paperlib.sections import extract_sections

from saas.cache import content_hash
from saas.db.models import Paper


def _cache(content_hash_key: str) -> StageCache:
    return StageCache(content_hash_key, paperlib_config.CACHE_DIR)


def _store_markdown(content_hash_key: str, markdown: str) -> None:
    cache = _cache(content_hash_key)
    if not cache.exists("paper_md"):
        cache.save("paper_md", markdown)


def load_markdown(content_hash_key: str) -> str:
    return _cache(content_hash_key).load("paper_md")


def get_or_build_sections(content_hash_key: str) -> dict:
    """Deterministic section split, cached — safe to call on every request, no LLM."""
    cache = _cache(content_hash_key)
    if cache.exists("paper_structure"):
        return cache.load("paper_structure")
    sections = extract_sections(load_markdown(content_hash_key))
    cache.save("paper_structure", sections)
    return sections


def record_paper(
    db: Session, user_id: str, markdown: str, *, title: str | None = None,
    arxiv_id: str | None = None,
) -> Paper:
    h = content_hash(markdown)
    _store_markdown(h, markdown)
    paper = Paper(user_id=user_id, title=title, arxiv_id=arxiv_id, content_hash=h, status="ready")
    db.add(paper)
    db.commit()
    db.refresh(paper)
    return paper


def ingest_arxiv(db: Session, user_id: str, arxiv_id: str) -> Paper:
    """Fetch metadata + PDF from arXiv and OCR it, via the review pipeline's existing backend —
    this is infra problem #1's upstream half (OCR), not re-derived here."""
    from paperlib import arxiv_client
    from saas.review.pipeline.modules.shared import ocr

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        meta_map = arxiv_client.fetch_metadata([arxiv_id])
        canonical = arxiv_id.split("v")[0]
        meta = (meta_map or {}).get(canonical) or (meta_map or {}).get(arxiv_id)
        pdf_path = arxiv_client.download(arxiv_id, tmp_dir, pdf_url=(meta or {}).get("pdf_url"))
        markdown, _ = ocr.convert_pdf_to_markdown(
            arxiv_id.replace(".", "_"), pdf_path, tmp_dir / "ocr_output"
        )
    title = (meta or {}).get("title")
    return record_paper(db, user_id, markdown, title=title, arxiv_id=arxiv_id)


def ingest_pdf(db: Session, user_id: str, pdf_bytes: bytes, filename: str) -> Paper:
    from saas.review.pipeline.modules.shared import ocr

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        pdf_path = tmp_dir / filename
        pdf_path.write_bytes(pdf_bytes)
        markdown, _ = ocr.convert_pdf_to_markdown(pdf_path.stem, pdf_path, tmp_dir / "ocr_output")
    return record_paper(db, user_id, markdown)


def ingest_markdown(db: Session, user_id: str, markdown: str, title: str | None = None) -> Paper:
    return record_paper(db, user_id, markdown, title=title)
