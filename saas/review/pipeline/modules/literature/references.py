"""
Module 3 — cited-reference retrieval (a second related-work source alongside Tavily).

The strongest signal a human reviewer uses to judge novelty is the set of **baselines the
paper itself cites**, but the Tavily arXiv search varies run-to-run and frequently misses
those cited baselines. This module reads the target paper's own **References section** (already
split out as a section of Module 2's ``paper_structure``) and resolves each cited work that
carries an inline arXiv id into ``PaperMetadata``, so Module 3 can merge cited papers into the
candidate pool before relevance ranking.

Scope: **arXiv-id references only.** Only entries with an inline arXiv id
(``arXiv:2404.14327`` or ``arxiv.org/abs/2502.02150``) are resolved, via the ID-only
``arxiv_client.fetch_metadata``. Conference-only entries (no arXiv id) are skipped — this keeps
the pipeline arXiv-consistent (Module 4 downloads arXiv PDFs by id).

The reference-parsing recipe mirrors ``eval/retrieval_overlap.py`` (find the references section,
split it into entries); it is reimplemented here rather than imported so ``modules`` does not
depend on ``eval``.
"""
from __future__ import annotations

import re
import logging

from saas.review.pipeline.modules.shared import arxiv_client
from saas.review.pipeline.modules.shared.arxiv_client import PaperMetadata
from saas.review.pipeline.modules.literature.query_design import _normalize_title

logger = logging.getLogger(__name__)

# Inline arXiv id in a reference entry, in either the "arXiv:2404.14327" preprint form or the
# "arxiv.org/abs|pdf|html/2502.02150" URL form. Captures the canonical id; version suffix is
# stripped by the caller.
_REF_ARXIV_ID_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf|html)/|arxiv:\s*)(\d{4}\.\d{4,5})(?:v\d+)?",
    re.IGNORECASE,
)


def _references_block(paper_structure: dict | None) -> str:
    """Return the raw text of the paper's References/Bibliography section (or "" if absent)."""
    for sec in (paper_structure or {}).get("sections", []) or []:
        if _normalize_title(sec.get("title", "")).startswith(("reference", "bibliograph")):
            return sec.get("raw", "")
    return ""


def _reference_entries(refs_block: str) -> list[str]:
    """Split a references block into individual entries.

    Strips OCR ``<--- Page Split --->`` markers and a leading ``# references`` header, splits on
    blank lines, and keeps only entries long enough to be a real reference (``len > 20``).
    """
    cleaned = re.sub(r"<---\s*Page Split\s*--->", "", refs_block)
    cleaned = re.sub(r"^\s*#+\s*references\s*$", "", cleaned, flags=re.IGNORECASE | re.MULTILINE)
    entries = [e.strip() for e in re.split(r"\n\s*\n", cleaned)]
    return [e for e in entries if len(e) > 20]


def extract_reference_arxiv_ids(paper_structure: dict | None) -> list[str]:
    """Extract the arXiv ids cited in the paper's References section.

    Returns a deduplicated, version-stripped list of canonical ids (e.g. ``2404.14327``),
    order preserved. Conference-only references without an inline arXiv id are skipped.
    """
    seen: set[str] = set()
    ids: list[str] = []
    for entry in _reference_entries(_references_block(paper_structure)):
        for m in _REF_ARXIV_ID_RE.finditer(entry):
            aid = m.group(1)
            if aid not in seen:
                seen.add(aid)
                ids.append(aid)
    return ids


def fetch_reference_metadata(paper_structure: dict | None) -> dict[str, PaperMetadata]:
    """Download metadata for every arXiv-id reference cited in ``paper_structure`` (Stage 4b).

    Extracts the cited arXiv ids from the References section and resolves them via the ID-only
    ``arxiv_client.fetch_metadata``. Returns a ``{arxiv_id: PaperMetadata}`` dict — the same
    shape Tavily's Stage 5 metadata uses, so the two sources merge by dict key.
    """
    cited_ids = extract_reference_arxiv_ids(paper_structure)
    if not cited_ids:
        logger.info("no arXiv-id references found in the References section")
        return {}
    metadata = arxiv_client.fetch_metadata(cited_ids)
    logger.info("cited references: %d arXiv ids found, %d resolved to metadata",
                len(cited_ids), len(metadata))
    return metadata
