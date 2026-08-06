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

The reference-parsing recipe — :func:`references_block` and :func:`reference_entries` — lives
here and is the single implementation. ``eval/retrieval_overlap.py`` used to carry a second copy
of it; that copy is gone, because the two drifting apart would mean the eval counting a
reference the pipeline never looked at.
"""
from __future__ import annotations

import re
import logging

from review_pipeline.modules.shared import arxiv_client
from review_pipeline.modules.shared.arxiv_client import PaperMetadata
from review_pipeline.modules.literature.query_design import _normalize_title

logger = logging.getLogger(__name__)

# Inline arXiv id in a reference entry, in either the "arXiv:2404.14327" preprint form or the
# "arxiv.org/abs|pdf|html/2502.02150" URL form. Captures the canonical id; version suffix is
# stripped by the caller.
_REF_ARXIV_ID_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf|html)/|arxiv:\s*)(\d{4}\.\d{4,5})(?:v\d+)?",
    re.IGNORECASE,
)


def references_block(paper_structure: dict | None) -> str:
    """Return the raw text of the paper's References/Bibliography section (or "" if absent)."""
    for sec in (paper_structure or {}).get("sections", []) or []:
        if _normalize_title(sec.get("title", "")).startswith(("reference", "bibliograph")):
            return sec.get("raw", "")
    return ""


def reference_entries(refs_block: str) -> list[str]:
    """Split a references block into individual entries.

    Strips converter ``<--- Page Split --->`` markers and a leading ``# references`` header, splits on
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
    for entry in reference_entries(references_block(paper_structure)):
        for m in _REF_ARXIV_ID_RE.finditer(entry):
            aid = m.group(1)
            if aid not in seen:
                seen.add(aid)
                ids.append(aid)
    return ids


#: Body sections whose mention of a work makes it likely to be a baseline, in priority order.
#: A work whose numbers appear in the experiments is prior work with a matched setting; a work
#: named only in the bibliography may be a citation for context.
_PROMINENCE = ("baselines", "experiments", "background")


def rank_cited_by_prominence(cited_ids: list[str], paper_structure: dict | None,
                             metadata: dict[str, PaperMetadata]) -> list[str]:
    """Order cited arXiv ids by how prominently the paper itself discusses them.

    Exists because the pool used to take ``list(reference_metadata)[:MAX_CITED_REFERENCES]``,
    and a References section is ordered alphabetically by first author — so the cited slots went
    to authors A through D and everything after that was invisible to the review, regardless of
    whether the paper compared against it. That is not an arbitrary cut, it is a systematically
    wrong one.

    The ordering signal is free and needs no model: :mod:`citation_match` already resolves a
    reference's author-year key and reports which body sections mention it. A work discussed
    under Baselines outranks one discussed under Experiments, which outranks one that appears
    only in the bibliography. Ties keep the paper's own reference order, so the result is stable.

    **This is a heuristic, and it is only as good as the author-year matcher.** On paper 546 it
    promotes HELENE and GaLore — both methodologically close — but also demotes LoRA, which any
    reviewer of a low-rank paper would want. It is better motivated than ordering by first
    author's surname, which carries no information at all, but it should not be trusted with a
    tight cut; ``config.MAX_CITED_REFERENCES`` was raised alongside it so that fewer works are
    dropped by *any* ordering.
    """
    from review_pipeline.modules.literature.citation_match import match_retrieved

    ranked = [{"arxiv_id": aid, "title": (metadata.get(aid) or {}).get("title", "")}
              for aid in cited_ids]
    rows = {r["arxiv_id"]: r for r in match_retrieved(ranked, "", paper_structure or {})}

    def key(item: tuple[int, str]) -> tuple[int, int]:
        position, aid = item
        sections = (rows.get(aid) or {}).get("sections") or {}
        rank = next((i for i, b in enumerate(_PROMINENCE) if sections.get(b)), len(_PROMINENCE))
        return rank, position

    return [aid for _, aid in sorted(enumerate(cited_ids), key=key)]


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
