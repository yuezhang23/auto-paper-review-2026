"""The candidate pool a novelty claim is adjudicated against.

Two sources, in priority order:

1. **The paper's own cited references.** Module 3's ``references.fetch_reference_metadata``
   already extracts arXiv ids from the References section and resolves title + abstract. No
   LLM cost, no search API, and these are the works the paper positions itself against — its
   baselines, which is where a novelty claim is most often quietly overstated.
2. **Module 3's retrieved neighbours**, when a cached ``ranked_papers`` exists for the paper.
   The corpus was generated with related work switched off, so this is usually empty; it is
   wired up anyway so that turning Module 3 on later strengthens the gate with no code change.

What this pool cannot do is the thing worth saying out loud: **a paper does not cite the work
that scoops it.** Source 1 finds overlap the authors already knew about; source 2 is the only
one that could find a blind spot, and it is the one usually absent. So an ``anticipated``
verdict is trustworthy and a ``novel`` verdict is "not anticipated *by the work this paper
knows about*". The gate is conservative in a single, statable direction, which is worth more
than a wider pool of unknown provenance.

The pool is cached on disk per paper: resolving 30 arXiv ids is slow, and every arm reuses
the same pool forever.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from experiments.common import RESULTS_ROOT, STEP_OUTPUTS_ROOT
from experiments.common.corpus import PaperRecord
from experiments.common.envelope import write_json_atomic

POOL_DIR = RESULTS_ROOT / "p01_e2_novelty_gate" / "pool"

#: Cap on candidates put in front of the judge. Beyond ~40 the prompt stops fitting a useful
#: abstract per candidate, and the marginal reference is a citation-for-context rather than a
#: competing method.
MAX_CANDIDATES = 40

#: Abstracts are truncated: the judge needs to know what a work does, not read it.
ABSTRACT_CHARS = 700


def _paper_structure(paper: PaperRecord) -> dict:
    from review_pipeline.modules.sections.sections import extract_sections
    return extract_sections(paper.markdown())


def cited_references(paper: PaperRecord) -> list[dict]:
    """Cited arXiv works with title + abstract, via Module 3's own reference resolver."""
    try:
        from review_pipeline.modules.literature.references import fetch_reference_metadata
        metadata = fetch_reference_metadata(_paper_structure(paper))
    except Exception as exc:  # noqa: BLE001
        print(f"    [{paper.stem}] reference lookup failed: {type(exc).__name__}: {exc}")
        return []
    return [{"arxiv_id": aid, "title": (meta or {}).get("title", ""),
             "abstract": (meta or {}).get("abstract", ""), "source": "cited"}
            for aid, meta in metadata.items() if (meta or {}).get("title")]


def retrieved_neighbours(stem: str) -> list[dict]:
    """Module 3's ``ranked_papers`` for this paper, if any cached run produced them."""
    out: list[dict] = []
    seen: set[str] = set()
    for path in sorted(STEP_OUTPUTS_ROOT.rglob(f"{stem}/ranked_papers.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        for entry in _as_list(payload):
            aid = str(entry.get("arxiv_id") or entry.get("id") or "").strip()
            if not aid or aid in seen or not entry.get("title"):
                continue
            seen.add(aid)
            out.append({"arxiv_id": aid, "title": entry.get("title", ""),
                        "abstract": entry.get("abstract", ""), "source": "retrieved"})
    return out


def _as_list(payload: Any) -> list[dict]:
    if isinstance(payload, list):
        return [e for e in payload if isinstance(e, dict)]
    if isinstance(payload, dict):
        for key in ("ranked_papers", "papers", "results"):
            if isinstance(payload.get(key), list):
                return [e for e in payload[key] if isinstance(e, dict)]
    return []


def build_pool(paper: PaperRecord, *, max_candidates: int = MAX_CANDIDATES) -> dict:
    """The candidate pool for one paper: retrieved neighbours first, then cited work.

    Retrieved work is placed first deliberately. It is the only source that can surface an
    overlap the authors did not already know about, so when the cap bites it should displace
    a citation rather than be displaced by one.
    """
    candidates = retrieved_neighbours(paper.stem) + cited_references(paper)
    seen: set[str] = set()
    unique = []
    for entry in candidates:
        aid = entry["arxiv_id"]
        if aid in seen:
            continue
        seen.add(aid)
        unique.append(entry)
    kept = unique[:max_candidates]
    for i, entry in enumerate(kept, start=1):
        entry["candidate_id"] = f"P{i:02d}"
    return {
        "stem": paper.stem,
        "candidates": kept,
        "n_total": len(unique),
        "n_kept": len(kept),
        "n_cited": sum(1 for e in kept if e["source"] == "cited"),
        "n_retrieved": sum(1 for e in kept if e["source"] == "retrieved"),
        "truncated": len(unique) > len(kept),
    }


def load_or_build(paper: PaperRecord, *, force: bool = False) -> dict:
    path = POOL_DIR / f"{paper.stem}.json"
    if path.exists() and not force:
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached.get("candidates") is not None:
                return cached
        except (json.JSONDecodeError, OSError):
            pass
    pool = build_pool(paper)
    write_json_atomic(path, pool)
    return pool


def format_candidates(pool: dict) -> str:
    """The pool as the judge sees it — id, source, title, truncated abstract."""
    if not pool.get("candidates"):
        return "(no candidate prior work could be resolved for this paper)"
    blocks = []
    for entry in pool["candidates"]:
        abstract = (entry.get("abstract") or "").strip().replace("\n", " ")
        if len(abstract) > ABSTRACT_CHARS:
            abstract = abstract[:ABSTRACT_CHARS].rsplit(" ", 1)[0] + " …"
        blocks.append(f"[{entry['candidate_id']}] ({entry['source']}, arXiv:{entry['arxiv_id']}) "
                      f"{entry['title']}\n{abstract or '(no abstract available)'}")
    return "\n\n".join(blocks)


def candidate_ids(pool: dict) -> set[str]:
    return {e["candidate_id"] for e in pool.get("candidates", [])}
