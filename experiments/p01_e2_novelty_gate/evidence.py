"""The candidate pool a novelty claim is adjudicated against.

Three sources, in the order they claim slots when the cap bites:

1. **Baselines the paper runs against.** The strongest novelty evidence there is: the authors
   themselves picked these as the closest comparable work, and their numbers sit in the same
   table, which means the setting is matched *by construction* — the one thing the
   comparability gate is hardest to establish otherwise. :mod:`.setting` names them; we
   resolve those names against the References section here.
2. **Module 3's retrieved neighbours**, when a cached ``ranked_papers`` exists. The only
   source that can surface an overlap the authors did not already know about.
3. **The rest of the paper's cited arXiv references.**

Two filters apply to all three:

**Publication date.** A work published after the target was submitted cannot anticipate it,
and counting one would be plain temporal leakage. DeepReviewer 2.0 does not mention this —
it is ours. Later work is not deleted, it is moved to an ``excluded_later`` list and
reported, because "we found overlap but it postdates you" is information for a reader even
though it is not evidence against the paper.

**Nothing else.** In particular a work is never dropped for being off-topic here; that
judgement belongs to the comparability gate, which records it as background context rather
than discarding it.

What this pool cannot do is worth saying plainly: **a paper does not cite the work that
scoops it.** Sources 1 and 3 find overlap the authors already knew about. Source 2 is the
only one that could find a blind spot. So `substantially_overlapped` is a lower bound and the
gate is conservative in a single, statable direction.

Source 2 was, until recently, *always* empty — :func:`retrieved_neighbours` looked in one
directory that no run has ever written to. The effect was not a slightly thinner pool: with
only self-acknowledged citations to work from, the adjudicator returned `supported` or
`unclear` and never once an overlap tag, so `novelty_support` was the constant 1.0 on every
assessable paper. The lesson worth keeping is that a silently empty source and a genuinely
novel corpus produce identical numbers — which is why `n_retrieved` and `pool_adequacy` are
reported rather than inferred.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

from experiments.common import REPO_ROOT, RESULTS_ROOT, STEP_OUTPUTS_ROOT
from experiments.common.corpus import PaperRecord
from experiments.common.envelope import write_json_atomic

POOL_DIR = RESULTS_ROOT / "p01_e2_novelty_gate" / "pool"

#: Cap on candidates put in front of the judge. Beyond ~40 the prompt stops fitting a useful
#: abstract per candidate, and the marginal reference is a citation-for-context rather than a
#: competing method.
MAX_CANDIDATES = 40

#: Bumped whenever pool construction changes — ordering, filtering, or baseline matching.
#: Without it a cached pool built by an older matcher is silently reused, which is exactly
#: how an acronym-matching fix went unnoticed on a re-run.
POOL_VERSION = "pool_v3"

#: Abstracts are truncated: the judge needs to know what a work does, not read it.
ABSTRACT_CHARS = 700

#: Submission dates by venue — the point after which a work cannot have anticipated the
#: target. Our corpus is ICLR 2026 submissions, whose abstract deadline was late September
#: 2025; a fortnight of slack absorbs arXiv/venue date skew without admitting a whole cycle.
VENUE_CUTOFF = {"ICLR2026": "2025-10-08"}
DEFAULT_VENUE = "ICLR2026"


def _paper_structure(paper: PaperRecord) -> dict:
    """Module 2's section split for this paper, or ``{}`` when it has no markdown to split.

    Tolerant on purpose. The cutoff resolver reads the bibliography out of this, and its whole
    contract is to fail open — a paper that cannot produce text contributes no date evidence and
    falls back to the venue floor, rather than taking the pool down with it.
    """
    try:
        from review_pipeline.modules.sections.sections import extract_sections
        return extract_sections(paper.markdown()) or {}
    except (AttributeError, OSError):
        return {}


def cited_references(paper: PaperRecord) -> list[dict]:
    """Cited arXiv works with title, abstract and publication date."""
    try:
        from review_pipeline.modules.literature.references import fetch_reference_metadata
        metadata = fetch_reference_metadata(_paper_structure(paper))
    except Exception as exc:  # noqa: BLE001
        print(f"    [{paper.stem}] reference lookup failed: {type(exc).__name__}: {exc}")
        return []
    return [{"arxiv_id": aid, "title": (meta or {}).get("title", ""),
             "abstract": (meta or {}).get("abstract", ""),
             "published": (meta or {}).get("published", ""), "source": "cited"}
            for aid, meta in metadata.items() if (meta or {}).get("title")]


#: Every place a Module 3 run may have left its ``ranked_papers``. Both roots are real and the
#: distinction is invisible from here: ``main._PersistentStageCache`` mirrors a plain
#: ``python -m review_pipeline.main`` run to **repo-root** ``step_outputs/``, while
#: ``ArmStageCache`` mirrors an experiment run to ``experiments/step_outputs/``. Globbing only
#: the second is why this function returned nothing for every paper — see the note in
#: :func:`retrieved_neighbours`.
_RANKED_ROOTS = (STEP_OUTPUTS_ROOT, REPO_ROOT / "step_outputs")

#: ``eval/retrieval_overlap.py``'s accumulated output. Not a cache mirror — it is the eval's own
#: artifact — but it holds real Module 3 output for 12 papers under
#: ``papers[stem]["ranked"]``, already carrying ``relevance_score``, ``relationship_type`` and
#: the deterministic ``cited`` / ``match_method`` / section trace. It is the only retrieval
#: record that currently exists on disk, so refusing to read it would keep the pool empty on
#: principle.
_RETRIEVAL_OVERLAP = REPO_ROOT / "review_pipeline" / "eval" / "out" / "retrieval_overlap.json"


def _ranked_from_step_outputs(stem: str) -> list[dict]:
    for root in _RANKED_ROOTS:
        if not root.exists():
            continue
        for path in sorted(root.rglob(f"{stem}/ranked_papers.json")):
            try:
                yield from _as_list(json.loads(path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                continue


def _ranked_from_eval(stem: str) -> list[dict]:
    if not _RETRIEVAL_OVERLAP.exists():
        return []
    try:
        payload = json.loads(_RETRIEVAL_OVERLAP.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    entry = (payload.get("papers") or {}).get(stem) or {}
    # Self-retrievals are already flagged there; a paper cannot anticipate itself.
    return [r for r in (entry.get("ranked") or []) if not r.get("is_self")]


def retrieved_neighbours(stem: str, *, hydrate: bool = True) -> list[dict]:
    """Module 3's retrieved related work for this paper, from wherever a run left it.

    **This function used to return nothing, for every paper.** It globbed only
    ``experiments/step_outputs``, and no ``ranked_papers.json`` has ever been written there — so
    across all 22 cached gate payloads the retrieved-candidate count summed to zero, the pool was
    100% the paper's own citations, and ``novelty_support`` came back a constant 1.0 on every
    assessable paper. A constant is not evidence. Source 2 is the *only* source that can surface
    an overlap the authors did not already know about, so it failing silently removed the whole
    point of the gate.

    ``hydrate`` fetches ``published`` and ``abstract`` for entries that lack them. Both matter
    and neither used to arrive: ``_published_after`` filters on the date, and
    :func:`mark_baselines` matches against title *and* abstract, so an unhydrated candidate is
    both undateable and half-invisible to baseline matching.
    """
    seen: set[str] = set()
    out: list[dict] = []
    for entry in (*_ranked_from_step_outputs(stem), *_ranked_from_eval(stem)):
        aid = str(entry.get("arxiv_id") or entry.get("id") or "").strip()
        if not aid or aid in seen or not entry.get("title"):
            continue
        seen.add(aid)
        out.append({"arxiv_id": aid, "title": entry.get("title", ""),
                    "abstract": entry.get("abstract", "") or "",
                    "published": entry.get("published", "") or "",
                    "relevance_score": entry.get("relevance_score"),
                    "relationship_type": entry.get("relationship_type") or "",
                    "cited_by_target": entry.get("cited"),
                    "source": "retrieved"})
    if hydrate:
        _hydrate(out)
    return out


def _hydrate(candidates: list[dict]) -> None:
    """Fill in missing ``published`` / ``abstract`` from arXiv, in place.

    One batched call for everything still missing a date. Failures are tolerated: an undated
    candidate stays eligible (``_published_after``'s contract), and an abstract-less one is
    simply weaker evidence — neither is worth aborting the pool over.
    """
    need = [c["arxiv_id"] for c in candidates if not c["published"] or not c["abstract"]]
    if not need:
        return
    try:
        from review_pipeline.modules.shared import arxiv_client
        fetched = arxiv_client.fetch_metadata(need)
    except Exception as exc:  # noqa: BLE001
        print(f"    metadata hydration failed for {len(need)} candidate(s): "
              f"{type(exc).__name__}: {exc}")
        return
    for cand in candidates:
        meta = fetched.get(cand["arxiv_id"]) or {}
        cand["published"] = cand["published"] or meta.get("published", "")
        cand["abstract"] = cand["abstract"] or meta.get("abstract", "")
        cand["title"] = cand["title"] or meta.get("title", "")


def _as_list(payload: Any) -> list[dict]:
    if isinstance(payload, list):
        return [e for e in payload if isinstance(e, dict)]
    if isinstance(payload, dict):
        for key in ("ranked_papers", "papers", "results"):
            if isinstance(payload.get(key), list):
                return [e for e in payload[key] if isinstance(e, dict)]
    return []


# The acronym matcher moved to ``review_pipeline.modules.shared.baselines`` so Module 3 can
# order its candidate pool with the same predicate this pool promotes baselines with. Re-exported
# here because ``build_pool`` and the tests refer to it by these names.
from review_pipeline.modules.shared.baselines import (  # noqa: E402
    mark_baselines, norm as _norm, title_acronyms,
)


def resolved_cutoff(paper: PaperRecord, venue: str = DEFAULT_VENUE):
    """This paper's submission cutoff, from the pipeline's resolver.

    Delegated rather than reimplemented so the gate and Module 3 cannot disagree about when a
    paper was written — if they did, retrieval would hand the pool candidates the pool then
    filters out, or worse, wouldn't. The resolver is pure, so identical inputs give identical
    answers on both sides without either having to coordinate.
    """
    from review_pipeline.modules.literature.references import extract_reference_arxiv_ids
    from review_pipeline.modules.shared.cutoff import resolve_cutoff
    return resolve_cutoff(
        reference_arxiv_ids=extract_reference_arxiv_ids(_paper_structure(paper)),
        venue=venue,
        recorded=_recorded_cutoff(paper.stem),
    )


def _recorded_cutoff(stem: str) -> dict | None:
    """A cutoff a pipeline run already resolved and persisted, if one exists.

    Covers the asymmetric case: a run invoked with ``--arxiv-id`` knows the target's real
    submission date, while the gate reading bare markdown can only infer a floor. Replaying the
    recorded value keeps the better answer.
    """
    for root in _RANKED_ROOTS:
        if not root.exists():
            continue
        for path in sorted(root.rglob(f"{stem}/retrieval_cutoff.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if isinstance(payload, dict) and payload.get("date"):
                return payload
    return None


def cutoff_for(paper: PaperRecord, venue: str = DEFAULT_VENUE) -> str:
    """The cutoff date as a plain string — the form ``build_pool`` records and compares."""
    return resolved_cutoff(paper, venue).date or VENUE_CUTOFF.get(
        venue, VENUE_CUTOFF[DEFAULT_VENUE])


def _published_after(entry: dict, cutoff: str) -> bool:
    """Is this candidate too new to have anticipated the target?

    An unknown date is treated as eligible. The alternative — excluding on missing metadata —
    would silently drop older works whose date simply failed to resolve, which is a worse
    error than admitting a handful of undated ones the judge can still assess on content.
    """
    published = (entry.get("published") or "").strip()
    return bool(published) and published > cutoff


def build_pool(paper: PaperRecord, *, baseline_keys: Sequence[str] = (),
               venue: str = DEFAULT_VENUE,
               max_candidates: int = MAX_CANDIDATES) -> dict:
    """The candidate pool for one paper, ordered baselines → retrieved → cited."""
    candidates = retrieved_neighbours(paper.stem) + cited_references(paper)

    seen: set[str] = set()
    unique: list[dict] = []
    for entry in candidates:
        aid = entry["arxiv_id"]
        if aid in seen:
            continue
        seen.add(aid)
        unique.append(entry)

    n_baselines = mark_baselines(unique, baseline_keys)

    cutoff = cutoff_for(paper, venue)
    excluded = [e for e in unique if _published_after(e, cutoff)]
    eligible = [e for e in unique if not _published_after(e, cutoff)]

    # Baselines first — matched setting by construction — then retrieval, which is the only
    # source that can surface an overlap the authors did not already know about.
    rank = {"retrieved": 0, "cited": 1}
    eligible.sort(key=lambda e: (not e.get("is_baseline"), rank.get(e["source"], 2)))

    kept = eligible[:max_candidates]
    for i, entry in enumerate(kept, start=1):
        entry["candidate_id"] = f"P{i:02d}"

    return {
        "stem": paper.stem,
        "pool_version": POOL_VERSION,
        "candidates": kept,
        "excluded_later": [{k: e.get(k) for k in ("arxiv_id", "title", "published", "source")}
                           for e in excluded],
        "cutoff": cutoff,
        "venue": venue,
        "n_total": len(unique),
        "n_kept": len(kept),
        "n_eligible": len(eligible),
        "n_excluded_later": len(excluded),
        "n_cited": sum(1 for e in kept if e["source"] == "cited"),
        "n_retrieved": sum(1 for e in kept if e["source"] == "retrieved"),
        "n_baselines": sum(1 for e in kept if e.get("is_baseline")),
        "n_baselines_found": n_baselines,
        "n_baselines_sought": len(baseline_keys),
        "n_undated": sum(1 for e in kept if not (e.get("published") or "").strip()),
        "truncated": len(eligible) > len(kept),
    }


def load_or_build(paper: PaperRecord, *, baseline_keys: Sequence[str] = (),
                  venue: str = DEFAULT_VENUE, force: bool = False) -> dict:
    """Cached pool. Rebuilt when the baseline set changes, since that reorders it."""
    path = POOL_DIR / f"{paper.stem}.json"
    if path.exists() and not force:
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if (cached.get("candidates") is not None
                    and cached.get("pool_version") == POOL_VERSION
                    and cached.get("n_baselines_sought") == len(baseline_keys)
                    and cached.get("cutoff") == cutoff_for(paper, venue)):
                return cached
        except (json.JSONDecodeError, OSError):
            pass
    pool = build_pool(paper, baseline_keys=baseline_keys, venue=venue)
    write_json_atomic(path, pool)
    return pool


def format_candidates(pool: dict) -> str:
    """The pool as the judge sees it — id, provenance, date, title, truncated abstract."""
    if not pool.get("candidates"):
        return "(no candidate prior work could be resolved for this paper)"
    blocks = []
    for entry in pool["candidates"]:
        abstract = (entry.get("abstract") or "").strip().replace("\n", " ")
        if len(abstract) > ABSTRACT_CHARS:
            abstract = abstract[:ABSTRACT_CHARS].rsplit(" ", 1)[0] + " …"
        tags = [entry["source"]]
        if entry.get("is_baseline"):
            tags.insert(0, "BASELINE THE PAPER RUNS AGAINST")
        published = entry.get("published") or "date unknown"
        blocks.append(f"[{entry['candidate_id']}] ({', '.join(tags)}; {published}; "
                      f"arXiv:{entry['arxiv_id']}) {entry['title']}\n"
                      f"{abstract or '(no abstract available)'}")
    return "\n\n".join(blocks)


def candidate_ids(pool: dict) -> set[str]:
    return {e["candidate_id"] for e in pool.get("candidates", [])}


def candidates_by_id(pool: dict) -> dict[str, dict]:
    return {e["candidate_id"]: e for e in pool.get("candidates", [])}
