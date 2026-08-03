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
only one that could find a blind spot, and on a corpus generated with retrieval off it is
empty. So `substantially_overlapped` is a lower bound and the gate is conservative in a
single, statable direction.
"""
from __future__ import annotations

import json
import re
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

#: Bumped whenever pool construction changes — ordering, filtering, or baseline matching.
#: Without it a cached pool built by an older matcher is silently reused, which is exactly
#: how an acronym-matching fix went unnoticed on a re-run.
POOL_VERSION = "pool_v2"

#: Abstracts are truncated: the judge needs to know what a work does, not read it.
ABSTRACT_CHARS = 700

#: Submission dates by venue — the point after which a work cannot have anticipated the
#: target. Our corpus is ICLR 2026 submissions, whose abstract deadline was late September
#: 2025; a fortnight of slack absorbs arXiv/venue date skew without admitting a whole cycle.
VENUE_CUTOFF = {"ICLR2026": "2025-10-08"}
DEFAULT_VENUE = "ICLR2026"


def _paper_structure(paper: PaperRecord) -> dict:
    from review_pipeline.modules.sections.sections import extract_sections
    return extract_sections(paper.markdown())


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
                        "abstract": entry.get("abstract", ""),
                        "published": entry.get("published", ""), "source": "retrieved"})
    return out


def _as_list(payload: Any) -> list[dict]:
    if isinstance(payload, list):
        return [e for e in payload if isinstance(e, dict)]
    if isinstance(payload, dict):
        for key in ("ranked_papers", "papers", "results"):
            if isinstance(payload.get(key), list):
                return [e for e in payload[key] if isinstance(e, dict)]
    return []


_NON_WORD = re.compile(r"[^a-z0-9]+")


def _norm(text: str) -> str:
    return _NON_WORD.sub(" ", (text or "").lower()).strip()


#: Words that carry no initial in an acronym.
_STOP = frozenset("for of the a an with and in to on via using from at by as is are".split())


def title_acronyms(title: str) -> set[str]:
    """Acronyms a title could plausibly be cited by.

    Papers are cited by an acronym their own title spells out rather than states: this
    corpus cites "LCT" for *Long Context Tuning for Video Generation* and "IC-LoRA" for
    *In-Context LoRA for Diffusion Transformers*. Neither string appears in its title, so
    literal matching found 0 of 4 baselines on the trial papers.

    Two shapes cover almost all of it — pure initials (``L``ong ``C``ontext ``T``uning), and
    initials followed by one whole word (``I``n-``C``ontext ``LoRA``) — so we generate both
    over every prefix of the title's content words and let the caller test membership.
    """
    # The leading word always counts even when it is a stopword: "In-Context LoRA" is cited
    # as IC-LoRA, and dropping the "In" turns that into CLoRA and loses the match.
    raw = [w for w in _norm(title).split() if w]
    words = raw[:1] + [w for w in raw[1:] if w not in _STOP]
    out: set[str] = set()
    for k in range(2, min(len(words), 6) + 1):
        initials = "".join(w[0] for w in words[:k])
        out.add(initials)
        # initials of the first k-1 words, then the k-th spelled out
        out.add("".join(w[0] for w in words[:k - 1]) + words[k - 1])
    return out


def mark_baselines(candidates: Sequence[dict], keys: Sequence[str]) -> int:
    """Flag candidates matching a baseline the paper runs against.

    Two matchers, because papers are named two ways. **Whole words** against title and
    abstract catches a literal mention (word-bounded, so ``LCT`` does not hit "collecting");
    :func:`title_acronyms` catches the far more common case where the paper is cited by an
    acronym its own title merely spells out. A name shorter than three characters is skipped:
    below that the false-positive rate swamps any recall.

    Misses are safe. The work stays in the pool as an ordinary citation and only loses its
    priority slot, so this can afford to be conservative.
    """
    hits = 0
    patterns, compact = [], []
    for key in keys:
        norm = _norm(key)
        if len(norm) < 3:
            continue
        patterns.append((key, re.compile(rf"(?<![a-z0-9]){re.escape(norm)}(?![a-z0-9])")))
        compact.append((key, norm.replace(" ", "")))

    for entry in candidates:
        title = entry.get("title", "")
        haystack = _norm(f"{title} {entry.get('abstract', '')}")
        acronyms = title_acronyms(title)
        matched = [k for k, pat in patterns if pat.search(haystack)]
        matched += [k for k, c in compact if c in acronyms and k not in matched]
        entry["is_baseline"] = bool(matched)
        if matched:
            entry["baseline_match"] = matched[0]
            hits += 1
    return hits


def cutoff_for(paper: PaperRecord, venue: str = DEFAULT_VENUE) -> str:
    return VENUE_CUTOFF.get(venue, VENUE_CUTOFF[DEFAULT_VENUE])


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
