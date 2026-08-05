"""
Module 3 — Literature Search.

Find, retrieve, and rank the target paper's related work as a profile-driven flow: first
*understand* the paper, then *search*, then *rank*. Each box below is a cached stage
(``PipelineModule.stage`` envelope), so reruns reuse prior output and never re-spend API calls.

FLOW
====

    INPUTS (ctx.data)
      paper_structure  ── Module 2 (major-section split; refs + appendices dropped here)
      paper_md         ── Module 1 (full text; used for relevance ranking)
      paper_metadata   ── optional (fetched title/abstract; grounds profiling & queries)
              │
              ▼
    ┌─ Stage 3a · profile ────────────────────────────  query_design.build_paper_profile ─┐
    │  select_query_sections() renders the query-relevant sections as a menu;              │
    │  the LLM picks the 3-4 that cover the proposed idea and answers 5 fixed questions.    │
    │  → profile = {"sections_used": [...], "qa": {question: answer}}    cache: paper_profile│
    └──────────────────────────────────────────────────────────────────────────────────────┘
              │  profile (question→answer dictionary)
              ▼
    ┌─ Stage 3b · queries ───────────────────────────  query_design.generate_search_queries ┐
    │  the LLM turns the profile into per-question arXiv query buckets, flattened            │
    │  methodology + target-problem first, then deduped case-insensitively.                  │
    │  → queries: list[str]                                              cache: queries       │
    └──────────────────────────────────────────────────────────────────────────────────────┘
              │  queries
              ▼
    Related work comes from TWO sources, merged (deduped) into one candidate pool. Stages 4a
    and 4b have no data dependency (Tavily's search API can't exclude arXiv ids at query time —
    the cited-ref exclusion is a post-filter), so they RUN IN PARALLEL:

    ┌─ Stage 4a · search ─────────────────────────────────────────  run_searches (this file) ┐
    │  only the first config.NUM_SEARCH_QUERIES queries are searched (bounds Tavily cost);    │
    │  Tavily search restricted to arxiv.org (parallel, rate-limited), merged results sorted  │
    │  by relevance score; extract_arxiv_ids() parses abs/pdf/html URLs → canonical ids       │
    │  (retry once if none). Ids already cited (Stage 4b) are post-filtered out afterward.     │
    │  → tavily_ids: list[str]                                          cache: search_results │
    └──────────────────────────────────────────────────────────────────────────────────────┘
    ┌─ Stage 4b · cited refs ────────────────────  references.fetch_reference_metadata (this pkg) ┐
    │  parse the paper's own References section (from paper_structure) → inline arXiv ids →       │
    │  arxiv_client.fetch_metadata. These are the paper's cited baselines (priority source).      │
    │  → reference_metadata: {id: PaperMetadata}                          cache: reference_metadata│
    └────────────────────────────────────────────────────────────────────────────────────────────┘
              │  cited refs (priority, ≤ MAX_CITED_REFERENCES) + Tavily fill the rest,
              │  pool bounded by MAX_RELATED_CANDIDATES
              ▼
    ┌─ Stage 5 · metadata ───────────────────────────────  shared.arxiv_client.fetch_metadata ┐
    │  fetch Tavily candidates (arXiv API → title/abstract/authors, Semantic Scholar fallback)│
    │  and merge the cited-reference metadata on top (keyed by id → deduped merge).            │
    │  → arxiv_metadata: {id: PaperMetadata}  (cited + Tavily)          cache: arxiv_metadata  │
    └──────────────────────────────────────────────────────────────────────────────────────┘
              │  arxiv_metadata
              ▼
    ┌─ Stage 6 · relevance ───────────────────────────  shared.relevance.evaluate_relevance ─┐
    │  the LLM scores every candidate against the full paper_md; _select_with_cited_cap()     │
    │  then keeps the config.TOP_K_RELATED most relevant, with cited refs capped at           │
    │  config.MAX_CITED_RATIO (≈60%) of the set so Tavily-found work keeps its slots.         │
    │  → ranked_papers: list[RelevanceScore]                            cache: ranked_papers  │
    └──────────────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
    OUTPUTS (ctx.data): paper_profile, arxiv_metadata, ranked_papers
      → consumed by Module 4 (Related Understanding) when building per-paper summaries.

OWNERSHIP
=========
Profiling + query generation (Stages 3a/3b) live in ``query_design`` (this package). Tavily
search (Stage 4a) lives here; cited-reference resolution (Stage 4b) lives in ``references``
(this package) and runs in parallel with 4a. Metadata fetch (Stage 5, ``arxiv_client``) and
relevance ranking (Stage 6, ``relevance``) live in ``modules/shared/`` because Module 4's
summarizer reuses them.
"""
from __future__ import annotations

import re
import time
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from tavily import TavilyClient

from review_pipeline.modules.shared import arxiv_client, relevance
from review_pipeline.modules.literature.query_design import (
    build_paper_profile,
    generate_search_queries,
)
from review_pipeline.modules.literature.references import (extract_reference_arxiv_ids,
                                                           fetch_reference_metadata,
                                                           rank_cited_by_prominence)
from review_pipeline.modules.shared.cutoff import (Cutoff, partition_ids, partition_metadata,
                                                   resolve_cutoff)
from review_pipeline.modules.shared.titlematch import same_title, target_title
from review_pipeline.infra import config
from review_pipeline.modules.base import PipelineContext, PipelineModule

logger = logging.getLogger(__name__)


def _build_metadata_context(meta: dict | None) -> str | None:
    """Render fetched target metadata into a compact grounding block for the profiler /
    query generation. Returns ``None`` when no metadata is available.
    """
    if not meta:
        return None
    lines = ["=== TARGET PAPER METADATA (authoritative — grounds the search) ==="]
    if meta.get("title"):
        lines.append(f"Title: {meta['title']}")
    if meta.get("categories"):
        lines.append(f"arXiv categories: {', '.join(meta['categories'])}")
    if meta.get("abstract"):
        lines.append(f"Abstract: {meta['abstract']}")
    return "\n".join(lines)


# ── Stage 4a — Tavily search + arXiv ID extraction (was stages/search.py) ────
# Tavily returns abs/pdf *and* arXiv's newer HTML-render URLs (arxiv.org/html/…);
# match all three or most candidate IDs are silently dropped.
_ARXIV_ID_RE = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5}(?:v\d+)?)")


def _search_one(
    query: str,
    max_results: int,
    client: TavilyClient,
    rate_semaphore: threading.Semaphore,
) -> list[dict]:
    with rate_semaphore:
        try:
            response = client.search(
                query=query,
                max_results=max_results,
                search_depth="basic",
                include_domains=["arxiv.org"],
            )
            time.sleep(0.25)  # ~4 req/s per worker slot; free tier is 1 req/s total
        except Exception as exc:
            logger.warning("Tavily search failed for query %r: %s", query, exc)
            return []

    items = []
    for item in response.get("results", []):
        url = item.get("url", "")
        if url:
            items.append({
                "url": url,
                "title": item.get("title", ""),
                "content": item.get("content", ""),
                "score": item.get("score", 0.0),
                "query": query,
            })
    return items


def run_searches(
    queries: list[str],
    max_results_per_query: int = None,
    client: Optional[TavilyClient] = None,
    api_key: Optional[str] = None,
    max_workers: int = None,
) -> list[dict]:
    """Run each query against Tavily in parallel and return deduplicated results, sorted by
    Tavily relevance score (descending).

    max_workers controls concurrency; defaults to config.TAVILY_SEARCH_WORKERS.
    A shared semaphore ensures we don't exceed Tavily's rate limit. Tavily already returns
    each query's hits sorted by score, but results from parallel queries arrive in completion
    order, so the merged list is re-sorted by score — a downstream cap then keeps the globally
    highest-scored candidates.
    """
    max_results_per_query = max_results_per_query or config.MAX_TAVILY_RESULTS
    max_workers = max_workers or config.TAVILY_SEARCH_WORKERS
    client = client or TavilyClient(api_key=api_key or config.TAVILY_API_KEY)

    # One slot = one in-flight request at a time to respect free-tier 1 req/s
    rate_semaphore = threading.Semaphore(max_workers)

    seen_urls: set[str] = set()
    results: list[dict] = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_search_one, q, max_results_per_query, client, rate_semaphore): q
            for q in queries
        }
        for fut in as_completed(futures):
            for item in fut.result():
                if item["url"] not in seen_urls:
                    seen_urls.add(item["url"])
                    results.append(item)

    results.sort(key=lambda r: r.get("score", 0.0), reverse=True)
    return results


def drop_self_hits(
    results: list[dict],
    *,
    target_title_text: str,
    target_arxiv_id: Optional[str] = None,
) -> tuple[list[dict], list[dict]]:
    """Split Tavily results into ``(kept, self_hits)``.

    The search does return the paper being reviewed — usually because a later arXiv version of
    it exists and matches its own topic better than anything else does. Paper 575 in the eval
    corpus retrieves ``2603.03903``, its own posting, at relevance 10/10; treating that as prior
    work would let a paper anticipate itself.

    This runs on the **raw Tavily results**, before ``extract_arxiv_ids``, because Tavily already
    hands back a title (``literature.py``'s ``_search_one`` keeps it) and dropping here costs no
    metadata call. It uses ``titlematch.same_title``, the same predicate
    ``eval/retrieval_overlap`` reports ``is_self`` with, so the eval can never report a
    self-retrieval the pipeline believes it removed.
    """
    canonical = re.sub(r"v\d+$", "", (target_arxiv_id or "").strip())
    kept: list[dict] = []
    dropped: list[dict] = []
    for item in results:
        url = item.get("url", "")
        match = _ARXIV_ID_RE.search(url)
        hit_id = re.sub(r"v\d+$", "", match.group(1)) if match else ""
        by_id = bool(canonical) and hit_id == canonical
        by_title = same_title(item.get("title", ""), target_title_text)
        if by_id or by_title:
            dropped.append({"arxiv_id": hit_id, "title": item.get("title", ""),
                            "matched_on": "arxiv_id" if by_id else "title"})
        else:
            kept.append(item)
    return kept, dropped


def extract_arxiv_ids(results: list[dict]) -> list[str]:
    """Parse arXiv IDs from result URLs, stripping version suffixes.

    Returns a deduplicated list of canonical IDs like '2401.00001'.
    """
    seen: set[str] = set()
    ids: list[str] = []

    for item in results:
        url = item.get("url", "")
        m = _ARXIV_ID_RE.search(url)
        if m:
            raw_id = m.group(1)
            canonical = re.sub(r"v\d+$", "", raw_id)  # strip version
            if canonical not in seen:
                seen.add(canonical)
                ids.append(canonical)

    return ids


# ── Stage 6 — source-aware final selection ───────────────────────────────────
def _select_with_cited_cap(
    ranked: list[dict], cited_ids: set[str], top_k: int, ratio: float,
) -> list[dict]:
    """Pick the top ``top_k`` ranked papers while capping the CITED share at ``ratio``.

    ``ranked`` must already be sorted by relevance (descending). Cited papers (ids in
    ``cited_ids``) are taken in relevance order only up to ``floor(top_k * ratio)`` slots; the
    rest of the slots are reserved for Tavily-discovered work so the final related-work set is
    never dominated by the paper's own references. Cited papers beyond the cap are deferred and
    backfilled **only if** Tavily can't fill ``top_k`` (the cap is relaxed to preserve set size
    rather than return fewer papers). The result is re-sorted by relevance and truncated.
    """
    if top_k <= 0:
        return []
    cited_cap = int(top_k * ratio)
    out: list[dict] = []
    deferred: list[dict] = []
    cited_n = 0
    for r in ranked:
        if len(out) >= top_k:
            break
        is_cited = r.get("arxiv_id") in cited_ids
        if is_cited and cited_n >= cited_cap:
            deferred.append(r)  # over the cited cap — hold for possible backfill
            continue
        out.append(r)
        cited_n += is_cited
    for r in deferred:  # Tavily under-delivered → relax the cap to keep the set full
        if len(out) >= top_k:
            break
        out.append(r)
    out.sort(key=lambda r: r.get("relevance_score", 0), reverse=True)
    return out[:top_k]


class LiteratureSearchModule(PipelineModule):
    name = "Module 3 · Literature Search"

    def run(self, ctx: PipelineContext) -> None:
        paper_md = ctx.data["paper_md"]
        target_meta = ctx.data.get("paper_metadata")
        meta_context = _build_metadata_context(target_meta)
        if meta_context:
            print("  grounding search on fetched target metadata")

        paper_structure = ctx.data.get("paper_structure")

        # Resolve when this paper was written, before anything searches on its behalf. Cached
        # as its own stage so the novelty gate can replay the exact same answer rather than
        # re-deriving a possibly different one — see ``modules/shared/cutoff.py``.
        cutoff = Cutoff.from_json(self.stage(
            ctx, "retrieval_cutoff",
            lambda: resolve_cutoff(
                paper_metadata=target_meta,
                reference_arxiv_ids=extract_reference_arxiv_ids(paper_structure),
                venue=ctx.venue,
                explicit_date=ctx.cutoff_date,
            ).to_json(),
            label="Stage 3 · cutoff",
        ))
        print(f"  submission cutoff: {cutoff.describe()}")

        # Stage 3a — profile the paper into a question→answer dictionary
        self._banner("profiling the paper (question→answer dictionary)")
        profile = self.stage(
            ctx, "paper_profile",
            lambda: build_paper_profile(
                paper_structure, fallback_md=paper_md, venue=ctx.venue,
                vendor=ctx.vendor("query"), extra_context=meta_context,
            ),
            label="Stage 3a · profile",
        )
        used = profile.get("sections_used", []) if isinstance(profile, dict) else []
        print(f"  profiled from {len(used)} sections: {', '.join(used) if used else '(n/a)'}")

        # Stage 3b — queries from the profile
        print("\n[Stage 3b] generating arXiv search queries from the profile")
        queries = self.stage(
            ctx, "queries",
            lambda: generate_search_queries(
                profile, venue=ctx.venue, vendor=ctx.vendor("query"),
                extra_context=meta_context,
            ),
            label="Stage 3b · queries",
        )
        # Cap how many queries actually hit Tavily to bound Stage 4 cost; the highest-priority
        # queries (methodology + target-problem) are ordered first, so the cap keeps them.
        search_queries = (queries or [])[:config.NUM_SEARCH_QUERIES]
        print(f"  {len(queries)} queries generated, sending {len(search_queries)} to Tavily "
              f"(e.g. {search_queries[0] if search_queries else ''!r})")

        # Stages 4a + 4b — two independent related-work sources, run IN PARALLEL.
        # There is NO data dependency between their API calls: Tavily's search API cannot
        # exclude specific arXiv ids at query time (it only takes a query + domain filters), so
        # cited papers can't be pruned *inside* the search — the exclusion is a post-filter on
        # Tavily's results (below). Both stages are network-bound and independent, and each
        # caches to its own stage file, so they run concurrently:
        #   4a · Tavily arXiv search      → search_results
        #   4b · cited references         → reference_metadata (the paper's own baselines)
        self._banner("searching related work (4a Tavily + 4b cited refs, in parallel)")

        def _run_tavily():
            return self.stage(
                ctx, "search_results",
                lambda: run_searches(search_queries, client=ctx.clients.tavily),
                label="Stage 4a · search",
            )

        def _run_refs():
            return self.stage(
                ctx, "reference_metadata",
                lambda: fetch_reference_metadata(paper_structure),
                label="Stage 4b · cited refs",
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_search = pool.submit(_run_tavily)
            fut_refs = pool.submit(_run_refs)
            results = fut_search.result()
            reference_metadata = fut_refs.result()
        print(f"  [4b] {len(reference_metadata)} cited arXiv references resolved")

        # Stage 4a post-processing — extract arXiv IDs (retry the search once if none extracted).
        tavily_ids = extract_arxiv_ids(results)
        if not tavily_ids:
            print("  [4a] No arXiv IDs extracted — re-running search once.")
            results = run_searches(search_queries, client=ctx.clients.tavily)
            ctx.cache.save("search_results", results)
            tavily_ids = extract_arxiv_ids(results)

        # Drop the target paper's own postings before anything spends a metadata call on them.
        # Applied to the extracted ids rather than to ``results`` so it survives the cached
        # ``search_results`` path — the cache holds raw Tavily output, and re-filtering it on
        # every load keeps old caches correct without invalidating them.
        self_title = (target_meta or {}).get("title") or target_title(paper_md)
        _, self_hits = drop_self_hits(
            results, target_title_text=self_title, target_arxiv_id=ctx.arxiv_id,
        )
        self_ids = {h["arxiv_id"] for h in self_hits if h["arxiv_id"]}
        if self_ids:
            tavily_ids = [a for a in tavily_ids if a not in self_ids]
            print(f"  [4a] dropped {len(self_hits)} self-retrieval(s): "
                  f"{', '.join(sorted(self_ids))}")

        # Temporal gate, first pass — from the id string alone, before Stage 5 spends a metadata
        # call on anything. An arXiv id's YYMM is assigned at v1 submission and never changes,
        # so this is exact rather than an estimate, and it catches every leak measured on the
        # eval corpus. Deliberately *not* done with Tavily's ``end_date``: that filters on a
        # page-level crawl date which for an arXiv abs page reflects the latest version, so a
        # 2019 paper with a 2026 v4 would vanish.
        tavily_ids, later_by_id = partition_ids(tavily_ids, cutoff)
        cited_later: list[str] = []
        if cutoff.enforced:
            # Cited references get the same treatment. A paper can cite something posted after
            # it (a later preprint of a work it saw in submission), and that work still cannot
            # have anticipated it.
            cited_eligible, cited_later = partition_ids(list(reference_metadata), cutoff)
            reference_metadata = {a: reference_metadata[a] for a in cited_eligible}
        excluded_later = [
            {"arxiv_id": a, "title": "", "published": "", "source": src, "stage": "arxiv_id"}
            for a, src in [*((i, "tavily") for i in later_by_id),
                           *((i, "cited") for i in cited_later)]
        ]
        if excluded_later:
            print(f"  dropped {len(excluded_later)} candidate(s) published after "
                  f"{cutoff.date} ({len(later_by_id)} Tavily, {len(cited_later)} cited)")
        # Merge the two sources without duplicates: drop Tavily hits already cited (4b), then let
        # cited references fill the pool first (priority, capped by ``MAX_CITED_REFERENCES``) and
        # Tavily fill the remaining slots up to ``MAX_RELATED_CANDIDATES``.
        tavily_ids = [a for a in tavily_ids if a not in reference_metadata]
        # Cited references are ordered by how prominently the paper discusses them, not by the
        # References section's alphabetical-by-first-author order. Under the old cut the 15
        # cited slots went to authors A-D whether or not the paper compared against them.
        cited_ranked = rank_cited_by_prominence(
            list(reference_metadata), paper_structure, reference_metadata)
        # Tavily keeps a reserved floor. Cited work used to take up to 15 of a 20-slot pool,
        # leaving search 5 — and search is the only source that can surface work the authors
        # did not already know about, which is the whole point of retrieving anything.
        tavily_floor = min(config.MIN_TAVILY_CANDIDATES, len(tavily_ids))
        cited_kept = cited_ranked[:min(config.MAX_CITED_REFERENCES,
                                       config.MAX_RELATED_CANDIDATES - tavily_floor)]
        tavily_kept = tavily_ids[:max(0, config.MAX_RELATED_CANDIDATES - len(cited_kept))]
        print(f"  {len(cited_kept)} cited + {len(tavily_kept)} Tavily candidates "
              f"(pool capped at {config.MAX_RELATED_CANDIDATES}, "
              f"Tavily floor {config.MIN_TAVILY_CANDIDATES})")

        # Stage 5 — metadata: fetch Tavily candidates, then merge the cited references on top
        # (dict keyed by arXiv id, so the merge is naturally deduplicated).
        print(f"\n[Stage 5] fetching metadata for {len(tavily_kept)} Tavily papers")
        metadata_map = self.stage(
            ctx, "arxiv_metadata",
            lambda: {
                **{aid: reference_metadata[aid] for aid in cited_kept},
                **arxiv_client.fetch_metadata(tavily_kept),
            },
            label="Stage 5 · metadata",
        )
        print(f"  metadata for {len(metadata_map)} papers (cited + Tavily)")

        # Second self-retrieval pass, now against authoritative titles. Stage 4a's check runs on
        # Tavily's title, which is sometimes truncated or is the listing page's boilerplate; the
        # arXiv metadata title is the real one. Cheap, and it catches what the first pass can't.
        late_self = [aid for aid, meta in (metadata_map or {}).items()
                     if same_title((meta or {}).get("title", ""), self_title)]
        for aid in late_self:
            metadata_map.pop(aid, None)
            self_hits.append({"arxiv_id": aid, "title": "", "matched_on": "metadata_title"})
        if late_self:
            print(f"  dropped {len(late_self)} further self-retrieval(s) on metadata title: "
                  f"{', '.join(late_self)}")

        # Temporal gate, second pass — the guarantee. The id pre-filter cannot see a v1 whose
        # posted date disagrees with its id month, a Semantic Scholar row dated from a bare
        # year, or a reference whose id was mistyped in the bibliography. This one reads the
        # authoritative ``published`` field. Unknown dates stay eligible, by contract.
        metadata_map, later_by_date = partition_metadata(metadata_map, cutoff)
        for row in later_by_date:
            row["source"] = "cited" if row["arxiv_id"] in reference_metadata else "tavily"
        excluded_later.extend(later_by_date)
        if later_by_date:
            print(f"  dropped {len(later_by_date)} further candidate(s) on published date")

        # Stage 6 — relevance ranking. Rank the WHOLE pool, then keep the top ``TOP_K_RELATED``
        # with cited references capped at ``MAX_CITED_RATIO`` of the final set (the cap is applied
        # after ranking because that is where the final composition is decided; a pool-level cap
        # can't control it — cited baselines tend to out-rank Tavily hits and would fill every slot).
        cited_ids = set(cited_kept)
        print(f"\n[Stage 6] ranking relevance of {len(metadata_map)} papers")
        ranked = self.stage(
            ctx, "ranked_papers",
            lambda: _select_with_cited_cap(
                relevance.evaluate_relevance(
                    paper_md, metadata_map or {}, vendor=ctx.vendor("relevance"),
                    top_k=len(metadata_map) or None, target_metadata=target_meta,
                    cited_ids=cited_ids,
                ),
                cited_ids=cited_ids, top_k=config.TOP_K_RELATED, ratio=config.MAX_CITED_RATIO,
            ),
            label="Stage 6 · relevance",
        )
        n_cited = sum(1 for r in ranked if r.get("arxiv_id") in cited_ids)
        print(f"  top-{len(ranked)} papers selected "
              f"({n_cited} cited / {len(ranked) - n_cited} Tavily; "
              f"cited cap {int(config.TOP_K_RELATED * config.MAX_CITED_RATIO)})")

        ctx.data["paper_profile"] = profile
        ctx.data["arxiv_metadata"] = metadata_map
        ctx.data["ranked_papers"] = ranked
        # Cited references are a cached stage but were a local variable until now; downstream
        # consumers (the novelty pool) would otherwise re-fetch what Stage 4b already resolved.
        ctx.data["reference_metadata"] = reference_metadata
        # What retrieval refused, and why. Reported rather than silently dropped: "we found
        # overlap but it postdates you" is information for a reader even though it is not
        # evidence against the paper, and a thin pool has to be distinguishable from a paper
        # with genuinely little prior art.
        ctx.data["retrieval_cutoff"] = cutoff.to_json()
        ctx.data["retrieval_excluded"] = self.stage(
            ctx, "retrieval_excluded",
            lambda: {
                "cutoff": cutoff.to_json(),
                "self": self_hits,
                "later": excluded_later,
                "counts": {
                    "self": len(self_hits),
                    "later_by_id": sum(1 for r in excluded_later if r["stage"] == "arxiv_id"),
                    "later_by_published": sum(1 for r in excluded_later
                                              if r["stage"] == "metadata"),
                },
            },
            label="Stage 6 · excluded",
        )