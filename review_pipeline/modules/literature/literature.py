"""
Module 3 — Literature Search.

Search, retrieve, and rank related papers. Owns four cached stages:
  * ``queries``         — arXiv query generation
  * ``search_results``  — Tavily search over arXiv
  * ``arxiv_metadata``  — metadata fetch for the extracted arXiv IDs
  * ``ranked_papers``   — relevance ranking, top-K

Outputs written to ``ctx.data``: ``ranked_papers`` and ``arxiv_metadata``
(the latter is consumed by Module 4 when building summaries).

Stage 3 grounds its queries on the **query-relevant sections** of Module 2's ``paper_structure``
(via ``sections.build_query_context``) rather than the full ``paper_md`` — the reference list and
appendices carry no signal for "find related work" and just bloat the context. Relevance ranking
(Stage 6) still uses the full ``paper_md``.

The query-generation (Stage 3) and Tavily-search (Stage 4) logic lives directly
in this file — they are used by no other module. Metadata fetch (Stage 5,
``arxiv_client``) and relevance ranking (Stage 6, ``relevance``) stay in
``modules/shared/`` because they are shared with Module 4's summarizer.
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
from review_pipeline.modules.sections import build_query_context, select_query_sections
from review_pipeline.infra import config
from review_pipeline.infra.clients import LLMVendor
from review_pipeline.infra.tools import QUERY_TOOL as _QUERY_TOOL
from review_pipeline.modules.shared.utils import call_tool_json
from review_pipeline.modules.base import PipelineContext, PipelineModule

logger = logging.getLogger(__name__)


# ── Stage 3 — arXiv query generation (was stages/query_gen.py) ───────────────
_QUERY_SYSTEM_PREAMBLE = """\
You are an expert academic paper analyst helping to ground a paper review in prior work.
You will be given the key sections of a research paper (abstract, introduction, related work,
method, experiments — the reference list and appendices are omitted).
Your task: analyze the paper and generate arXiv search queries to find the most relevant related work.
"""

def generate_search_queries(
    paper_context: str,
    venue: str = "ICLR",
    num_queries: int = 12,
    vendor: LLMVendor | None = None,
    extra_context: str | None = None,
) -> list[str]:
    """Analyze the paper's key sections and return a flat list of arXiv search queries.

    Produces four tiers: methodology queries (the paper's core approach — the
    priority bucket), benchmark/baseline queries, same-problem queries, and
    related-technique queries.

    ``paper_context`` is the query-relevant section text (see
    ``sections.build_query_context``), not the full paper — the reference list and
    appendices are dropped upstream to focus the queries and save context.

    ``extra_context`` (optional) is prepended to the user message to focus the
    generated queries — e.g. the target paper's fetched metadata (title /
    categories / abstract), which grounds the queries in the paper's real topic
    even when the OCR'd markdown is noisy.
    """
    per_bucket = max(3, num_queries // 3)
    vendor = vendor or LLMVendor.for_stage("query")

    hint = f"{extra_context.strip()}\n\n" if extra_context else ""
    user_message = (
        f"{hint}"
        f"The paper above is intended for submission to top machine learning venues.\n"
        f"First, identify the paper's CORE METHODOLOGY — the specific mechanism, "
        f"algorithm, architecture, objective, or training strategy it introduces. Then "
        f"generate {per_bucket} search queries per category (method_queries, "
        f"benchmark_queries, problem_queries, technique_queries). Prioritize "
        f"method_queries: they should name the concrete technique(s) so we retrieve the "
        f"papers most relevant to this paper's approach. Each query should be a concise "
        f"phrase suitable for searching arXiv. Avoid overly generic terms."
    )

    tool_input = call_tool_json(
        vendor, _QUERY_TOOL, _QUERY_SYSTEM_PREAMBLE + "\n\n" + paper_context,
        user_message, max_tokens=2048,
    )
    return (
        tool_input.get("method_queries", [])
        + tool_input.get("benchmark_queries", [])
        + tool_input.get("problem_queries", [])
        + tool_input.get("technique_queries", [])
    )

def _build_metadata_context(meta: dict | None) -> str | None:
    """Render fetched target metadata into a compact grounding block for query
    generation / relevance ranking. Returns ``None`` when no metadata is available.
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


# ── Stage 4 — Tavily search + arXiv ID extraction (was stages/search.py) ─────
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
    """Run each query against Tavily in parallel and return deduplicated results.

    max_workers controls concurrency; defaults to config.TAVILY_SEARCH_WORKERS.
    A shared semaphore ensures we don't exceed Tavily's rate limit.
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

    return results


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


class LiteratureSearchModule(PipelineModule):
    name = "Module 3 · Literature Search"

    def run(self, ctx: PipelineContext) -> None:
        paper_md = ctx.data["paper_md"]
        target_meta = ctx.data.get("paper_metadata")
        meta_context = _build_metadata_context(target_meta)
        if meta_context:
            print("  grounding search on fetched target metadata")

        # Focus query generation on the query-relevant sections (Module 2's paper_structure):
        # drop the reference list + appendices, which carry no signal for finding related work.
        paper_structure = ctx.data.get("paper_structure")
        query_context = build_query_context(paper_structure, fallback_md=paper_md)
        kept, dropped = select_query_sections(paper_structure)
        if kept:
            print(
                f"  query context: {len(kept)} section(s) kept"
                + (f", dropped {dropped}" if dropped else "")
            )
        else:
            print("  query context: no paper_structure — using full paper text")

        # Stage 3 — queries
        self._banner("generating arXiv search queries")
        queries = self.stage(
            ctx, "queries",
            lambda: generate_search_queries(
                query_context, venue=ctx.venue, vendor=ctx.vendor("query"),
                extra_context=meta_context,
            ),
            label="Stage 3 · queries",
        )
        print(f"  {len(queries)} queries (e.g. {queries[0] if queries else ''!r})")

        # Stage 4 — Tavily search → arXiv IDs (retry once if nothing extracted)
        print("\n[Stage 4] searching arXiv via Tavily")
        results = self.stage(
            ctx, "search_results",
            lambda: run_searches(queries or [], client=ctx.clients.tavily),
            label="Stage 4 · search",
        )
        arxiv_ids = extract_arxiv_ids(results)
        if not arxiv_ids:
            print("  No arXiv IDs extracted — re-running search once.")
            results = run_searches(queries, client=ctx.clients.tavily)
            ctx.cache.save("search_results", results)
            arxiv_ids = extract_arxiv_ids(results)
        print(f"  {len(arxiv_ids)} arXiv IDs (e.g. {arxiv_ids[0] if arxiv_ids else ''!r})")

        # Stage 5 — metadata
        print(f"\n[Stage 5] fetching metadata for {len(arxiv_ids)} papers")
        metadata_map = self.stage(
            ctx, "arxiv_metadata",
            lambda: arxiv_client.fetch_metadata(arxiv_ids or []),
            label="Stage 5 · metadata",
        )
        print(f"  metadata for {len(metadata_map)} papers")

        # Stage 6 — relevance ranking, top-K
        print(f"\n[Stage 6] ranking relevance of {len(metadata_map)} papers")
        ranked = self.stage(
            ctx, "ranked_papers",
            lambda: relevance.evaluate_relevance(
                paper_md, metadata_map or {}, vendor=ctx.vendor("relevance"),
                top_k=config.TOP_K_PAPERS, target_metadata=target_meta,
            ),
            label="Stage 6 · relevance",
        )
        print(f"  top-{len(ranked)} papers selected")

        ctx.data["arxiv_metadata"] = metadata_map
        ctx.data["ranked_papers"] = ranked
