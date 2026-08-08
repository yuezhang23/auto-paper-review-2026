"""Paper search, behind one interface, with a fallback that is recorded rather than silent.

Three backends, and the choice is a trade-off rather than a ranking:

====================  =========================================================================
``tavily``            **the default.** A web search over paper hosts whose hits are then cashed
                      in for authoritative metadata. This repo already pays for a Tavily key and
                      Module 3 already retrieves this way, so it costs nothing new — and it is
                      the one backend that reliably answers at all.
``semantic_scholar``  The best *paper* index: a citation graph, and top-1 on the hard acronym
                      cases where arXiv returns nothing for ``ti:"FineFilter"`` and unrelated
                      work for ``all:"SIM-RAG"``. Needs a key; **keyless it does not work.**
``arxiv``             Last resort. Indexes only arXiv and matches words, not a citation graph.
====================  =========================================================================

Keyless S2, measured on paper 585: 24 searches, 24 rate-limited, 6 outright failures, and a pool
of exactly zero candidates. The system completed cleanly and produced nothing — the failure mode
``novelty_rag/TRIALS.md`` warns about, where the run is green and the output is useless. That is
why the default is Tavily: a backend you can reach beats a better one you cannot.

Fallback follows this repo's MinerU → ``pypdf`` pattern — it takes over when the preferred backend
is unavailable, it is **not an equal**, and every run records which one it used.

**The backend is chosen once per run and held constant.** Two iterations of the loop on different
backends would not be comparable, and the paired delta between them would measure the search index
rather than the policy. :func:`describe` goes into the manifest beside every number, and
``retrieve`` puts the backend name in the search cache key, so a Tavily pool can never be served
out of an S2 run's cache.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from novelty_rag.core import s2 as s2mod

#: How many 429s in a row before we conclude the backend is unusable and switch, once, for the
#: rest of the run. One 429 is normal; three in a row with backoff is a policy, not a hiccup.
RATE_LIMIT_PATIENCE = 3

#: Accepted by ``--search-backend`` and by :class:`SearchService`'s ``prefer``.
BACKENDS = ("auto", "tavily", "s2", "arxiv")


class Backend(Protocol):
    name: str

    def search(self, query: str, *, limit: int) -> list[dict]: ...


@dataclass
class ArxivBackend:
    """arXiv's public API, normalized into S2's record shape.

    Emitting S2's shape rather than its own is what lets everything downstream —
    ``ids.canonicalize``, ``retrieve._from_record``, the resolver — stay backend-agnostic. The
    ``externalIds`` map is the load-bearing field, so it is populated with the arXiv id and, when
    arXiv reports one, the DOI.
    """

    name: str = "arxiv"
    #: arXiv asks for ~3s between calls and enforces it loosely. Being polite here costs wall
    #: clock and buys not being blocked halfway through a corpus.
    min_interval: float = 3.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _last: float = 0.0

    def _throttle(self) -> None:
        with self._lock:
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()

    def search(self, query: str, *, limit: int = 20) -> list[dict]:
        import arxiv

        text = (query or "").strip()
        if not text:
            return []
        self._throttle()
        try:
            results = list(arxiv.Client(page_size=min(limit, 100), delay_seconds=0.0,
                                        num_retries=2).results(
                arxiv.Search(query=_as_arxiv_query(text), max_results=limit,
                             sort_by=arxiv.SortCriterion.Relevance)
            ))
        except Exception:  # noqa: BLE001 - a search that fails returns nothing, never raises
            return []
        return [_arxiv_record(r) for r in results]


def _as_arxiv_query(text: str) -> str:
    """arXiv's query language chokes on punctuation; ``all:`` over bare words is what works."""
    words = [w for w in "".join(ch if ch.isalnum() or ch.isspace() else " "
                                for ch in text).split() if len(w) > 1]
    return "all:" + " ".join(words[:24]) if words else "all:" + text[:80]


def _arxiv_record(result: Any) -> dict:
    arxiv_id = str(getattr(result, "entry_id", "") or "").rsplit("/", 1)[-1]
    published = getattr(result, "published", None)
    external: dict[str, Any] = {"ArXiv": arxiv_id.split("v")[0]}
    if doi := getattr(result, "doi", None):
        external["DOI"] = doi
    return {
        "paperId": "",
        "externalIds": external,
        "title": (getattr(result, "title", "") or "").replace("\n", " ").strip(),
        "abstract": (getattr(result, "summary", "") or "").replace("\n", " ").strip(),
        "year": published.year if published else None,
        "publicationDate": published.date().isoformat() if published else "",
        "venue": (getattr(result, "journal_ref", "") or "arXiv"),
        "authors": [{"name": a.name} for a in (getattr(result, "authors", None) or [])],
    }


@dataclass
class S2Backend:
    client: s2mod.S2Client
    name: str = "semantic_scholar"

    def search(self, query: str, *, limit: int = 20) -> list[dict]:
        return self.client.search(query, limit=limit)


# ── Tavily ────────────────────────────────────────────────────────────────────────

@dataclass
class TavilyStats:
    searches: int = 0
    failures: int = 0
    urls_seen: int = 0
    ids_extracted: int = 0
    records_resolved: int = 0
    #: Batched metadata lookups that never answered. Non-zero means the pool may be thin for a
    #: reason that has nothing to do with the policy.
    lookup_failures: int = 0
    #: Records recovered through ``doi.org`` after arXiv's API refused. This is how many candidates
    #: a rate-limited arXiv would otherwise have cost the pool.
    lookup_fallbacks: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, **counts: int) -> None:
        with self._lock:
            for name, delta in counts.items():
                setattr(self, name, getattr(self, name) + delta)

    def to_dict(self) -> dict:
        return {"searches": self.searches, "failures": self.failures,
                "urls_seen": self.urls_seen, "ids_extracted": self.ids_extracted,
                "records_resolved": self.records_resolved,
                "lookup_failures": self.lookup_failures,
                "lookup_fallbacks": self.lookup_fallbacks}


TAVILY_STATS = TavilyStats()


def tavily_key() -> str:
    """The key, or ``""``. Read at call time so a test can set it without reimporting."""
    key = (os.environ.get("TAVILY_API_KEY") or "").strip()
    if key:
        return key
    # `.env` is normally loaded by `review_pipeline.infra.config`, but importing that pulls in a
    # HuggingFace tokenizer — far too much to pay just to answer "is there a key?".
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover
        return ""
    load_dotenv()
    return (os.environ.get("TAVILY_API_KEY") or "").strip()


def tavily_client() -> Any | None:
    """A ``TavilyClient``, or ``None`` when there is no key or no package."""
    key = tavily_key()
    if not key:
        return None
    try:
        from tavily import TavilyClient
    except ImportError:  # pragma: no cover
        return None
    return TavilyClient(api_key=key)


@dataclass
class TavilyBackend:
    """Tavily web search, narrowed to paper hosts, then cashed in for real metadata.

    Tavily answers "which *pages* match this text", not "which papers". So this backend is two
    steps, and the second one is not optional:

    1. Tavily ranks URLs. Its ranking is kept exactly — ``fuse()`` consumes ranks, so reordering
       here would silently change what the fusion weights are weighting.
    2. ``core.urls`` reads the identifier out of each URL and ``core.lookup`` fetches the
       authoritative record for it — free and keyless for arXiv and the ACL Anthology.

    **Tavily's own snippet is never used as an abstract.** It is a truncated page extract that
    often starts mid-sentence or in navigation chrome, and the adjudicator quotes candidate
    abstracts as evidence — so a snippet would put a mangled quote into the graph as if it were
    the paper's own words. One batched arXiv lookup per search buys the real abstract.

    ``include_domains`` is why this works at all: unrestricted, Tavily returns blog posts and
    Medium explainers that carry no identifier and resolve to nothing.
    """

    client: Any
    name: str = "tavily"
    #: Both resolve keylessly — arXiv via its own API, ACL via the Anthology's ``.bib``. OpenReview
    #: is deliberately absent: each forum id would cost *another* Tavily search to resolve
    #: (``lookup.by_openreview``), which would multiply the cost of every query in the sweep.
    include_domains: tuple[str, ...] = ("arxiv.org", "aclanthology.org")
    #: The free tier is ~1 request/second in total, and the loop runs channels concurrently.
    min_interval: float = 1.05
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _last: float = 0.0

    def _throttle(self) -> None:
        with self._lock:
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()

    def search(self, query: str, *, limit: int = 20) -> list[dict]:
        text = (query or "").strip()
        if not text:
            return []
        self._throttle()
        TAVILY_STATS.add(searches=1)
        try:
            response = self.client.search(
                query=text,
                max_results=min(max(limit, 1), 20),
                search_depth="basic",
                include_domains=list(self.include_domains),
            )
        except Exception:  # noqa: BLE001 - a search that fails returns nothing, never raises
            TAVILY_STATS.add(failures=1)
            return []
        urls = [str(item.get("url") or "") for item in (response.get("results") or [])]
        return records_for_urls(urls)


def _metadata_store():
    """Write-once cache of identifier → record, shared across queries, papers and iterations.

    Without this, an id that appears in five channels' results is five lookups, and arXiv answers
    429 long before the sweep finishes. Negatives are cached too, because "arXiv does not know this
    id" is a stable answer and retrying it every iteration is how a loop spends its budget on
    nothing — which is why every entry is the envelope ``{"record": … | None}``. The cache layer
    reuses a value only when it is truthy, so a bare ``{}`` would read back as a miss and be
    refetched forever; the envelope is always truthy and carries the negative inside it.
    """
    from novelty_rag.core.cache import ImmutableStore

    global _METADATA_STORE
    if _METADATA_STORE is None:
        _METADATA_STORE = ImmutableStore("paper_meta", shard=True)
    return _METADATA_STORE


_METADATA_STORE: Any | None = None


def records_for_urls(urls: Sequence[str]) -> list[dict]:
    """Resolve a ranked list of paper URLs into S2-shaped records, **keeping the order**.

    Rank order is the payload here as much as the records are: ``fuse()`` scores a candidate by its
    best rank per channel, so returning these sorted any other way would quietly redefine what a
    channel weight means.
    """
    from novelty_rag.core import lookup as lookup_mod
    from novelty_rag.core import urls as urls_mod

    TAVILY_STATS.add(urls_seen=len(urls))
    # One entry per identity, at its best (first) rank.
    ordered: list[Any] = []
    seen: set[tuple[str, str]] = set()
    for url in urls:
        ref = urls_mod.first(url, kinds=("arxiv", "acl", "doi"))
        if ref is None:
            continue
        key = (ref.kind, ref.value)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(ref)
    TAVILY_STATS.add(ids_extracted=len(ordered))
    if not ordered:
        return []

    store = _metadata_store()
    resolved: dict[tuple[str, str], dict] = {}
    todo: list[Any] = []
    for ref in ordered:
        envelope = store.peek(f"{ref.kind}:{ref.value}")
        if envelope is None:
            todo.append(ref)
        elif record := (envelope.get("record") or {}):
            resolved[(ref.kind, ref.value)] = record
        # A cached `{"record": None}` is a known miss: neither refetched nor returned.

    # Batch the uncached arXiv ids into one request; `id_list` takes them all at once.
    if arxiv_ids := [r.value for r in todo if r.kind == "arxiv"]:
        found, error = lookup_mod.by_arxiv_batch(arxiv_ids)
        if error:
            TAVILY_STATS.add(lookup_failures=1)
        for bare in arxiv_ids:
            record = found.get(bare)
            if record is None and error:
                # arXiv's API never answered. Its DataCite DOI reaches the same metadata through a
                # far more generous door, so try that before writing anything off.
                record = lookup_mod.by_arxiv_via_doi(bare)
                if record:
                    TAVILY_STATS.add(lookup_fallbacks=1)
            if record:
                resolved[("arxiv", bare)] = record
            # Cache only a real answer or a real absence. A failed request is evidence about
            # nothing, and this store is write-once — one 429 would make the miss permanent.
            if record or not error:
                store.get_or_fetch(f"arxiv:{bare}", lambda record=record: {"record": record})
    for ref in todo:
        if ref.kind == "arxiv":
            continue
        fetch = lookup_mod.by_acl if ref.kind == "acl" else lookup_mod.by_doi
        envelope = store.get_or_fetch(
            f"{ref.kind}:{ref.value}", lambda ref=ref, fetch=fetch: {"record": fetch(ref.value)}
        )
        if record := (envelope.get("record") or {}):
            resolved[(ref.kind, ref.value)] = record

    out = [resolved[(r.kind, r.value)] for r in ordered if (r.kind, r.value) in resolved]
    TAVILY_STATS.add(records_resolved=len(out))
    return out




class SearchService:
    """The one search entry point. Picks a backend, records it, and never switches twice.

    Switching mid-run is allowed exactly once, on sustained rate limiting, because the
    alternative measured out as a pool of zero. The switch is counted and reported; a run that
    switched is flagged in its own manifest rather than quietly averaged with runs that did not.
    """

    def __init__(self, *, prefer: str = "", client: s2mod.S2Client | None = None,
                 tavily: Any | None = None) -> None:
        self.client = client or s2mod.S2Client()
        self._s2 = S2Backend(self.client)
        self._arxiv = ArxivBackend()
        self._tavily: TavilyBackend | None = None
        self._consecutive_rate_limits = 0
        self.switched_at: int | None = None
        self.n_searches = 0

        # An explicit argument wins; otherwise the environment; otherwise `auto`. The env var is
        # what lets a whole sweep be pinned to one backend without touching a command line.
        prefer = (prefer or os.environ.get("NOVELTY_SEARCH_BACKEND") or "auto").strip().lower()
        if prefer not in BACKENDS:
            raise ValueError(f"unknown search backend {prefer!r}; expected one of {BACKENDS}")

        if prefer == "arxiv":
            self.backend: Backend = self._arxiv
            self.reason = "requested"
        elif prefer == "s2":
            self.backend = self._s2
            self.reason = "requested" if not s2mod.api_key() else "requested_with_key"
        elif prefer == "tavily":
            if (built := self._build_tavily(tavily)) is not None:
                self.backend, self.reason = built, "requested"
            else:
                # Asked for by name and unavailable: say so loudly, then degrade rather than end
                # the run — same contract as the rest of this module.
                self.backend = self._arxiv
                self.reason = "tavily_requested_but_no_key"
                print("    search: Tavily requested but TAVILY_API_KEY is unset; "
                      "falling back to arXiv for the rest of this run.")
        elif (built := self._build_tavily(tavily)) is not None:
            # `auto`, and this is the default path: Tavily is the backend we can actually reach.
            self.backend, self.reason = built, "auto_tavily"
        elif s2mod.api_key():
            self.backend = self._s2
            self.reason = "auto_s2_api_key"
        else:
            # No Tavily key and no S2 key. Start on S2 anyway — it sometimes works, and when it
            # does the pool is much better; the switch below catches the case where it does not.
            self.backend = self._s2
            self.reason = "keyless_trial"

    def _build_tavily(self, client: Any | None) -> TavilyBackend | None:
        client = client or tavily_client()
        if client is None:
            return None
        self._tavily = TavilyBackend(client)
        return self._tavily

    def search(self, query: str, *, limit: int = 20) -> list[dict]:
        self.n_searches += 1
        before = s2mod.STATS.rate_limited
        hits = self.backend.search(query, limit=limit)

        if self.backend is self._s2 and not s2mod.api_key():
            if s2mod.STATS.rate_limited > before and not hits:
                self._consecutive_rate_limits += 1
                if self._consecutive_rate_limits >= RATE_LIMIT_PATIENCE:
                    self.backend = self._arxiv
                    self.switched_at = self.n_searches
                    self.reason = "s2_rate_limited_without_key"
                    print(f"    search: Semantic Scholar rate-limited {RATE_LIMIT_PATIENCE}× "
                          f"without a key; falling back to arXiv for the rest of this run. "
                          f"Set SEMANTIC_SCHOLAR_API_KEY (free) for a much better pool.")
                    return self.backend.search(query, limit=limit)
            elif hits:
                self._consecutive_rate_limits = 0
        return hits

    def describe(self) -> dict:
        out = {
            "backend": self.backend.name,
            "reason": self.reason,
            "switched_at_search": self.switched_at,
            "n_searches": self.n_searches,
            "s2": s2mod.describe() | s2mod.STATS.to_dict(),
            "comparable_to": (
                f"other runs on the {self.backend.name!r} backend ONLY — the three backends index "
                "different corpora, so their pools are not interchangeable"
            ),
        }
        if self.backend is self._tavily and self._tavily is not None:
            out["tavily"] = TAVILY_STATS.to_dict() | {
                "include_domains": list(self._tavily.include_domains),
            }
        return out
