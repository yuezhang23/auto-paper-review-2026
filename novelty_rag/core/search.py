"""Paper search, behind one interface, with a fallback that is recorded rather than silent.

Semantic Scholar is the good backend and the one the resolver needs: probed against the real
golds it returns the correct paper as top-1 for the hard acronym cases, where arXiv's own search
returns nothing for ``ti:"FineFilter"`` and unrelated work for ``all:"SIM-RAG"``.

But **keyless S2 does not work at all** for this workload. Measured on paper 585: 24 searches,
24 rate-limited, 6 outright failures, and a retrieved pool of exactly zero candidates. The system
completed cleanly and produced nothing — the failure mode ``experiments/TRIALS.md`` warns about,
where a run is green and the output is useless.

So there is a fallback, following the same pattern as this repo's MinerU → ``pypdf`` path: it
takes over when the good backend is unavailable, it is **not an equal**, and every run records
which one it used. arXiv search is genuinely weaker here — it indexes only arXiv, and it matches
on words rather than on a citation graph — but a weak pool is a measurable baseline and an empty
one is nothing.

**The backend is chosen once per run and held constant.** Two iterations of the loop that used
different backends would not be comparable, and the paired delta between them would be measuring
the search index rather than the policy. :func:`describe` goes into the manifest beside every
number, so a keyless run is visibly not comparable to a keyed one.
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


class SearchService:
    """The one search entry point. Picks a backend, records it, and never switches twice.

    Switching mid-run is allowed exactly once, on sustained rate limiting, because the
    alternative measured out as a pool of zero. The switch is counted and reported; a run that
    switched is flagged in its own manifest rather than quietly averaged with runs that did not.
    """

    def __init__(self, *, prefer: str = "auto", client: s2mod.S2Client | None = None) -> None:
        self.client = client or s2mod.S2Client()
        self._s2 = S2Backend(self.client)
        self._arxiv = ArxivBackend()
        self._consecutive_rate_limits = 0
        self.switched_at: int | None = None
        self.n_searches = 0

        if prefer == "arxiv":
            self.backend: Backend = self._arxiv
            self.reason = "requested"
        elif prefer == "s2" or s2mod.api_key():
            self.backend = self._s2
            self.reason = "api_key" if s2mod.api_key() else "requested"
        else:
            # Keyless: start on S2 anyway. It sometimes works, and when it does the pool is much
            # better; the switch below catches the case where it does not.
            self.backend = self._s2
            self.reason = "keyless_trial"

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
        return {
            "backend": self.backend.name,
            "reason": self.reason,
            "switched_at_search": self.switched_at,
            "n_searches": self.n_searches,
            "s2": s2mod.describe() | s2mod.STATS.to_dict(),
            "comparable_to": (
                "keyed Semantic Scholar runs" if self.backend is self._s2 and s2mod.api_key()
                else "other runs on this same backend ONLY — a fallback pool is not comparable "
                     "to a Semantic Scholar pool"
            ),
        }
