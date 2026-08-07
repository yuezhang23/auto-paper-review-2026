"""Semantic Scholar: the one place this package talks to the paper graph.

Lives in ``core/`` rather than in either half because both need it and neither may import the
other. ``bench/resolve.py`` turns a reviewer's ``"FineFilter"`` into a canonical paper with it;
``system/retrieve.py`` searches with it. A second implementation would disagree with the first
about what a "hit" is, and the benchmark would then be measuring the disagreement.

**Why S2 and not arXiv search.** Probed against the real golds: ``ti:"FineFilter"`` returns
nothing from arXiv, ``all:"SIM-RAG"`` returns unrelated papers, and many reviewer-named works are
non-arXiv venue papers with no arXiv record at all. S2 returns the correct paper as top-1 for
those cases. arXiv remains the *fallback* here, not an equal — see :meth:`S2Client.search`.

**The key is a throughput constraint, not an accuracy one.** ``SEMANTIC_SCHOLAR_API_KEY`` is
free. Without it S2 still answers, but every quick keyless probe returned HTTP 429, so a keyless
run is slow and lossy rather than wrong. :func:`describe` reports which mode a run used and the
run manifest carries it, because a resolution rate measured keyless is not comparable to one
measured with a key.

Nothing here caches. Callers wrap these methods in :class:`novelty_rag.core.cache.ImmutableStore`,
because *which* facts are immutable is the caller's judgement: a node is, a search ranking is
only within one run's policy.
"""
from __future__ import annotations

import os
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Sequence

import requests

#: What we ask S2 for. Every field here is read by something; ``externalIds`` is the load-bearing
#: one, since :func:`novelty_rag.core.ids.ids_from_external` needs the *whole* map to learn that a
#: preprint and its journal version are one work.
PAPER_FIELDS: tuple[str, ...] = (
    "paperId", "externalIds", "title", "abstract", "year", "publicationDate",
    "venue", "authors.name", "citationCount",
)

_BASE = "https://api.semanticscholar.org/graph/v1"

#: Keyless S2 tolerates roughly one request per second before 429-ing. With a key the documented
#: allowance is far higher, but we stay polite: the loop's cost is dominated by LLM calls, and a
#: throttled resolver that finishes beats a fast one that gets banned mid-corpus.
_MIN_INTERVAL_KEYLESS = 1.1
_MIN_INTERVAL_KEYED = 0.12

#: 429 and the 5xx family are transient; 404 is an answer. Retrying a 404 would turn "this paper
#: is not in S2" — a real, common, reportable outcome — into a timeout.
_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


@dataclass
class S2Stats:
    """Counts for the run manifest. A degraded run must be visibly degraded."""

    requests: int = 0
    retries: int = 0
    rate_limited: int = 0
    failures: int = 0
    not_found: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def note(self, what: str, n: int = 1) -> None:
        with self._lock:
            setattr(self, what, getattr(self, what) + n)

    def to_dict(self) -> dict:
        return {
            "requests": self.requests,
            "retries": self.retries,
            "rate_limited": self.rate_limited,
            "failures": self.failures,
            "not_found": self.not_found,
        }


STATS = S2Stats()


def api_key() -> str:
    """The key, or ``""``. Read at call time so a test can set it without reimporting."""
    return (os.environ.get("SEMANTIC_SCHOLAR_API_KEY") or "").strip()


def describe() -> dict:
    """How this run reached S2. Goes into the manifest beside every resolution rate."""
    keyed = bool(api_key())
    return {
        "keyed": keyed,
        "mode": "api_key" if keyed else "keyless",
        "min_interval_s": _MIN_INTERVAL_KEYED if keyed else _MIN_INTERVAL_KEYLESS,
        "note": "" if keyed else (
            "no SEMANTIC_SCHOLAR_API_KEY: expect 429s and a lower resolution rate; "
            "rates from this run are not comparable to a keyed run"
        ),
    }


class S2Client:
    """A rate-limited, retrying Semantic Scholar client. Stateless apart from its throttle."""

    def __init__(self, *, timeout: float = 30.0, max_retries: int = 4,
                 stats: S2Stats | None = None) -> None:
        self.timeout = timeout
        self.max_retries = max_retries
        self.stats = stats or STATS
        self._session = requests.Session()
        self._lock = threading.Lock()
        self._last_request = 0.0

    # ── transport ─────────────────────────────────────────────────────────────────
    def _throttle(self) -> None:
        interval = _MIN_INTERVAL_KEYED if api_key() else _MIN_INTERVAL_KEYLESS
        with self._lock:
            wait = interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            self._last_request = time.monotonic()

    def _request(self, method: str, url: str, **kwargs) -> Any | None:
        """One S2 call. ``None`` means "asked and got no usable answer" — never an exception.

        A resolver that crashes on the 200th of 300 papers loses the 199 it already paid for.
        Every failure is counted instead, and ``bench/resolve.py`` records it as an
        ``UNRESOLVED_REASONS`` value so the audit file shows *why* a name did not resolve.
        """
        headers = {"User-Agent": "novelty_rag/1.0 (research benchmark)"}
        if key := api_key():
            headers["x-api-key"] = key

        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            self.stats.note("requests")
            try:
                resp = self._session.request(
                    method, url, headers=headers, timeout=self.timeout, **kwargs
                )
            except requests.RequestException:
                self.stats.note("retries")
                time.sleep(min(2.0 ** attempt, 30.0))
                continue

            if resp.status_code == 404:
                self.stats.note("not_found")
                return None
            if resp.status_code in _RETRY_STATUS:
                if resp.status_code == 429:
                    self.stats.note("rate_limited")
                self.stats.note("retries")
                if attempt < self.max_retries:
                    # Exponential, capped. Keyless 429s clear in seconds, not minutes.
                    time.sleep(min(2.0 ** attempt, 30.0))
                continue
            if not resp.ok:
                self.stats.note("failures")
                return None
            try:
                return resp.json()
            except ValueError:
                self.stats.note("failures")
                return None

        self.stats.note("failures")
        return None

    # ── the two calls we actually make ────────────────────────────────────────────
    def search(self, query: str, *, limit: int = 10,
               fields: Sequence[str] = PAPER_FIELDS) -> list[dict]:
        """Relevance-ranked search. ``[]`` on any failure, never an exception.

        The query is sent as-is. Reviewer-written names are short and often acronyms, and S2's
        own ranking handles that better than anything we would layer on top — but *only* the
        caller may decide a hit is the right paper. This returns candidates; the confirming step
        lives in ``bench/resolve.py`` and uses ``shared/baselines.matches_name`` and
        ``shared/titlematch.same_title`` as verifiers.
        """
        query = (query or "").strip()
        if not query:
            return []
        url = f"{_BASE}/paper/search?" + urllib.parse.urlencode({
            "query": query,
            "limit": max(1, min(int(limit), 100)),
            "fields": ",".join(fields),
        })
        payload = self._request("GET", url)
        data = (payload or {}).get("data") or []
        return [p for p in data if isinstance(p, dict)]

    def batch(self, ids: Sequence[str], *,
              fields: Sequence[str] = PAPER_FIELDS) -> dict[str, dict]:
        """Look up known ids (``ARXIV:2502.11811``, ``DOI:…``, ``CorpusId:…``, or a paperId sha).

        Returns ``{requested_id: record}``, omitting ids S2 does not know. S2 answers a batch
        positionally with ``null`` for misses, so the zip below is what maps an answer back to
        the id that asked for it — and dropping the nulls here is what makes a miss a missing
        key rather than a ``None`` some caller has to remember to check.
        """
        wanted = [i for i in dict.fromkeys(ids) if i]
        if not wanted:
            return {}
        out: dict[str, dict] = {}
        for start in range(0, len(wanted), 100):  # S2 caps a batch at 500; 100 keeps URLs sane
            chunk = wanted[start:start + 100]
            payload = self._request(
                "POST",
                f"{_BASE}/paper/batch?fields={','.join(fields)}",
                json={"ids": chunk},
            )
            if not isinstance(payload, list):
                continue
            for requested, record in zip(chunk, payload):
                if isinstance(record, dict) and record:
                    out[requested] = record
        return out


def published_date(record: dict) -> str:
    """An ISO date for a record, degrading to ``YYYY-01-01`` and then to ``""``.

    ``publicationDate`` is absent on a large minority of S2 records while ``year`` is almost
    always present. Synthesizing January 1st is safe *in this package's one use*: temporal
    gating asks whether a work predates a submission, and ``cutoff`` treats an unknown date as
    eligible, so the coarser date can only ever make the gate stricter — never admit something
    it should have excluded.
    """
    if date := str(record.get("publicationDate") or "").strip():
        return date
    year = record.get("year")
    return f"{int(year):04d}-01-01" if isinstance(year, int) and year > 1900 else ""
