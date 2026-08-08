"""Turn a known identifier into paper metadata, without needing a Semantic Scholar key.

``core/search.py`` answers "what papers are about this?" and needs S2 to be any good.
This module answers a much easier question — "what paper is *this id*?" — and it turns out every
identifier kind that actually appears in these reviews has a free, keyless, authoritative
resolver:

===============  ==========================================================================
``arxiv``        the ``arxiv`` library's ``id_list`` lookup (already a dependency)
``doi``          ``doi.org`` content negotiation, ``Accept: application/citeproc+json``
``acl``          ``aclanthology.org/<id>.bib``
``corpus``       Semantic Scholar — the one that does need a key
``openreview``   a Tavily search restricted to openreview.net, accepted only when the hit URL
                 carries the exact forum id. Their own API answers 403 to us — see below.
===============  ==========================================================================

All four working paths were probed live before this module was written. That matters because the
whole reason it exists is that keyless S2 returns nothing: measured, a batch of four known ids
came back 4 requests / 4 rate-limited / 0 answers. An id extracted from a reviewer's link is
useless if the only way to cash it in is the one service we cannot reach.

Every record comes back in **S2's shape** — ``paperId``, ``externalIds``, ``title``, ``abstract``,
``year``, ``publicationDate``, ``venue`` — so `ids.canonicalize`, `retrieve._from_record` and the
resolver stay backend-agnostic. Nothing here caches; callers wrap it in an ``ImmutableStore``.
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Sequence

USER_AGENT = "novelty_rag/1.0 (research benchmark)"

#: Politeness. Crossref and the ACL Anthology are free and unmetered; being rude to them is how
#: that stops being true.
MIN_INTERVAL = 0.35
TIMEOUT = 25.0


@dataclass
class LookupStats:
    attempts: int = 0
    hits: int = 0
    misses: int = 0
    failures: int = 0
    by_kind: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def note(self, what: str, kind: str = "") -> None:
        with self._lock:
            setattr(self, what, getattr(self, what) + 1)
            if what == "hits" and kind:
                self.by_kind[kind] = self.by_kind.get(kind, 0) + 1

    def to_dict(self) -> dict:
        return {"attempts": self.attempts, "hits": self.hits, "misses": self.misses,
                "failures": self.failures, "by_kind": dict(sorted(self.by_kind.items()))}


STATS = LookupStats()
_LOCK = threading.Lock()
_LAST = 0.0


def _throttle() -> None:
    global _LAST
    with _LOCK:
        wait = MIN_INTERVAL - (time.monotonic() - _LAST)
        if wait > 0:
            time.sleep(wait)
        _LAST = time.monotonic()


def _get(url: str, accept: str = "") -> bytes | None:
    _throttle()
    headers = {"User-Agent": USER_AGENT}
    if accept:
        headers["Accept"] = accept
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers=headers), timeout=TIMEOUT
        ) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        # 404 is an answer — "we do not have this" — and must not be retried into a timeout.
        STATS.note("misses" if exc.code == 404 else "failures")
        return None
    except Exception:  # noqa: BLE001 - a lookup that fails returns nothing, never raises
        STATS.note("failures")
        return None


# ── one resolver per identifier kind ──────────────────────────────────────────────

#: arXiv's API asks for ~3s between requests and answers 429 to everything for a while once you
#: ignore that. Measured the hard way: with ``delay_seconds=0.0`` and three worker threads, a
#: single-id lookup was still being refused minutes later — and because a batch is one request,
#: each 429 silently cost *every* candidate in it. This is the politeness that keeps the pool full.
ARXIV_MIN_INTERVAL = 3.0
_ARXIV_LOCK = threading.Lock()
_ARXIV_LAST = 0.0


def _throttle_arxiv() -> None:
    global _ARXIV_LAST
    with _ARXIV_LOCK:
        wait = ARXIV_MIN_INTERVAL - (time.monotonic() - _ARXIV_LAST)
        if wait > 0:
            time.sleep(wait)
        _ARXIV_LAST = time.monotonic()


def by_arxiv(arxiv_ids: Sequence[str]) -> dict[str, dict]:
    """``{id: record}`` from arXiv itself. Free, keyless, and authoritative about arXiv."""
    return by_arxiv_batch(arxiv_ids)[0]


def by_arxiv_batch(arxiv_ids: Sequence[str]) -> tuple[dict[str, dict], str]:
    """Like :func:`by_arxiv`, but says *why* an id is absent: ``(records, error)``.

    The distinction is not pedantry. A batch is one HTTP request, so one 429 returns nothing for
    every id in it — and a caller that cannot tell "arXiv has never heard of this id" from "arXiv
    would not talk to us just then" will cache the transient failure as a permanent fact. That
    happened: a poisoned run wrote 47 known-good papers into the metadata cache as misses, where
    no later run would ever retry them. ``error`` is ``""`` only when the request actually
    answered.
    """
    wanted = [i for i in dict.fromkeys(arxiv_ids) if i]
    if not wanted:
        return {}, ""
    try:
        import arxiv
    except ImportError:  # pragma: no cover
        return {}, "arxiv package not installed"
    STATS.attempts += len(wanted)
    _throttle_arxiv()
    try:
        results = list(arxiv.Client(page_size=min(len(wanted), 50),
                                    delay_seconds=ARXIV_MIN_INTERVAL,
                                    num_retries=3).results(arxiv.Search(id_list=list(wanted))))
    except Exception as exc:  # noqa: BLE001
        STATS.note("failures")
        return {}, f"{type(exc).__name__}: {exc}"[:200]

    out: dict[str, dict] = {}
    for result in results:
        raw = str(getattr(result, "entry_id", "") or "").rsplit("/", 1)[-1]
        bare = re.sub(r"v\d+$", "", raw)
        published = getattr(result, "published", None)
        external: dict[str, Any] = {"ArXiv": bare}
        if doi := getattr(result, "doi", None):
            external["DOI"] = doi
        out[bare] = {
            "paperId": "",
            "externalIds": external,
            "title": (getattr(result, "title", "") or "").replace("\n", " ").strip(),
            "abstract": (getattr(result, "summary", "") or "").replace("\n", " ").strip(),
            "year": published.year if published else None,
            "publicationDate": published.date().isoformat() if published else "",
            "venue": getattr(result, "journal_ref", "") or "arXiv",
        }
        STATS.note("hits", "arxiv")
    for missing in set(wanted) - set(out):
        STATS.note("misses")
        _ = missing
    return out, ""


#: Every arXiv submission from 2022 on carries a DataCite DOI of exactly this shape. It is minted
#: by arXiv itself, so it is the *same* authority — just reached through a different door.
ARXIV_DOI_PREFIX = "10.48550/arXiv."


def by_arxiv_via_doi(arxiv_id: str) -> dict | None:
    """One arXiv id, resolved through ``doi.org`` instead of arXiv's own API.

    This exists because arXiv's API is the single most rate-limited dependency in the package —
    once it starts answering 429 it keeps doing so for a long while, and because a batch is one
    request, that empties the whole candidate pool. Measured mid-run: 6 of 6 batched lookups
    failed, while this path answered every one of them with a full abstract.

    Not a downgrade. The record is arXiv's own metadata either way; ``doi.org`` content negotiation
    is simply a far more generous front door. Old-style ids (``cs.CL/0123456``) predate the DOI
    programme and return ``None`` here — for those, arXiv's API is the only authority.
    """
    bare = re.sub(r"v\d+$", "", (arxiv_id or "").strip())
    if not bare or "/" in bare:
        return None
    record = by_doi(f"{ARXIV_DOI_PREFIX}{bare}")
    if not record:
        return None
    # Present it as the arXiv paper it is, so `canonicalize` picks the arXiv identity and this
    # record dedupes against one fetched the other way.
    record.setdefault("externalIds", {})["ArXiv"] = bare
    return record


def by_doi(doi: str) -> dict | None:
    """One DOI, via ``doi.org`` content negotiation. Works for Crossref *and* DataCite."""
    if not doi:
        return None
    STATS.attempts += 1
    body = _get(f"https://doi.org/{doi}", accept="application/citeproc+json")
    if not body:
        return None
    try:
        payload = json.loads(body)
    except ValueError:
        STATS.note("failures")
        return None

    title = payload.get("title")
    if isinstance(title, list):
        title = title[0] if title else ""
    parts = ((payload.get("issued") or {}).get("date-parts") or [[]])[0]
    year = parts[0] if parts else None
    date = "-".join(f"{p:02d}" if i else f"{p:04d}" for i, p in enumerate(parts[:3])) \
        if parts else ""

    external: dict[str, Any] = {"DOI": doi}
    # DataCite mints arXiv DOIs as 10.48550/arXiv.<id>; recovering the arXiv id here is what lets
    # the alias index merge the DOI'd record with a preprint found by another channel.
    if arxiv_tail := re.match(r"^10\.48550/arxiv\.(.+)$", doi, re.IGNORECASE):
        external["ArXiv"] = arxiv_tail.group(1)

    STATS.note("hits", "doi")
    return {
        "paperId": "",
        "externalIds": external,
        "title": str(title or "").replace("\n", " ").strip(),
        "abstract": str(payload.get("abstract") or "").replace("\n", " ").strip(),
        "year": year,
        "publicationDate": date,
        "venue": str(payload.get("container-title")
                     or payload.get("publisher") or "").strip(),
    }


_BIB_FIELD = re.compile(r'^\s*(\w+)\s*=\s*[{"](.*?)[}"],?\s*$', re.MULTILINE | re.DOTALL)


def by_acl(acl_id: str) -> dict | None:
    """One ACL Anthology id, from its public ``.bib``."""
    if not acl_id:
        return None
    STATS.attempts += 1
    body = _get(f"https://aclanthology.org/{acl_id}.bib")
    if not body:
        return None
    fields = {k.lower(): v.strip() for k, v in _BIB_FIELD.findall(body.decode("utf-8", "replace"))}
    title = re.sub(r"[{}]", "", fields.get("title", "")).replace("\n", " ").strip()
    if not title:
        STATS.note("misses")
        return None
    external: dict[str, Any] = {"ACL": acl_id}
    if doi := fields.get("doi"):
        external["DOI"] = doi
    year = fields.get("year", "")
    STATS.note("hits", "acl")
    return {
        "paperId": "",
        "externalIds": external,
        "title": title,
        "abstract": re.sub(r"[{}]", "", fields.get("abstract", "")).replace("\n", " ").strip(),
        "year": int(year) if year.isdigit() else None,
        "publicationDate": f"{year}-01-01" if year.isdigit() else "",
        "venue": re.sub(r"[{}]", "", fields.get("booktitle", fields.get("journal", ""))).strip(),
    }


def by_corpus_id(corpus_id: str, client=None) -> dict | None:
    """A Semantic Scholar corpus id. The one kind with no keyless path."""
    if not corpus_id:
        return None
    from novelty_rag.core import s2 as s2mod

    STATS.attempts += 1
    key = f"CorpusId:{corpus_id}"
    record = (client or s2mod.S2Client()).batch([key]).get(key)
    STATS.note("hits" if record else "misses", "corpus")
    return record


# ── OpenReview, the awkward one ───────────────────────────────────────────────────
#
# Reviewers link OpenReview constantly and those links are good identities, so this is worth
# doing properly. It is just not doable the obvious way: `api.openreview.net` and
# `api2.openreview.net` both answer `ChallengeRequiredError` 403 to us, authenticated or not, and
# the forum page itself serves a "Verifying your browser" interstitial. Probed all of it.
#
# So the title comes from a web search restricted to openreview.net, and — this is the part that
# makes it safe — a hit only counts when its **URL carries the exact forum id**. That is not a
# fuzzy match, it is the identifier itself, so search is doing discovery and the id is doing
# verification. The same division of labour as the rest of the resolver: search finds the
# candidate, an exact check confirms it.

_OR_URL_ID = r"[?&]id={fid}(?:[&#]|$)"
_OR_TITLE_NOISE = re.compile(
    r"^\s*(?:revision history for|revisions?\s*[:|-]?)\s*|\s*\|\s*openreview.*$", re.IGNORECASE)


def _clean_openreview_title(title: str) -> str:
    text = _OR_TITLE_NOISE.sub("", str(title or "")).strip()
    text = re.sub(r"\s*(?:\.{3}|…)\s*$", "", text).strip(" -–—:")
    # Several hits come from the PDF route and are shouted; title-casing an all-caps title back is
    # lossy, so leave it — `titlematch` normalizes case anyway and the raw form stays auditable.
    return text


def by_openreview(forum_id: str, *, tavily=None, max_results: int = 8) -> dict | None:
    """One OpenReview forum id → a record, via an id-verified web search.

    Returns ``None`` rather than a guess when no hit carries the exact id. The title alone is a
    useful answer: the caller feeds it to the ordinary title-search path to recover a real
    canonical identity, and falls back to the OpenReview identity if that finds nothing.
    """
    if not forum_id:
        return None
    STATS.attempts += 1
    try:
        if tavily is None:
            import os

            from tavily import TavilyClient

            key = os.environ.get("TAVILY_API_KEY")
            if not key:
                STATS.note("failures")
                return None
            tavily = TavilyClient(api_key=key)
        response = tavily.search(query=f"openreview {forum_id}", max_results=max_results,
                                 include_domains=["openreview.net"])
    except Exception:  # noqa: BLE001
        STATS.note("failures")
        return None

    pattern = re.compile(_OR_URL_ID.format(fid=re.escape(forum_id)))
    # Prefer the forum page over the PDF route: the PDF hits arrive shouted and truncated harder.
    hits = [h for h in (response.get("results") or [])
            if pattern.search(str(h.get("url") or ""))]
    hits.sort(key=lambda h: (0 if "/forum?" in str(h.get("url") or "") else 1,
                             -len(_clean_openreview_title(h.get("title")))))
    for hit in hits:
        title = _clean_openreview_title(hit.get("title"))
        if len(title) >= 12:
            STATS.note("hits", "openreview")
            return {
                "paperId": "",
                "externalIds": {"OpenReview": forum_id},
                "title": title,
                "abstract": str(hit.get("content") or "")[:600],
                "year": None,
                "publicationDate": "",
                "venue": "OpenReview",
                "_title_is_partial": title.endswith(("...", "…")) or len(title) < 25,
            }
    STATS.note("misses")
    return None


#: Identifier kinds with no resolver at all. Empty — OpenReview used to be here and is now handled
#: by :func:`by_openreview`. Kept as the extension point, because the honest thing to do with an
#: id we cannot cash in is record it and say so, never guess.
UNRESOLVABLE_KINDS: dict[str, str] = {}


def resolve_ref(ref, *, client=None, tavily=None) -> tuple[dict | None, str]:
    """Metadata for one :class:`novelty_rag.core.urls.PaperRef`.

    Returns ``(record, note)``. ``record`` is ``None`` when the id could not be cashed in, and
    ``note`` says which of the two reasons applies — the kind has no resolver, or the resolver
    was asked and had nothing.
    """
    if ref is None:
        return None, "no_ref"
    if reason := UNRESOLVABLE_KINDS.get(ref.kind):
        return None, reason
    if ref.kind == "arxiv":
        record = by_arxiv([ref.value]).get(ref.value)
    elif ref.kind == "doi":
        record = by_doi(ref.value)
    elif ref.kind == "acl":
        record = by_acl(ref.value)
    elif ref.kind == "corpus":
        record = by_corpus_id(ref.value, client=client)
    elif ref.kind == "openreview":
        record = by_openreview(ref.value, tavily=tavily)
    else:
        return None, "unknown_kind"
    return (record, "ok") if record else (None, "id_not_found")


def describe() -> dict:
    return {"stats": STATS.to_dict(), "unresolvable_kinds": sorted(UNRESOLVABLE_KINDS)}
