"""Stage 3 of the oracle: a reviewer's wording becomes a canonical paper, or it is dropped.

This is the stage that decides how big the benchmark is. A reviewer writes ``"FineFilter"``,
``"ListNet"``, ``"Zhu et al. (2025)"`` or ``"[1] Detecting Overfitting via Adversarial Examples
(https://arxiv.org/abs/1903.02380)"``. Only the last one is trivially machine-readable, and only
7.5% of reviews carry an arXiv id at all — so search is mandatory, and search needs a verifier.

**Search finds the candidate; the matcher confirms it.** Probed against the real golds,
``shared/baselines.matches_name`` resolves ``LoZO``, ``SubZero``, ``FineFilter`` and even
``TSDiff`` → *…Time Series…Diffusion*, but it cannot resolve ``ListNet`` → *Learning to Rank:
From Pairwise Approach to Listwise Approach*, because the name is nowhere in the title. So the
matcher is never used to *find* anything — it is used to reject what search proposed.

**An unverified id is worse than no id.** A model-supplied arXiv id points recall confidently at
the wrong paper and the miss becomes invisible; the whole reason ``MINE_TOOL`` forbids recalling
an id from memory is to keep this stage honest. Where a reviewer's id and their own wording
disagree, the result is ``conflict``, not a coin flip.

**Nothing is dropped silently.** Every unresolved target lands in exactly one
``UNRESOLVED_REASONS`` bucket and appears in the audit file. A resolver allowed to drop quietly
could raise its apparent recall by shrinking the denominator it is measured over.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from novelty_rag import GOLDSET_DIR, PROMPT_VERSIONS
from novelty_rag.bench import RESOLVE_VERSION
from novelty_rag.core import lookup as lookup_mod
from novelty_rag.core import s2 as s2mod
from novelty_rag.core.cache import ImmutableStore
from novelty_rag.core.ids import AliasIndex, canonicalize, normalize_arxiv

#: Hand-adjudicated names, tracked in git beside the gold set. The audit pass is not decoration:
#: every automated step has a false-positive rate only a human can bound, and recovering
#: unresolved names buys more measurable signal than any retriever tweak.
OVERRIDES_PATH = GOLDSET_DIR / "overrides.json"

#: Below this a name carries no information — "[1]", "GPT", a stray bracket.
MIN_NAME_CHARS = 3

#: A name with at least this many words is treated as a title and matched title-to-title.
TITLE_WORD_FLOOR = 4

#: How deep into S2's ranking a verifier may look. Beyond this, a "hit" is the matcher finding
#: coincidental word overlap in an unrelated paper rather than search having found the work.
SEARCH_DEPTH = 8


def load_overrides(path: Path | None = None) -> dict[str, dict]:
    """``{normalized name: {...}}`` from the tracked audit table, or ``{}``."""
    p = path or OVERRIDES_PATH
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {_name_key(k): v for k, v in (raw or {}).items() if isinstance(v, dict)}


def _name_key(name: str) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def _looks_like_title(name: str) -> bool:
    return len(str(name).split()) >= TITLE_WORD_FLOOR


def _strip_citation_furniture(name: str) -> str:
    """Turn a reviewer's citation into something searchable.

    ``"[1] Jiang, Biao, et al. \"Motiongpt: Human motion as a foreign language.\" NeurIPS 36
    (2023)"`` searches badly as written — the leading marker and the author list dominate the
    query. If the reviewer quoted a title, that is by far the strongest signal, so it wins.
    """
    import re

    text = str(name or "").strip()
    text = re.sub(r"^\s*\[\d+\]\s*", "", text)
    if quoted := re.findall(r'"([^"]{10,})"', text):
        return max(quoted, key=len).strip(" .")
    # "Zhu et al. (2025) — Stochastic Weakly Convex Optimization…": the em-dash tail is the title.
    if "—" in text or " - " in text:
        tail = re.split(r"—| - ", text, maxsplit=1)[-1].strip()
        if _looks_like_title(tail):
            return tail
    text = re.sub(r"https?://\S+", "", text)
    return text.strip(" .,;")


def _record_to_fields(record: dict) -> dict:
    """The subset of an S2 record this package stores. Keeps artifacts small and diffable."""
    cid = canonicalize(
        s2_paper_id=str(record.get("paperId") or ""),
        external_ids=record.get("externalIds"),
        title=str(record.get("title") or ""),
    )
    abstract = str(record.get("abstract") or "")
    return {
        "canonical_key": cid.key(),
        "arxiv_id": cid.arxiv_id or normalize_arxiv(
            (record.get("externalIds") or {}).get("ArXiv") or ""
        ),
        "s2_paper_id": str(record.get("paperId") or ""),
        "title": str(record.get("title") or ""),
        "published": s2mod.published_date(record),
        "abstract_head": abstract[:600],
        "venue": str(record.get("venue") or ""),
    }


def _unresolved(reason: str, **extra) -> dict:
    return {
        "status": "unresolved", "method": "none", "confidence": "none",
        "canonical_key": "", "arxiv_id": "", "s2_paper_id": "", "title": "",
        "published": "", "abstract_head": "", "match_ratio": None,
        "candidates_considered": [], "reason": reason,
        "resolver_version": RESOLVE_VERSION, "human_verdict": None, **extra,
    }


def _resolved(fields: dict, *, method: str, confidence: str, ratio: float | None = None,
              considered: Sequence[dict] = (), reason: str = "") -> dict:
    return {
        "status": "resolved", "method": method, "confidence": confidence,
        **fields, "match_ratio": ratio,
        "candidates_considered": list(considered), "reason": reason,
        "resolver_version": RESOLVE_VERSION, "human_verdict": None,
    }


class Resolver:
    """Resolves reviewer-written names, caching every external fact it touches.

    One instance per run. The ``ImmutableStore``s are why a re-run of the gold set costs nothing
    and — more importantly — why it produces the *same* gold set: S2 re-indexes, and an oracle
    that drifts under the loop turns keep/discard into noise.
    """

    def __init__(self, *, client: s2mod.S2Client | None = None,
                 overrides: dict[str, dict] | None = None, tavily=None) -> None:
        self.client = client or s2mod.S2Client()
        # Built once and shared. Only the OpenReview path uses it, and only for ids a reviewer
        # actually linked, so on most corpora it is never touched at all.
        self.tavily = tavily
        self.overrides = load_overrides() if overrides is None else overrides
        self.searches = ImmutableStore("s2_search", shard=True)
        self.nodes = ImmutableStore("s2_node", shard=True)
        self.aliases = AliasIndex()

    def _register(self, record: dict):
        """Feed one S2 node's *whole* identity set into the alias index.

        Always the full ``externalIds`` map, never just the winning id: that is what later lets
        the arXiv preprint and the DOI'd journal version collapse to one work instead of
        appearing as two candidates and double-counting in the denominator.
        """
        return self.aliases.add_record(
            s2_paper_id=str(record.get("paperId") or ""),
            external_ids=record.get("externalIds"),
            title=str(record.get("title") or ""),
        )

    # ── the individual channels, tried in RESOLUTION_METHODS order ────────────────
    def _by_override(self, name: str) -> dict | None:
        hit = self.overrides.get(_name_key(name))
        if not hit:
            return None
        out = _resolved(
            {
                "canonical_key": str(hit.get("canonical_key") or ""),
                "arxiv_id": normalize_arxiv(hit.get("arxiv_id") or ""),
                "s2_paper_id": str(hit.get("s2_paper_id") or ""),
                "title": str(hit.get("title") or ""),
                "published": str(hit.get("published") or ""),
                "abstract_head": str(hit.get("abstract_head") or ""),
            },
            method="human_override", confidence="high",
        )
        out["human_verdict"] = str(hit.get("verdict") or "resolved")
        if not out["canonical_key"] and out["arxiv_id"]:
            out["canonical_key"] = f"arxiv:{out['arxiv_id']}"
        return out if out["canonical_key"] else None

    def _by_external_ref(self, name: str, ref_payload: dict) -> dict | None:
        """An identifier the reviewer *linked*, cashed in against the issuing authority.

        This is the strongest channel there is and it runs before search: the reviewer told us
        exactly which paper they meant, so there is nothing to disambiguate. Every kind has a free
        keyless resolver — arXiv's own API, ``doi.org`` content negotiation, the ACL Anthology's
        ``.bib`` — which matters because keyless Semantic Scholar answers nothing at all.

        OpenReview is the exception and gets an extra step. Its record carries a title and no
        usable identity (their API is behind a bot challenge, so the title comes from an
        id-verified web search), and a title-hash identity would not match what a retriever
        returns for the same work. So the recovered title is pushed back through title search to
        upgrade it to a real arXiv/DOI identity, and the OpenReview identity is kept only as the
        fallback.
        """
        from novelty_rag.core import lookup, urls

        if not ref_payload:
            return None
        ref = urls.PaperRef(kind=str(ref_payload.get("kind") or ""),
                            value=str(ref_payload.get("value") or ""),
                            start=0, end=0, matched=str(ref_payload.get("matched") or ""))
        if not ref.kind or not ref.value:
            return None

        def fetch() -> dict:
            found, why = lookup.resolve_ref(ref, client=self.client,
                                            tavily=self.tavily)
            # Wrapped so a *negative* answer caches too. Without the envelope an unresolvable id
            # looks like a cache miss forever and every rebuild re-pays for the same 404.
            return {"record": found, "note": why}

        cached = self.nodes.get_or_fetch(f"ref|{ref.kind}|{ref.value}", fetch) or {}
        record, note = cached.get("record"), cached.get("note", "id_not_found")
        if not record:
            out = _unresolved(note if note in ("id_not_found",) else "id_not_found")
            out["candidates_considered"] = [{"linked_id": f"{ref.kind}:{ref.value}",
                                             "why": f"the reviewer linked this and it {note}"}]
            return out

        if ref.kind == "openreview":
            if upgraded := self._by_search(record.get("title") or ""):
                if upgraded.get("status") == "resolved":
                    upgraded["method"] = "url_id_verified"
                    upgraded["reason"] = "openreview id -> title -> search"
                    return upgraded

        self._register(record)
        fields = _record_to_fields(record)
        if not fields["canonical_key"]:
            return None
        return _resolved(fields, method="url_id_verified", confidence="high",
                         reason=f"reviewer linked {ref.kind}:{ref.value}")

    def _by_arxiv_hint(self, name: str, hint: str) -> dict | None:
        """A reviewer-written arXiv id, confirmed against the paper it actually points at."""
        from review_pipeline.modules.shared import titlematch

        arxiv_id = normalize_arxiv(hint)
        if not arxiv_id:
            return None
        key = f"ARXIV:{arxiv_id}"
        record = self.nodes.get_or_fetch(key, lambda: self.client.batch([key]).get(key))
        if not record:
            # The id is syntactically fine but S2 has never heard of it. Trust it as an identity
            # anyway — arXiv ids are self-validating and the temporal gate can read YYMM from the
            # id alone — but say so, and mark the confidence down.
            return _resolved(
                {"canonical_key": f"arxiv:{arxiv_id}", "arxiv_id": arxiv_id, "s2_paper_id": "",
                 "title": "", "published": "", "abstract_head": ""},
                method="arxiv_id_verified", confidence="low", reason="id_not_in_s2",
            )
        fields = _record_to_fields(record)
        # If the reviewer also wrote a title, the two must agree. A hint that points somewhere
        # else is a transcription error, and silently preferring the id would put the wrong paper
        # in the denominator forever.
        searchable = _strip_citation_furniture(name)
        if _looks_like_title(searchable) and fields["title"]:
            if not titlematch.same_title(searchable, fields["title"], ratio=0.65):
                out = _unresolved("id_title_conflict")
                out["status"] = "conflict"
                out["candidates_considered"] = [
                    {"title": fields["title"], "arxiv_id": fields["arxiv_id"],
                     "why": "reviewer's id points here; their wording does not match"}
                ]
                return out
        self._register(record)
        return _resolved(fields, method="arxiv_id_verified", confidence="high")

    def _search(self, query: str, limit: int = SEARCH_DEPTH) -> list[dict]:
        return self.searches.get_or_fetch(
            f"{query}|{limit}", lambda: self.client.search(query, limit=limit)
        ) or []

    def _by_search(self, name: str) -> dict | None:
        """Title search, then acronym/name search — the two verified channels."""
        from review_pipeline.modules.shared import baselines, titlematch

        query = _strip_citation_furniture(name)
        if len(query) < MIN_NAME_CHARS:
            return None
        hits = self._search(query)
        if not hits:
            return None

        considered = [
            {"title": str(h.get("title") or ""), "year": h.get("year"),
             "paperId": str(h.get("paperId") or "")}
            for h in hits[:5]
        ]

        if _looks_like_title(query):
            # Title-to-title. ``coverage`` is asymmetric on purpose: a reviewer quoting a partial
            # title should still match the full one.
            best, best_ratio = None, 0.0
            for hit in hits:
                title = str(hit.get("title") or "")
                if not title:
                    continue
                ratio = titlematch.coverage(query, title)
                if ratio > best_ratio:
                    best, best_ratio = hit, ratio
            if best is not None and best_ratio >= 0.80:
                self._register(best)
                return _resolved(_record_to_fields(best), method="title_search",
                                 confidence="high" if best_ratio >= 0.92 else "medium",
                                 ratio=round(best_ratio, 3), considered=considered)

        # Acronym / short-name search. The matcher is the gate, and it reads the abstract too —
        # "LoZO" appears in the abstract of *Low-rank Zeroth-Order* even when not in the title.
        verified = [
            hit for hit in hits
            if baselines.matches_name(query, str(hit.get("title") or ""),
                                      str(hit.get("abstract") or "")[:1500])
        ]
        if not verified:
            return None
        if len(verified) > 1:
            titles = {titlematch.alnum(str(h.get("title") or "")) for h in verified}
            if len(titles) > 1:
                out = _unresolved("ambiguous_multiple")
                out["status"] = "ambiguous"
                out["candidates_considered"] = considered
                return out
        best = verified[0]
        self._register(best)
        # Rank matters: S2's top hit verified is a strong signal; the eighth is a coincidence
        # that happened to contain the right letters.
        rank = hits.index(best)
        return _resolved(_record_to_fields(best), method="name_search_verified",
                         confidence="high" if rank == 0 else "medium",
                         considered=considered)

    def _by_bibliography(self, name: str, bibliography: Sequence[dict]) -> dict | None:
        """Last resort: the target's own reference list.

        Deliberately last. It can only ever find work the paper already cites, which is the
        stratum this benchmark cares *least* about — but a resolution is a resolution, and the
        citation split downstream will label it ``cited_only`` and keep it out of the headline.
        """
        from review_pipeline.modules.shared import baselines, titlematch

        query = _strip_citation_furniture(name)
        for entry in bibliography:
            title = str(entry.get("title") or "")
            if not title:
                continue
            if titlematch.same_title(query, title, ratio=0.85) or baselines.matches_name(
                query, title, str(entry.get("abstract") or "")[:1500]
            ):
                return _resolved(
                    {
                        "canonical_key": canonicalize(
                            arxiv_id=str(entry.get("arxiv_id") or ""), title=title
                        ).key(),
                        "arxiv_id": normalize_arxiv(entry.get("arxiv_id") or ""),
                        "s2_paper_id": "", "title": title,
                        "published": str(entry.get("published") or ""),
                        "abstract_head": str(entry.get("abstract") or "")[:600],
                    },
                    method="target_bibliography", confidence="medium",
                )
        return None

    # ── the public entry point ────────────────────────────────────────────────────
    def resolve(self, target: dict, *, bibliography: Sequence[dict] = ()) -> dict:
        """Resolve one mined target. Always returns a resolution dict; never raises."""
        name = str(target.get("raw_name") or "").strip()
        if target.get("role") != "retrieval_target":
            # Benchmarks and research areas are recorded faithfully but never resolved: they are
            # comparability inputs or context, and searching for them would only manufacture
            # false positives to put in a denominator they do not belong in.
            return _unresolved("no_referent")
        if len(name) < MIN_NAME_CHARS:
            return _unresolved("too_short")

        if (hit := self._by_override(name)) is not None:
            return hit
        # An identifier the reviewer linked beats everything below it: they told us which paper
        # they meant, so there is nothing left to disambiguate. Only a *resolved* answer short-
        # circuits, though — a linked id that the issuing authority does not recognize is a typo,
        # and the name may still be findable by search.
        if (hit := self._by_external_ref(name, target.get("external_ref") or {})) is not None:
            if hit.get("status") == "resolved":
                return hit
            unresolved_by_link = hit
        else:
            unresolved_by_link = None
        if hint := str(target.get("arxiv_id_hint") or "").strip():
            if (hit := self._by_arxiv_hint(name, hint)) is not None:
                return hit
        try:
            if (hit := self._by_search(name)) is not None:
                return hit
        except Exception:  # noqa: BLE001 - a transport fault must not lose the whole corpus
            return _unresolved("network_unavailable")
        if bibliography and (hit := self._by_bibliography(name, bibliography)) is not None:
            return hit
        # Report the most specific failure available. "the reviewer linked an id and it did not
        # exist" is a different, actionable problem from "we never had an id and search found
        # nothing", and collapsing them hides typo'd links in the audit's largest bucket.
        return unresolved_by_link or _unresolved("no_search_hit")

    def stats(self) -> dict:
        return {
            "s2": s2mod.describe() | s2mod.STATS.to_dict(),
            "search_cache": self.searches.stats(),
            "node_cache": self.nodes.stats(),
            "n_overrides": len(self.overrides),
            "id_lookup": lookup_mod.describe(),
            "resolve_version": RESOLVE_VERSION,
            "prompt_version": PROMPT_VERSIONS["resolve"],
        }


def summarize(resolutions: Sequence[dict]) -> dict:
    """Counts by status, method and unresolved reason — the audit's headline block."""
    by_status: dict[str, int] = {}
    by_method: dict[str, int] = {}
    by_reason: dict[str, int] = {}
    for r in resolutions:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
        by_method[r["method"]] = by_method.get(r["method"], 0) + 1
        if r["status"] != "resolved":
            by_reason[r["reason"]] = by_reason.get(r["reason"], 0) + 1
    n = len(resolutions)
    return {
        "n_targets": n,
        "n_resolved": by_status.get("resolved", 0),
        "resolution_rate": (by_status.get("resolved", 0) / n) if n else None,
        "by_status": dict(sorted(by_status.items())),
        "by_method": dict(sorted(by_method.items())),
        "unresolved_reasons": dict(sorted(by_reason.items())),
    }
