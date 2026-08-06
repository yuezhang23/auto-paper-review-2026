"""Canonical paper identity across arXiv, DOI, Semantic Scholar and OpenReview.

One paper reaches us under several names. The graph channel finds a preprint by its arXiv id;
relevance search finds the same work's journal version by DOI; Semantic Scholar knows both by a
``paperId`` sha and a ``corpusId`` integer. Unless those collapse to one identity, the fusion
step counts one paper as three, reciprocal-rank fusion rewards it for appearing in "three
channels", and recall counts a hit and a miss for the same work.

Precedence is ``arxiv > doi > corpus > s2``:

- **arxiv** first because both sides of this benchmark speak it — the oracle's reviewer-named
  works carry arXiv ids, and so does the target's own bibliography.
- **doi** next because it collapses a preprint with its published version, which is the merge
  we most want and cannot get from an arXiv id alone.
- **corpus** (S2's stable integer) before **s2** (a content sha), because the sha is the least
  portable thing here and the one least likely to appear in anyone else's data.

One measured wrinkle drives ``arxiv_from_doi``: a Semantic Scholar record for an arXiv paper may
carry **no** ``externalIds.ArXiv`` key at all, only ``DOI: 10.48550/arXiv.2502.11811``. Probed
live, that is exactly what came back for the reviewer-named work *FineFilter*. Extraction that
reads only the ``ArXiv`` key drops resolvable golds and quietly shrinks the denominator.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

#: Precedence order, most portable first. ``canonicalize`` picks the first kind available.
KIND_ORDER: tuple[str, ...] = ("arxiv", "doi", "corpus", "s2")
_KIND_RANK = {kind: i for i, kind in enumerate(KIND_ORDER)}

#: DataCite mints arXiv DOIs under this prefix; the tail is the bare arXiv id.
_ARXIV_DOI_RE = re.compile(r"^10\.48550/arxiv\.(?P<id>.+)$", re.IGNORECASE)

#: Modern (``2502.11811``) and legacy (``math.GT/0309136``, ``cs/9901002``) arXiv id forms.
_NEW_STYLE_RE = re.compile(r"^(?P<num>\d{4}\.\d{4,5})(?:v\d+)?$")
_OLD_STYLE_RE = re.compile(r"^(?P<archive>[a-z-]+(?:\.[A-Z]{2})?)/(?P<num>\d{7})(?:v\d+)?$")

_ARXIV_PREFIX_RE = re.compile(r"^\s*(?:arxiv[:\s]+|abs/)", re.IGNORECASE)


def normalize_arxiv(raw: str) -> str:
    """Canonicalize an arXiv id: strip an ``arXiv:``/``abs/`` prefix and any ``vN`` suffix.

    The version suffix must go. ``YYMM`` is assigned at v1 and never changes, which is what
    makes the cheap temporal pre-filter exact; but ``2502.11811v3`` and ``2502.11811`` are the
    same work, and treating them as two identities would let a paper be both retrieved and
    missed.
    """
    text = _ARXIV_PREFIX_RE.sub("", str(raw or "")).strip()
    if not text:
        return ""
    if m := _NEW_STYLE_RE.match(text):
        return m.group("num")
    if m := _OLD_STYLE_RE.match(text):
        return f"{m.group('archive')}/{m.group('num')}"
    # Unrecognized shape: strip a trailing version and hand back what is left, lowercased.
    # Better to carry an odd id forward than to drop a candidate silently.
    return re.sub(r"v\d+$", "", text).lower()


def arxiv_from_doi(doi: str) -> str:
    """The arXiv id inside a ``10.48550/arXiv.*`` DOI, or ``""``."""
    m = _ARXIV_DOI_RE.match(str(doi or "").strip())
    return normalize_arxiv(m.group("id")) if m else ""


def normalize_doi(raw: str) -> str:
    """Lowercase, strip a resolver prefix. DOIs are case-insensitive by spec."""
    text = str(raw or "").strip()
    text = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)", "", text, flags=re.IGNORECASE)
    return text.lower()


@dataclass(frozen=True, order=True)
class CanonicalId:
    """A paper's identity, comparable and hashable.

    ``order=True`` on ``(kind, value)`` is deliberate: every artifact in this package sorts by
    ``(-score, canonical.key())`` so that output ordering is a total order and never depends on
    dict insertion or ``as_completed`` arrival. Reproducibility rests on it.
    """

    kind: str
    value: str

    def __post_init__(self) -> None:
        if self.kind not in _KIND_RANK:
            raise ValueError(f"unknown id kind {self.kind!r}; expected one of {KIND_ORDER}")
        if not self.value:
            raise ValueError(f"empty value for id kind {self.kind!r}")

    def key(self) -> str:
        """The stable string form used in filenames, sort keys and artifacts."""
        return f"{self.kind}:{self.value}"

    @property
    def rank(self) -> int:
        return _KIND_RANK[self.kind]

    @property
    def arxiv_id(self) -> str:
        return self.value if self.kind == "arxiv" else ""

    @classmethod
    def parse(cls, key: str) -> "CanonicalId":
        kind, _, value = str(key).partition(":")
        return cls(kind, value)

    def __str__(self) -> str:  # pragma: no cover - display only
        return self.key()


def ids_from_external(external_ids: Mapping[str, Any] | None) -> list[CanonicalId]:
    """Every identity an S2 ``externalIds`` map implies, in precedence order.

    Returns *all* of them, not just the winner, because the alias index needs the full set to
    learn that a preprint and its journal version are one paper.
    """
    ext = external_ids or {}
    out: list[CanonicalId] = []

    # Case-insensitive lookup: S2 uses "ArXiv", "DOI", "CorpusId", but callers hand us dicts
    # from several sources and a KeyError on capitalization would drop the id.
    lower = {str(k).lower(): v for k, v in ext.items()}

    arxiv = normalize_arxiv(lower.get("arxiv") or "")
    doi = normalize_doi(lower.get("doi") or "")
    if not arxiv and doi:
        arxiv = arxiv_from_doi(doi)

    if arxiv:
        out.append(CanonicalId("arxiv", arxiv))
    if doi:
        out.append(CanonicalId("doi", doi))
    corpus = lower.get("corpusid")
    if corpus not in (None, ""):
        out.append(CanonicalId("corpus", str(corpus)))
    return out


def canonicalize(
    *,
    s2_paper_id: str = "",
    corpus_id: str = "",
    external_ids: Mapping[str, Any] | None = None,
    arxiv_id: str = "",
    doi: str = "",
    title: str = "",
) -> CanonicalId:
    """The single best identity for a record, by ``KIND_ORDER`` precedence.

    Falls back to a title hash so a candidate that carries no id at all still has a stable
    identity and can be deduplicated. That is strictly better than dropping it: a
    conference-only reference with no DOI is exactly the kind of prior work this benchmark
    cares about, and ~84% of one sample paper's bibliography carries no arXiv id.
    """
    candidates = ids_from_external(external_ids)

    if arxiv := normalize_arxiv(arxiv_id):
        candidates.append(CanonicalId("arxiv", arxiv))
    if d := normalize_doi(doi):
        candidates.append(CanonicalId("doi", d))
        if from_doi := arxiv_from_doi(d):
            candidates.append(CanonicalId("arxiv", from_doi))
    if corpus_id not in (None, ""):
        candidates.append(CanonicalId("corpus", str(corpus_id)))
    if s2_paper_id:
        candidates.append(CanonicalId("s2", str(s2_paper_id)))

    if candidates:
        return min(candidates, key=lambda c: (c.rank, c.value))

    if title and title.strip():
        digest = hashlib.blake2b(_title_key(title).encode("utf-8"), digest_size=8).hexdigest()
        return CanonicalId("s2", f"title-{digest}")

    raise ValueError("cannot canonicalize a record with no ids and no title")


def _title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(title or "").lower())


def s2_lookup_key(cid: CanonicalId) -> str:
    """The id form Semantic Scholar's ``/paper/{id}`` and ``/paper/batch`` endpoints accept.

    S2 takes ``ARXIV:<id>``, ``DOI:<doi>``, ``CorpusId:<n>`` or a bare ``paperId`` sha. A
    title-hash identity has no S2 form, so it returns ``""`` and callers must skip it rather
    than send a request that can only 404.
    """
    if cid.kind == "arxiv":
        return f"ARXIV:{cid.value}"
    if cid.kind == "doi":
        return f"DOI:{cid.value}"
    if cid.kind == "corpus":
        return f"CorpusId:{cid.value}"
    if cid.value.startswith("title-"):
        return ""
    return cid.value


class AliasIndex:
    """Union-find over paper identities, so one work is one candidate.

    Every node discovered anywhere feeds its *whole* ``externalIds`` map in via ``merge``. When
    the graph channel later returns the arXiv preprint and search returns the DOI'd journal
    version, ``resolve`` maps both to one representative and the fusion step sees a single
    candidate carrying hits from both channels — which is the provenance RRF is supposed to
    reward, rather than a phantom third paper.
    """

    def __init__(self) -> None:
        self._parent: dict[CanonicalId, CanonicalId] = {}

    def _find(self, cid: CanonicalId) -> CanonicalId:
        root = self._parent.setdefault(cid, cid)
        if root == cid:
            return cid
        seen = [cid]
        while (nxt := self._parent.setdefault(root, root)) != root:
            seen.append(root)
            root = nxt
        for node in seen:  # path compression
            self._parent[node] = root
        return root

    def merge(self, *cids: CanonicalId) -> CanonicalId:
        """Union every given identity; return the representative.

        The representative is the highest-precedence id in the merged set, so a group's name is
        stable no matter which channel discovered it first — a property the caches depend on,
        since they are keyed by ``canonical.key()``.
        """
        real = [c for c in cids if c is not None]
        if not real:
            raise ValueError("merge() needs at least one id")
        roots = {self._find(c) for c in real}
        best = min(roots | set(real), key=lambda c: (c.rank, c.value))
        for root in roots:
            self._parent[root] = best
        for c in real:
            self._parent[c] = best
        self._parent[best] = best
        return best

    def resolve(self, cid: CanonicalId) -> CanonicalId:
        return self._find(cid)

    def add_record(
        self,
        *,
        s2_paper_id: str = "",
        corpus_id: str = "",
        external_ids: Mapping[str, Any] | None = None,
        title: str = "",
    ) -> CanonicalId:
        """Register every identity one S2 node implies, and return the representative."""
        implied = ids_from_external(external_ids)
        if s2_paper_id:
            implied.append(CanonicalId("s2", str(s2_paper_id)))
        if corpus_id not in (None, "") and not any(c.kind == "corpus" for c in implied):
            implied.append(CanonicalId("corpus", str(corpus_id)))
        if not implied:
            return canonicalize(title=title)
        return self.merge(*implied)

    def groups(self) -> dict[CanonicalId, list[CanonicalId]]:
        """``{representative: [every id mapped to it]}`` — for the audit trail."""
        out: dict[CanonicalId, list[CanonicalId]] = {}
        for cid in list(self._parent):
            out.setdefault(self._find(cid), []).append(cid)
        return {rep: sorted(members) for rep, members in sorted(out.items())}

    def __len__(self) -> int:
        return len({self._find(c) for c in self._parent})


def dedupe_keys(cids: Iterable[CanonicalId], index: AliasIndex | None = None) -> list[CanonicalId]:
    """Distinct representatives, in a deterministic order."""
    idx = index or AliasIndex()
    seen: dict[CanonicalId, None] = {}
    for cid in cids:
        seen.setdefault(idx.resolve(cid), None)
    return sorted(seen)
