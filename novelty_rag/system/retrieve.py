"""Retrieval: run the policy's channels, fuse them, cap the pool.

This is the half of the system that the headline metric actually measures. The baseline it has
to beat is embarrassing and real — a pool built from the target's own bibliography caps near
**8% recall on the ``absent`` stratum**, because a paper does not cite the work that scoops it.

Four things are deliberate here.

**Channels are independent and attributed.** Each produces its own ranking, and every fused
candidate remembers which channels found it and at what rank. That attribution is not
bookkeeping: it is what lets ``bench.metrics.channel_contribution`` answer "what would I lose by
turning this off", which is the only question the stagnation hatch can act on.

**Fusion is RRF over ranks, not scores.** Channels return incomparable scores — S2 relevance for
one query is not commensurable with S2 relevance for another — and normalizing them would invent
a common scale. Ranks are the only thing the channels genuinely share.

**Identity is merged before fusion, never after.** The alias index collapses a preprint and its
DOI'd journal version into one candidate carrying hits from both channels. Skip that and RRF
sees a phantom third paper and rewards the duplicate.

**The temporal cutoff is applied here, not in the metric.** The pipeline gates retrieval on the
submission date and the oracle only counts golds that could have anticipated the target, so a
system returning later work is spending slots on candidates it is forbidden to be credited for.
Filtering here makes the pool honest rather than making the score forgiving.
"""
from __future__ import annotations

import concurrent.futures
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from novelty_rag import PROMPT_VERSIONS
from novelty_rag.core import s2 as s2mod
from novelty_rag.core import search as search_mod
from novelty_rag.core.cache import ImmutableStore, cached_call, stage_path
from novelty_rag.core.corpus import Paper
from novelty_rag.core.ids import AliasIndex, CanonicalId, canonicalize
from novelty_rag.core.llm import CallLedger, call_tool_json

#: How many S2 hits one query returns. Deep enough that a good query can carry a channel on its
#: own; shallow enough that a bad one cannot flood the fusion with noise.
HITS_PER_QUERY = 20

#: The system's own query-writing tool. Lives here rather than in ``bench/`` because it is part
#: of what is being optimized — the loop may rewrite this prompt through a channel module.
SEARCH_QUERY_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "submit_search_queries",
        "description": (
            "Search queries for finding PRIOR WORK that may already have done what this paper "
            "claims is new."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Each query names a concrete mechanism, task or formulation — the thing "
                        "another paper would have to also do for this claim to be anticipated. "
                        "Not the paper's own coined name for it, which no prior work would use. "
                        "Short noun phrases search better than sentences."
                    ),
                },
            },
            "required": ["queries"],
        },
    },
}

QUERY_SYSTEM = """\
You are searching for prior work that may have anticipated a paper's contribution.

You are not summarizing the paper. You are guessing what an *earlier, unrelated* group would
have called the same idea. That means:

- Use the field's shared vocabulary, never the paper's own coined names, acronyms or branding.
  No prior work calls it what this paper calls it.
- Describe the mechanism, not the results. "Routing tokens by draft-model entropy" finds prior
  art; "4 point improvement on GSM8K" finds nothing.
- Vary the level of abstraction across queries: one close paraphrase of the mechanism, one that
  drops a modality or dataset constraint, one that names the general technique family.

Short noun phrases. No boolean operators, no quotes, no site filters."""

HYDE_SYSTEM = """\
Write the abstract of a hypothetical EARLIER paper that would make this paper unoriginal.

Not a summary of the paper you are shown — the abstract of the prior work that would scoop it.
Use the vocabulary such a paper would plausibly have used, describe the same core mechanism, and
omit anything specific to this paper's branding, datasets or numbers. 120 words, no title."""


# ── candidates ────────────────────────────────────────────────────────────────────

@dataclass
class Candidate:
    """One retrieved work, with the provenance fusion and the scorecard both need."""

    canonical_key: str
    arxiv_id: str = ""
    s2_paper_id: str = ""
    title: str = ""
    abstract_head: str = ""
    published: str = ""
    venue: str = ""
    channels: set[str] = field(default_factory=set)
    #: best (lowest) rank this candidate reached in each channel
    ranks: dict[str, int] = field(default_factory=dict)
    score: float = 0.0
    rank: int = 0

    def to_dict(self) -> dict:
        return {
            "canonical_key": self.canonical_key,
            "arxiv_id": self.arxiv_id,
            "s2_paper_id": self.s2_paper_id,
            "title": self.title,
            "abstract_head": self.abstract_head,
            "published": self.published,
            "venue": self.venue,
            "channels": sorted(self.channels),
            "ranks": dict(sorted(self.ranks.items())),
            "score": round(self.score, 6),
            "rank": self.rank,
        }


def _from_record(record: dict) -> Candidate | None:
    title = str(record.get("title") or "")
    if not title.strip():
        return None
    try:
        cid = canonicalize(
            s2_paper_id=str(record.get("paperId") or ""),
            external_ids=record.get("externalIds"),
            title=title,
        )
    except ValueError:
        return None
    return Candidate(
        canonical_key=cid.key(),
        arxiv_id=cid.arxiv_id,
        s2_paper_id=str(record.get("paperId") or ""),
        title=title,
        abstract_head=str(record.get("abstract") or "")[:600],
        published=s2mod.published_date(record),
        venue=str(record.get("venue") or ""),
    )


@dataclass
class Context:
    """Everything a channel is allowed to see. Notably: no gold set, ever."""

    paper: Paper
    claims: list[dict]
    policy: Any
    vendor: Any = None
    service: Any = None
    searches: ImmutableStore | None = None
    cutoff: Any = None
    ledger: CallLedger | None = None
    on_prompt: Callable[[str, str, str], Any] | None = None

    def search(self, query: str) -> list[dict]:
        store = self.searches or ImmutableStore("search", shard=True)
        service = self.service or search_mod.SearchService()
        # The backend is part of the cache key. A pool built from the arXiv fallback is a
        # different pool from a Semantic Scholar one, and letting them share a key would let a
        # warm cache silently hand one run the other's candidates.
        return store.get_or_fetch(
            f"{service.backend.name}|{query}|{HITS_PER_QUERY}",
            lambda: service.search(query, limit=HITS_PER_QUERY),
        ) or []

    def ask(self, tool: dict, system: str, user: str, *, stage: str) -> dict:
        if self.on_prompt is not None:
            self.on_prompt(self.paper.stem, f"{system}\n{user}", stage)
        return call_tool_json(self.vendor, tool, system, user, stage=stage,
                              max_tokens=1200, label=f"{stage}[{self.paper.stem}]",
                              ledger=self.ledger)


# ── the built-in channels ─────────────────────────────────────────────────────────
#
# A channel is ``(ctx, n_queries) -> list[str]`` — it returns *queries*, not candidates. Keeping
# them at that level is what makes them cheap to cache (queries depend on the query sub-hash
# alone) and trivial to add: a stagnation-hatch module implements one function.

def channel_title(ctx: Context, n_queries: int) -> list[str]:
    """The paper's own title. No model call — the floor every other channel must beat."""
    return [ctx.paper.title.strip()][:n_queries] if ctx.paper.title.strip() else []


def channel_abstract(ctx: Context, n_queries: int) -> list[str]:
    abstract = (ctx.paper.abstract() or "")[:4000].strip()
    if not abstract:
        return []
    user = f"PAPER TITLE: {ctx.paper.title}\n\nABSTRACT\n{abstract}\n\n" \
           f"Write {n_queries} search queries."
    return _queries_from(ctx.ask(SEARCH_QUERY_TOOL, QUERY_SYSTEM, user, stage="query"), n_queries)


def channel_per_claim(ctx: Context, n_queries: int) -> list[str]:
    """``n_queries`` per claim — the most targeted channel, and the most expensive.

    A reviewer's objection is almost always about one specific claim rather than about the paper
    in general, so this is the channel whose shape most resembles the oracle's.
    """
    out: list[str] = []
    for claim in ctx.claims:
        mechanism = claim.get("core_mechanism") or claim.get("claim") or ""
        if not mechanism.strip():
            continue
        user = (f"PAPER TITLE: {ctx.paper.title}\n\n"
                f"CLAIMED CONTRIBUTION\n{claim.get('claim', '')}\n\n"
                f"CORE MECHANISM\n{mechanism}\n\n"
                f"SETTING\n{claim.get('setting') or '(unstated)'}\n\n"
                f"Write {n_queries} search queries for prior work that already does this.")
        out.extend(_queries_from(
            ctx.ask(SEARCH_QUERY_TOOL, QUERY_SYSTEM, user, stage="query"), n_queries))
    return out


def channel_hyde(ctx: Context, n_queries: int) -> list[str]:
    """Write the abstract of the paper that would scoop this one, then search with it."""
    abstract = (ctx.paper.abstract() or "")[:4000].strip()
    if not abstract:
        return []
    user = f"PAPER TITLE: {ctx.paper.title}\n\nABSTRACT\n{abstract}"
    if ctx.on_prompt is not None:
        ctx.on_prompt(ctx.paper.stem, f"{HYDE_SYSTEM}\n{user}", "hyde")
    response = ctx.vendor.chat(system=HYDE_SYSTEM, user=user, max_tokens=400)
    if ctx.ledger is not None:
        ctx.ledger.record("hyde")
    text = (response.choices[0].message.content or "").strip()
    # S2's search endpoint degrades on very long queries; the first sentences carry the mechanism.
    return [text[:400]] if text else []


_TERM_RE = re.compile(r"\b(?:[A-Z][a-z]+(?:[- ][A-Z][a-z]+){1,3}|[a-z]+-[a-z]+(?:-[a-z]+)?)\b")
_TERM_STOP = frozenset({
    "we", "our", "this", "the", "in", "of", "figure", "table", "section", "appendix",
    "state-of-the-art", "end-to-end", "large-scale", "real-world", "fine-tuning",
})


def channel_method_terms(ctx: Context, n_queries: int) -> list[str]:
    """Distinctive technical phrases lifted from the method section. Deterministic, free.

    Cheap breadth for a policy that cannot afford another model call. It is genuinely weaker than
    the model-written channels — it can only find work that shares this paper's vocabulary, and
    the whole difficulty of scoop detection is that prior work usually does not.
    """
    from review_pipeline.modules.sections import extract_sections

    try:
        sections = (extract_sections(ctx.paper.markdown()) or {}).get("sections", [])
    except Exception:  # noqa: BLE001
        return []
    text = "\n".join(
        (s.get("raw") or "")[:6000] for s in sections
        if any(w in (s.get("title") or "").lower() for w in ("method", "approach", "model"))
    )
    counts: dict[str, int] = {}
    for match in _TERM_RE.finditer(text):
        term = match.group(0).strip()
        if len(term) < 8 or term.lower() in _TERM_STOP:
            continue
        counts[term] = counts.get(term, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [term for term, n in ranked if n >= 2][:n_queries]


BUILTIN: dict[str, Callable[[Context, int], list[str]]] = {
    "title": channel_title,
    "abstract": channel_abstract,
    "per_claim": channel_per_claim,
    "hyde": channel_hyde,
    "method_terms": channel_method_terms,
}


def _queries_from(payload: dict, limit: int) -> list[str]:
    seen: dict[str, None] = {}
    for q in payload.get("queries") or []:
        text = str(q or "").strip()
        if text:
            seen.setdefault(text, None)
    return list(seen)[:limit] if limit > 0 else list(seen)


def load_channel(name: str) -> Callable[[Context, int], list[str]]:
    """A builtin, or a module the stagnation hatch landed under ``system/channels/``."""
    if name in BUILTIN:
        return BUILTIN[name]
    import importlib

    module = importlib.import_module(f"novelty_rag.system.channels.{name}")
    fn = getattr(module, "queries", None)
    if not callable(fn):
        raise AttributeError(
            f"channel module {name!r} must define `queries(ctx, n_queries) -> list[str]`"
        )
    return fn


# ── fusion ────────────────────────────────────────────────────────────────────────

def fuse(per_channel: dict[str, list[Candidate]], policy, *,
         aliases: AliasIndex | None = None) -> list[Candidate]:
    """Weighted reciprocal rank fusion over per-channel rankings.

    ``score = Σ_c weight_c / (k + rank_c)``. Identities are merged first, so a work found as a
    preprint by one channel and as a journal paper by another is one candidate with two channel
    hits rather than two candidates with one each.
    """
    idx = aliases or AliasIndex()
    k = int(policy.fusion.get("k", 60) or 60)

    merged: dict[str, Candidate] = {}
    for channel, candidates in sorted(per_channel.items()):
        weight = float(policy.channels[channel].weight) if channel in policy.channels else 1.0
        for position, candidate in enumerate(candidates, start=1):
            key = idx.resolve(CanonicalId.parse(candidate.canonical_key)).key()
            slot = merged.get(key)
            if slot is None:
                slot = Candidate(
                    canonical_key=key, arxiv_id=candidate.arxiv_id,
                    s2_paper_id=candidate.s2_paper_id, title=candidate.title,
                    abstract_head=candidate.abstract_head, published=candidate.published,
                    venue=candidate.venue,
                )
                merged[key] = slot
            slot.channels.add(channel)
            # A channel that returns the same work for two queries credits its *best* rank only.
            # Crediting both would let one channel outvote the others by issuing more queries.
            if position < slot.ranks.get(channel, 10**6):
                slot.ranks[channel] = position
            slot.arxiv_id = slot.arxiv_id or candidate.arxiv_id
            slot.published = slot.published or candidate.published
            slot.abstract_head = slot.abstract_head or candidate.abstract_head

    for candidate in merged.values():
        candidate.score = sum(
            (float(policy.channels[c].weight) if c in policy.channels else 1.0)
            / (k + rank)
            for c, rank in candidate.ranks.items()
        )

    # Ties broken by canonical key, never by dict order: reproducibility rests on a total order.
    ordered = sorted(merged.values(), key=lambda c: (-c.score, c.canonical_key))
    for position, candidate in enumerate(ordered, start=1):
        candidate.rank = position
    return ordered


# ── the entry point ───────────────────────────────────────────────────────────────

def retrieve(paper: Paper, claims: list[dict], policy, *, vendor=None,
             service=None, searches: ImmutableStore | None = None,
             cutoff=None, ledger: CallLedger | None = None,
             on_prompt=None, force: bool = False) -> dict:
    """Run every enabled channel and return the fused, capped pool."""
    ctx = Context(paper=paper, claims=claims, policy=policy, vendor=vendor,
                  service=service or search_mod.SearchService(),
                  searches=searches or ImmutableStore("search", shard=True),
                  cutoff=cutoff, ledger=ledger, on_prompt=on_prompt)
    aliases = AliasIndex()

    def run_one(channel) -> tuple[str, list[str], list[Candidate]]:
        queries = cached_call(
            stage_path("queries", f"{paper.stem}.{channel.name}",
                       subhash=policy.channel_subhash(channel.name)),
            lambda: load_channel(channel.name)(ctx, channel.n_queries),
            force=force,
        ) or []
        candidates: list[Candidate] = []
        seen: set[str] = set()
        for query in queries:
            for record in ctx.search(query):
                candidate = _from_record(record)
                if candidate is None or candidate.canonical_key in seen:
                    continue
                seen.add(candidate.canonical_key)
                aliases.add_record(
                    s2_paper_id=str(record.get("paperId") or ""),
                    external_ids=record.get("externalIds"),
                    title=candidate.title,
                )
                candidates.append(candidate)
        return channel.name, queries, candidates

    per_channel: dict[str, list[Candidate]] = {}
    queries_by_channel: dict[str, list[str]] = {}
    enabled = list(policy.enabled_channels)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(enabled))) as pool:
        for name, queries, candidates in pool.map(run_one, enabled):
            per_channel[name] = candidates
            queries_by_channel[name] = queries

    fused = fuse(per_channel, policy, aliases=aliases)
    eligible, excluded = _apply_cutoff(fused, cutoff)
    capped = eligible[: int(policy.final_cap)]
    for position, candidate in enumerate(capped, start=1):
        candidate.rank = position

    return {
        "stem": paper.stem,
        "ranked": [c.to_dict() for c in capped],
        "queries": queries_by_channel,
        "stats": {
            "n_queries": sum(len(q) for q in queries_by_channel.values()),
            "n_per_channel": {k: len(v) for k, v in sorted(per_channel.items())},
            "n_fused": len(fused),
            "n_excluded_later": len(excluded),
            "n_capped": len(capped),
            "cutoff": cutoff.describe() if cutoff is not None else "",
            "search": ctx.service.describe()["backend"],
        },
        "excluded_later": [c.to_dict() for c in excluded[:20]],
        "policy_hash": policy.policy_hash,
        "query_version": PROMPT_VERSIONS["query"],
    }


def _apply_cutoff(candidates: Sequence[Candidate], cutoff) -> tuple[list[Candidate],
                                                                    list[Candidate]]:
    """Drop work the target could not have known about. Fails open on an unknown date."""
    if cutoff is None or not getattr(cutoff, "enforced", False):
        return list(candidates), []
    keep, later = [], []
    for candidate in candidates:
        excluded = (
            cutoff.excludes_arxiv_id(candidate.arxiv_id) if candidate.arxiv_id
            else (cutoff.excludes_published(candidate.published) if candidate.published
                  else False)
        )
        (later if excluded else keep).append(candidate)
    return keep, later
