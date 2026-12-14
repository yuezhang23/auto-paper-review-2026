"""The deliverable: one typed graph per paper, saying which prior work bears on which claim.

This is what a reviewer with no background in the paper's subfield actually reads. The metric
exists to tune it; the graph is the thing.

    (Target) ──makes──▶ (Claim C01) ──anticipated_by──▶ (Source arxiv:2405.16273)
                              │                              ▲
                              └──partially_overlaps──────────┘
                                        carries (Evidence: verbatim quote, gate booleans)

Four properties are load-bearing, and each one is a thing a plausible-looking graph would get
wrong:

**Both sides are quoted.** A claim node carries the paper's own words, located
character-for-character in the markdown by ``textmatch``. A source node carries the candidate's
own abstract text. An edge a human cannot check by reading two quotes is an edge they have to
take on faith, and this whole package exists because taking novelty judgements on faith is what
went wrong.

**Only decided verdicts become edges.** ``unclear`` and ``supported`` produce none. An edge is an
assertion, and the conservative tag exists precisely to decline to assert one — drawing a faint
edge for ``unclear`` would turn "we could not tell" into a visible claim of overlap.

**Every edge carries how it was reached** — the gate basis, the evidence ids, the rank the source
reached in the pool, and which channel found it. That is what makes a wrong edge diagnosable
rather than merely wrong.

**A source retrieved but never adjudicated is still a node.** It is context the reviewer may want.
It is simply not connected to anything, and the rendered report lists it separately.
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

from novelty_rag.core import mdfmt as md
from novelty_rag.system import contract

#: Edge types, in the order a reader should meet them: strongest assertion first.
EDGE_TYPES: tuple[str, ...] = (
    "anticipated_by",        # comparable prior work covers the claim's core mechanism
    "partially_overlaps",    # overlap exists, with a named residual novelty axis
    "comparable_setting",    # passes the matched-setting gate but does not cover the mechanism
)

#: How many unconnected candidates the rendered report lists. The JSON keeps all of them.
CONTEXT_SOURCES_SHOWN = 10


def build(paper, claims: dict, retrieval: dict, verdicts: dict, *,
          policy=None) -> dict:
    """Assemble the graph for one paper. Pure — no model, no network, no I/O."""
    ranked = list(retrieval.get("ranked") or [])
    by_candidate_id = {c["candidate_id"]: c for c in (verdicts.get("candidates") or [])}
    by_key = {c["canonical_key"]: c for c in ranked}

    claim_nodes = [
        {
            "id": c["claim_id"],
            "kind": "claim",
            "text": c.get("claim", ""),
            "core_mechanism": c.get("core_mechanism", ""),
            "setting": c.get("setting", ""),
            "claim_type": c.get("claim_type"),
            "strength": c.get("strength"),
            "quote": c.get("quote", ""),
            "quote_offsets": c.get("quote_offsets"),
            "quote_verified": bool(c.get("quote_verified")),
        }
        for c in claims.get("claims") or []
    ]

    source_nodes = [
        {
            "id": c["canonical_key"],
            "kind": "source",
            "title": c.get("title", ""),
            "arxiv_id": c.get("arxiv_id", ""),
            "published": c.get("published", ""),
            "venue": c.get("venue", ""),
            "abstract_head": c.get("abstract_head", ""),
            "rank": c.get("rank", 0),
            "channels": list(c.get("channels") or []),
        }
        for c in ranked
    ]

    edges: list[dict] = []
    evidence: list[dict] = []
    for verdict in verdicts.get("verdicts") or []:
        claim_id = verdict["claim_id"]
        edge_type = contract.VERDICT_TO_EDGE.get(verdict.get("verdict", ""), "")

        for comparison in verdict.get("comparisons") or []:
            candidate = by_candidate_id.get(comparison.get("candidate_id"))
            if candidate is None:
                continue
            key = candidate["canonical_key"]
            covers = bool(comparison.get("covers_core_mechanism"))
            basis = comparison.get("gate_basis", "failed")

            evidence_id = f"E{len(evidence) + 1:03d}"
            evidence.append({
                "id": evidence_id,
                "kind": "evidence",
                "source": key,
                "claim": claim_id,
                "quote": str(comparison.get("candidate_quote") or "").strip(),
                "does_what": str(comparison.get("does_what") or "").strip(),
                "task_match": comparison.get("task_match"),
                "dataset_match": comparison.get("dataset_match"),
                "metric_match": comparison.get("metric_match"),
                "covers_core_mechanism": covers,
                "gate_basis": basis,
            })

            # The claim-level verdict decides the strong edges; a comparison that passed the
            # gate without covering the mechanism is still worth drawing, weakly, because it
            # tells the reviewer the comparison was *possible* and came back negative.
            if edge_type and covers:
                kind = edge_type
            elif basis in ("full", "partial"):
                kind = "comparable_setting"
            else:
                continue

            edges.append({
                "claim_id": claim_id,
                "target": key,
                "type": kind,
                "verdict": verdict.get("verdict"),
                "gate_basis": basis,
                "confidence": verdict.get("confidence", "low"),
                "evidence_ids": [evidence_id],
                "rank_in_pool": int(by_key.get(key, {}).get("rank", 0)),
                "channels": list(by_key.get(key, {}).get("channels") or []),
                "residual_novelty": verdict.get("residual_novelty", ""),
            })

    connected = {e["target"] for e in edges}
    return {
        "stem": paper.stem,
        "title": paper.title,
        "nodes": {
            "target": {"id": f"paper:{paper.stem}", "kind": "target", "title": paper.title},
            "claims": claim_nodes,
            "sources": source_nodes,
            "evidence": evidence,
        },
        "edges": _dedupe(edges),
        "unconnected_sources": [s["id"] for s in source_nodes if s["id"] not in connected],
        "verdict_summary": summarize_verdicts(verdicts),
        "policy_hash": policy.policy_hash if policy is not None else "",
        "repairs": verdicts.get("repairs") or {},
    }


def _dedupe(edges: Sequence[dict]) -> list[dict]:
    """One edge per (claim, source, type); merge the evidence behind duplicates.

    Two comparisons can point at the same source — the judge may quote it twice — and two
    parallel edges would let one source count twice in ``edge_precision``.
    """
    merged: dict[tuple[str, str, str], dict] = {}
    for edge in edges:
        key = (edge["claim_id"], edge["target"], edge["type"])
        if slot := merged.get(key):
            slot["evidence_ids"] = sorted({*slot["evidence_ids"], *edge["evidence_ids"]})
        else:
            merged[key] = dict(edge)
    order = {kind: i for i, kind in enumerate(EDGE_TYPES)}
    return sorted(
        merged.values(),
        key=lambda e: (order.get(e["type"], 99), e["claim_id"], e["rank_in_pool"], e["target"]),
    )


def summarize_verdicts(verdicts: dict) -> dict:
    counts: dict[str, int] = {v: 0 for v in contract.VERDICTS}
    for verdict in verdicts.get("verdicts") or []:
        tag = verdict.get("verdict", "unclear")
        counts[tag] = counts.get(tag, 0) + 1
    decided = sum(counts[t] for t in contract.DECIDED)
    total = sum(counts.values())
    return {
        "counts": counts,
        "n_claims": total,
        "n_decided": decided,
        "unclear_rate": (counts["unclear"] / total) if total else None,
        # Deliberately ``None`` rather than a flattering 1.0 when nothing was decidable: a paper
        # whose claims are all `unclear` has no support value, not a perfect one.
        "assessable": decided > 0,
    }


def to_networkx(graph: dict):
    """A ``networkx.DiGraph`` view, for anyone who wants to compute over the structure."""
    import networkx as nx

    g = nx.DiGraph()
    target = graph["nodes"]["target"]
    g.add_node(target["id"], **target)
    for claim in graph["nodes"]["claims"]:
        g.add_node(claim["id"], **claim)
        g.add_edge(target["id"], claim["id"], type="makes")
    for source in graph["nodes"]["sources"]:
        g.add_node(source["id"], **source)
    for edge in graph["edges"]:
        g.add_edge(edge["claim_id"], edge["target"], **edge)
    return g


def result_for_metrics(graph: dict, retrieval: dict) -> dict:
    """Project the graph into the shape ``bench.metrics`` defined.

    The projection is one-way and deliberately lossy: ``bench/`` must never learn the system's
    own types, or changing a type would change the score.
    """
    return {
        "stem": graph["stem"],
        "ranked": retrieval.get("ranked") or [],
        "edges": [
            {"claim_id": e["claim_id"], "target": e["target"], "type": e["type"],
             "confidence": e["confidence"]}
            for e in graph["edges"]
        ],
        "policy_hash": graph.get("policy_hash", ""),
    }


# ── rendering ─────────────────────────────────────────────────────────────────────

_EDGE_LABEL = {
    "anticipated_by": "**anticipated by**",
    "partially_overlaps": "partially overlaps",
    "comparable_setting": "comparable setting, mechanism not covered",
}

_GATE_GLYPH = {"full": "✅ all three criteria confirmed",
               "partial": "◐ task matches; some criteria unknown",
               "failed": "✗ gate not met"}


def render(graph: dict) -> str:
    """The per-paper markdown. Both sides quoted on every edge, or the edge is not shown."""
    evidence_by_id = {e["id"]: e for e in graph["nodes"]["evidence"]}
    sources_by_id = {s["id"]: s for s in graph["nodes"]["sources"]}
    edges_by_claim: dict[str, list[dict]] = {}
    for edge in graph["edges"]:
        edges_by_claim.setdefault(edge["claim_id"], []).append(edge)

    summary = graph["verdict_summary"]
    header = md.md_table(
        ["", ""],
        [
            ["claims examined", summary["n_claims"]],
            ["decided", summary["n_decided"]],
            ["unclear", summary["counts"].get("unclear", 0)],
            ["candidates in pool", len(graph["nodes"]["sources"])],
            ["overlap edges asserted",
             sum(1 for e in graph["edges"] if e["type"] == "anticipated_by")],
        ],
    )

    blocks: list[str] = []
    for claim in graph["nodes"]["claims"]:
        claim_edges = edges_by_claim.get(claim["id"], [])
        parts = [
            f"**{claim['id']}** ({claim.get('claim_type')}, {claim.get('strength')}) "
            f"{claim['text']}",
            "",
            f"*Core mechanism:* {claim.get('core_mechanism') or '(unstated)'}",
            f"*Setting:* {claim.get('setting') or '(unstated)'}",
            "",
            "The paper's own words:",
            md.blockquote(claim.get("quote") or "(no verified quote)"),
        ]
        if not claim_edges:
            parts += ["", "_No prior work in the pool both passed the comparability gate and "
                          "bore on this claim._"]
        for edge in claim_edges:
            source = sources_by_id.get(edge["target"], {})
            quotes = [evidence_by_id[i] for i in edge["evidence_ids"] if i in evidence_by_id]
            where = f"arXiv:{source.get('arxiv_id')}" if source.get("arxiv_id") \
                else (source.get("venue") or "venue unknown")
            parts += [
                "",
                f"{_EDGE_LABEL.get(edge['type'], edge['type'])} → **{source.get('title', '')}**",
                f"  {where} · {source.get('published') or 'date unknown'} · "
                f"rank {edge['rank_in_pool']} in pool · found by "
                f"{', '.join(edge['channels']) or 'unattributed'} · "
                f"confidence {edge['confidence']}",
            ]
            for ev in quotes:
                parts += [
                    f"  {_GATE_GLYPH.get(ev['gate_basis'], ev['gate_basis'])} "
                    f"(task {ev['task_match']}, dataset {ev['dataset_match']}, "
                    f"metric {ev['metric_match']})",
                    "",
                    "  That work's own words:",
                    md.blockquote(ev.get("quote") or "(no quote returned)", "  > "),
                ]
            if edge.get("residual_novelty"):
                parts += ["", f"  *Residual novelty the authors could still claim:* "
                              f"{edge['residual_novelty']}"]
        blocks.append("\n".join(parts))

    unconnected = [sources_by_id[i] for i in graph["unconnected_sources"]
                   if i in sources_by_id][:CONTEXT_SOURCES_SHOWN]
    context_block = md.md_table(
        ["rank", "title", "published", "found by"],
        [[s["rank"], md.esc_cell(s["title"][:70]), s.get("published") or "—",
          ", ".join(s.get("channels") or [])] for s in unconnected],
    ) if unconnected else "_Every retrieved candidate was adjudicated._"

    return md.join_sections([
        md.generated_banner(__name__),
        f"# {graph['title'] or graph['stem']} — novelty against prior work",
        "Each claim below is the paper's own, quoted verbatim. Each edge names prior work that "
        "passed a matched-setting comparability gate, with that work's own words beside it. "
        "A claim with no edges is not a claim shown to be novel — it is a claim no comparable "
        "work in the retrieved pool bore on.",
        md.section("Summary", header),
        md.section("Claims and what bears on them", "\n\n---\n\n".join(blocks)
                   if blocks else "_No novelty claims were extracted from this paper._"),
        md.section(
            f"Retrieved but not adjudicated (top {CONTEXT_SOURCES_SHOWN})",
            context_block + "\n\nContext for the reviewer; no assertion is made about these.",
        ),
    ])


def write_all(graphs: Iterable[dict], out_dir) -> list[Any]:
    """One JSON and one markdown per paper. Deterministic, so re-rendering is a no-op diff."""
    from pathlib import Path

    from novelty_rag.core.envelope import write_json_atomic, write_text_atomic

    out = Path(out_dir)
    written = []
    for graph in graphs:
        write_json_atomic(out / f"{graph['stem']}.json", graph)
        write_text_atomic(out / f"{graph['stem']}.md", render(graph))
        written.append(out / f"{graph['stem']}.md")
    return written
