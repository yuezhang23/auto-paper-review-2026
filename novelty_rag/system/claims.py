"""What the target paper claims is new. The left-hand side of the graph.

Vendored logic from ``experiments/p01_e2_novelty_gate/gate.py`` — same prompt, same schema, same
context window (title + abstract + introduction + conclusion, DeepReviewer's four claim sources),
same rule that ids are assigned by our code.

One difference, forced by what this package is for. Upstream, a claim's quote is verified against
the paper and the rate is *reported*. Here ``judge.require_quote`` can make verification a
**gate**: an unverified claim is the extractor's paraphrase, and building a graph edge from a
claim the paper never made would put a fabricated node on the left-hand side of every downstream
assertion. Reporting that is not enough when the artifact is a graph a human is meant to trust.
"""
from __future__ import annotations

from typing import Any

from novelty_rag import PROMPT_VERSIONS
from novelty_rag.core.corpus import Paper
from novelty_rag.core.envelope import short_hash
from novelty_rag.core.llm import CallLedger, call_tool_json
from novelty_rag.system import contract


def claim_context(paper: Paper) -> str:
    """Title + abstract + introduction + conclusion — DeepReviewer's four claim sources."""
    from review_pipeline.modules.sections import extract_sections

    abstract = (paper.abstract() or "").strip()
    body = (paper.body_text() or "").strip()

    conclusion = ""
    try:
        for section in (extract_sections(paper.markdown()) or {}).get("sections", []):
            title = (section.get("title") or "").lower()
            if "conclusion" in title or "discussion" in title:
                conclusion = (section.get("raw") or "")[:contract.CONCLUSION_CHARS]
                break
    except Exception:  # noqa: BLE001 - a splitter failure costs the conclusion, not the run
        conclusion = ""

    budget = contract.CLAIM_CONTEXT_CHARS - len(abstract) - len(conclusion)
    parts = [
        f"TITLE: {paper.title}" if paper.title else "",
        f"ABSTRACT\n{abstract}" if abstract else "",
        f"INTRODUCTION AND BODY\n{body[:max(0, budget)]}" if budget > 0 else "",
        f"CONCLUSION\n{conclusion}" if conclusion else "",
    ]
    return "\n\n".join(p for p in parts if p)


def _quote_verified(quote: str | None, paper_md: str) -> tuple[bool, tuple[int, int] | None]:
    from review_pipeline.modules.shared import textmatch

    if not (quote or "").strip():
        return False, None
    ok, start, end = textmatch.locate(quote, paper_md)
    return bool(ok), ((start, end) if ok and start is not None else None)


def normalize(raw: dict, paper: Paper, *, max_claims: int = 3,
              require_quote: bool = True) -> dict:
    """A raw model answer → the stored claims record, with ``C01…`` ids assigned here.

    Split out of :func:`extract` and kept pure so the whole id/verification/truncation policy is
    testable without a model — and so a second judge producing the same object as plain JSON goes
    through exactly these rules.
    """
    paper_md = paper.markdown()
    claims: list[dict] = []
    rejected: list[dict] = []

    for item in raw.get("claims") or []:
        if not isinstance(item, dict) or not (item.get("claim") or "").strip():
            continue
        quote = (item.get("quote") or "").strip()
        verified, offsets = _quote_verified(quote, paper_md)
        record = {
            # Numbered over *kept* claims, so ids are contiguous and every id the adjudicator is
            # shown resolves to a claim that exists.
            "claim_id": f"C{len(claims) + 1:02d}",
            "quote": quote,
            "quote_offsets": list(offsets) if offsets else None,
            "quote_verified": verified,
            "source_hint": (item.get("source_hint") or "").strip(),
            "claim": item["claim"].strip(),
            "core_mechanism": (item.get("core_mechanism") or "").strip(),
            "claimed_gain": (item.get("claimed_gain") or "").strip(),
            "claim_type": item.get("claim_type"),
            "strength": item.get("strength"),
            "setting": (item.get("setting") or "").strip(),
        }
        if require_quote and not verified:
            rejected.append({**record, "claim_id": "", "why": "quote_not_in_paper"})
            continue
        claims.append(record)
        if len(claims) >= max_claims:
            break

    n_seen = len(raw.get("claims") or [])
    return {
        "stem": paper.stem,
        "claims": claims,
        "rejected_claims": rejected,
        "excluded_performance_only": [
            s for s in (raw.get("excluded_performance_only") or [])
            if isinstance(s, str) and s.strip()
        ],
        "claims_nothing_new": bool(raw.get("claims_nothing_new")),
        "n_claims": len(claims),
        "n_returned": n_seen,
        "n_truncated": max(0, n_seen - len(claims) - len(rejected)),
        "quote_verified_rate": (
            sum(c["quote_verified"] for c in claims) / len(claims) if claims else None
        ),
        "prompt_version": PROMPT_VERSIONS.get("claims", "claims.v1"),
        "input_hash": short_hash(claim_context(paper), 16),
    }


def extract(paper: Paper, vendor: Any, *, max_claims: int = 3, require_quote: bool = True,
            ledger: CallLedger | None = None, on_prompt=None) -> dict:
    """One call → at most ``max_claims`` quote-verified novelty claims.

    ``on_prompt`` is the contamination firewall's hook. Every prompt this package sends to a
    model passes through it before the call, so a leak is caught at the moment it would happen
    rather than inferred afterwards from a suspiciously good score.
    """
    system = contract.CLAIMS_SYSTEM
    user = contract.CLAIMS_USER.format(
        title=paper.title or f"paper {paper.stem}", text=claim_context(paper)
    )
    if on_prompt is not None:
        on_prompt(paper.stem, f"{system}\n{user}", "claims")
    raw = call_tool_json(
        vendor, contract.CLAIMS_TOOL, system, user,
        stage="claims", max_tokens=4000, label=f"claims[{paper.stem}]", ledger=ledger,
    )
    return normalize(raw, paper, max_claims=max_claims, require_quote=require_quote)


def format_claims(claims) -> str:
    """The claim block the adjudicator reads. Same layout as upstream."""
    return "\n\n".join(
        f"[{c['claim_id']}] ({c.get('claim_type')}, {c.get('strength')}) {c['claim']}\n"
        f"    core mechanism: {c.get('core_mechanism') or '(unstated)'}\n"
        f"    setting: {c.get('setting') or '(unstated)'}"
        for c in claims
    )
