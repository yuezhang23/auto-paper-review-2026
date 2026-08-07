"""Claims × candidates → verdicts, under DeepReviewer 2.0's matched-setting gate.

The repair policy in :func:`validate_verdicts` **is** the contract, vendored from
``experiments/p01_e2_novelty_gate/gate.py``. Every repair moves in the direction the released
prompt specifies — *away* from ``supported``, never toward it — and every one is counted, so a
judge that starts drifting shows up as a number rather than as a slowly improving score.

This repo already got that backwards once, repairing unsupported verdicts *toward* ``novel``
because it read as caution. It is the opposite: absence of evidence became evidence of novelty,
and on thin pools it drove 14 of 22 papers to maximum novelty support.

**One deliberate deviation from upstream.** p01_e2 spends a separate LLM call per paper
extracting the target's task / datasets / primary metric, so the comparability gate has both
sides. Here that setting is assembled from the ``setting`` field the claim extractor already
returns per claim — the same information, already paid for. It is thinner (a claim's stated
setting is usually terser than a dedicated extraction) which makes the gate *more* likely to
answer ``unknown``, and ``unknown`` cannot license ``supported``. So the deviation costs
sensitivity, not conservatism, which is the safe direction to be wrong in.
"""
from __future__ import annotations

from typing import Any, Sequence

from novelty_rag import PROMPT_VERSIONS
from novelty_rag.core.llm import CallLedger, call_tool_json
from novelty_rag.system import contract

#: How much of a candidate abstract the judge sees. Matches upstream's ``ABSTRACT_CHARS``.
ABSTRACT_CHARS = 900


def assign_candidate_ids(ranked: Sequence[dict]) -> list[dict]:
    """``P01…`` over the pool, in rank order. Assigned by us; the model only echoes them back."""
    return [{**c, "candidate_id": f"P{i:02d}"} for i, c in enumerate(ranked, start=1)]


def format_candidates(candidates: Sequence[dict]) -> str:
    if not candidates:
        return "(no candidate prior work was retrieved for this paper)"
    blocks = []
    for entry in candidates:
        abstract = (entry.get("abstract_head") or "").strip().replace("\n", " ")
        if len(abstract) > ABSTRACT_CHARS:
            abstract = abstract[:ABSTRACT_CHARS].rsplit(" ", 1)[0] + " …"
        where = f"arXiv:{entry['arxiv_id']}" if entry.get("arxiv_id") else \
            (entry.get("venue") or "venue unknown")
        published = entry.get("published") or "date unknown"
        found_by = ", ".join(entry.get("channels") or []) or "unattributed"
        blocks.append(
            f"[{entry['candidate_id']}] ({published}; {where}; found by {found_by}) "
            f"{entry.get('title', '')}\n{abstract or '(no abstract available)'}"
        )
    return "\n\n".join(blocks)


def format_setting(claims: Sequence[dict], title: str) -> str:
    """The target's own setting, assembled from the claims rather than re-extracted."""
    stated = [c.get("setting", "").strip() for c in claims if (c.get("setting") or "").strip()]
    if not stated:
        return (f"Task: (not stated explicitly; infer from the title '{title}')\n"
                f"Datasets: unknown\nPrimary metric: unknown")
    lines = [f"- claim {c['claim_id']}: {c['setting'].strip()}"
             for c in claims if (c.get("setting") or "").strip()]
    return ("The paper states its setting per claim:\n" + "\n".join(lines)
            + "\n\nWhere a criterion is not stated above, record it as \"unknown\" rather than "
              "guessing.")


# ── the contract's own logic, vendored verbatim ───────────────────────────────────

def _comparable(comparison: dict) -> bool:
    """The task must positively match, and neither other criterion may positively *mismatch*.

    An ``unknown`` does not block. We show the judge abstracts, and an abstract naming its
    benchmark is the exception — requiring three ``yes``es against that evidence made the gate
    unsatisfiable and every claim came back ``unclear``, so it measured our metadata rather than
    the papers. A positive mismatch still blocks, which is the part that does the work.
    """
    if comparison.get("task_match") != "yes":
        return False
    return comparison.get("dataset_match") != "no" and comparison.get("metric_match") != "no"


def gate_basis(comparison: dict) -> str:
    """``full`` when all three criteria are confirmed, ``partial`` when some are unknown."""
    return "full" if all(
        comparison.get(k) == "yes" for k in ("task_match", "dataset_match", "metric_match")
    ) else "partial"


def validate_verdicts(raw: dict, claims: dict, candidates: Sequence[dict], stem: str) -> dict:
    """Repair the verdict set against the ids we issued, enforcing the conservative rule."""
    expected = [c["claim_id"] for c in claims.get("claims") or []]
    known = {c["candidate_id"] for c in candidates}
    repairs = {"unknown_claim_id": 0, "duplicate": 0, "missing": 0, "invalid_verdict": 0,
               "hallucinated_candidate": 0, "downgraded_unsupported_overlap": 0,
               "downgraded_supported_no_evidence": 0, "downgraded_partial_no_residual": 0}

    by_id: dict[str, dict] = {}
    for item in raw.get("verdicts") or []:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("claim_id") or "").strip()
        if cid not in expected:
            repairs["unknown_claim_id"] += 1
            continue
        if cid in by_id:
            repairs["duplicate"] += 1       # first wins
            continue

        comparisons = [c for c in (item.get("comparisons") or [])
                       if isinstance(c, dict) and c.get("candidate_id") in known]
        repairs["hallucinated_candidate"] += len(item.get("comparisons") or []) - len(comparisons)

        verdict = item.get("verdict")
        if verdict not in contract.VERDICTS:
            repairs["invalid_verdict"] += 1
            verdict = "unclear"

        matched = [c for c in comparisons if _comparable(c)]
        covering = [c for c in matched if c.get("covers_core_mechanism")]
        for c in comparisons:
            c["gate_basis"] = gate_basis(c) if _comparable(c) else "failed"

        # An overlap verdict with nothing comparable to point at is not evidence of overlap.
        if verdict in ("substantially_overlapped", "partially_overlapping") and not covering:
            repairs["downgraded_unsupported_overlap"] += 1
            verdict = "unclear"
        # "supported" is a positive finding: it asserts directly comparable work was examined
        # and does not cover the claim. No comparable work examined, no finding.
        elif verdict == "supported" and not matched:
            repairs["downgraded_supported_no_evidence"] += 1
            verdict = "unclear"
        # "partially_overlapping" requires an explicit residual novelty axis by definition.
        elif verdict == "partially_overlapping" \
                and not (item.get("residual_novelty") or "").strip():
            repairs["downgraded_partial_no_residual"] += 1
            verdict = "substantially_overlapped"

        confidence = item.get("confidence")
        by_id[cid] = {
            "claim_id": cid,
            "comparisons": comparisons,
            "n_comparable": len(matched),
            # Derived from what was *examined*, not from what covered the claim: a `supported`
            # verdict has no covering candidate by definition, and reporting its basis as "none"
            # would erase the comparable work that licensed it.
            "gate_basis": ("full" if any(gate_basis(c) == "full" for c in matched)
                           else ("partial" if matched else "none")),
            "reasoning": item.get("reasoning", ""),
            "verdict": verdict,
            "residual_novelty": item.get("residual_novelty", ""),
            "confidence": confidence if confidence in contract.CONFIDENCE else "low",
            "required_repositioning": item.get("required_repositioning", ""),
            "evidence_ids": ([c["candidate_id"] for c in covering]
                             or [c["candidate_id"] for c in matched]),
        }

    for cid in expected:
        if cid not in by_id:
            repairs["missing"] += 1
            by_id[cid] = {"claim_id": cid, "comparisons": [], "n_comparable": 0,
                          "reasoning": "", "verdict": "unclear", "residual_novelty": "",
                          "confidence": "low", "required_repositioning": "",
                          "evidence_ids": [], "gate_basis": "none"}

    return {
        "stem": stem,
        "verdicts": [by_id[cid] for cid in expected],
        "background_only": [b for b in (raw.get("background_only") or [])
                            if isinstance(b, dict) and b.get("candidate_id") in known],
        "pool_adequacy": raw.get("pool_adequacy"),
        "repairs": repairs,
        "n_repairs": sum(repairs.values()),
        "prompt_version": PROMPT_VERSIONS.get("adjudicate", "adjudicate.v1"),
    }


def adjudicate(paper, claims: dict, ranked: Sequence[dict], policy, vendor: Any, *,
               cutoff=None, ledger: CallLedger | None = None, on_prompt=None) -> dict:
    """One call → a verdict per claim, validated against the ids we issued."""
    if not claims.get("claims"):
        return {"stem": paper.stem, "verdicts": [], "background_only": [],
                "pool_adequacy": "unusable", "repairs": {}, "n_repairs": 0,
                "candidates": [], "prompt_version": PROMPT_VERSIONS.get("adjudicate",
                                                                        "adjudicate.v1"),
                "note": "no novelty claims extracted"}

    shown = int(policy.judge.get("max_claims", 3)) * int(
        policy.judge.get("candidates_per_claim", 12))
    candidates = assign_candidate_ids(list(ranked)[: min(shown, int(policy.final_cap))])

    system = contract.ADJUDICATE_SYSTEM
    user = contract.ADJUDICATE_USER.format(
        title=paper.title or f"paper {paper.stem}",
        setting=format_setting(claims["claims"], paper.title),
        claims=_format_claims(claims["claims"]),
        cutoff=(cutoff.date if cutoff is not None and getattr(cutoff, "enforced", False)
                else "the submission date"),
        candidates=format_candidates(candidates),
    )
    if on_prompt is not None:
        on_prompt(paper.stem, f"{system}\n{user}", "adjudicate")

    raw = call_tool_json(
        vendor, contract.ADJUDICATE_TOOL, system, user,
        stage="adjudicate", max_tokens=14000, label=f"novelty[{paper.stem}]", ledger=ledger,
    )
    out = validate_verdicts(raw, claims, candidates, paper.stem)
    out["candidates"] = candidates
    return out


def _format_claims(claims) -> str:
    from novelty_rag.system.claims import format_claims

    return format_claims(claims)
