"""The three LLM steps: the paper's setting, its novelty claims, and their adjudication.

All three are **arm-independent** — properties of the paper and its prior work, not of any
review — so they are paid once per paper and every arm's check reuses them for free. Same
economics as the p01 issue list, and for the same reason: the expensive part of an evaluation
harness should be paid once per paper, never once per arm.

**The validation policy is the substance of this module, not boilerplate.** DeepReviewer's
released prompt states the rule plainly:

    If evidence gate is not met, do not output `supported`; downgrade to `unclear` or
    overlap tags.

Our first implementation inverted it. Every unsupported verdict was repaired *toward*
`novel` — described in the code as "the conservative direction: claim survives" — which
reads as caution and is the opposite of it: absence of evidence became evidence of novelty.
On thin candidate pools it drove 14 of 22 papers to maximum novelty support and flattened
the measure into noise. :func:`validate_verdicts` now enforces the real rule, and every
downgrade is counted so the rate is visible rather than silent.

That function is also what keeps a **second judge** honest: ``bundle.py`` ships these same
prompts to an open-weight DeepReviewer run on Colab, and ``ingest.py`` puts its raw
generations through this module's normalizers and this repair policy. The judge is the
variable; the contract is not.
"""
from __future__ import annotations

from typing import Sequence

from experiments.common.corpus import PaperRecord
from experiments.common.envelope import short_hash
from experiments.common.llm import call_tool_json
from experiments.p01_e2_novelty_gate import PROMPT_VERSIONS
from experiments.p01_e2_novelty_gate.evidence import candidate_ids, format_candidates
from experiments.p01_e2_novelty_gate.schemas import (ADJUDICATE_TOOL, CLAIMS_TOOL, CONFIDENCE,
                                                     DECIDED, VERDICTS)
from experiments.p01_e2_novelty_gate.setting import format_setting

#: How much of the paper the claim extractor reads. DeepReviewer uses
#: Title/Abstract/Introduction/Conclusion; we assemble exactly those.
CLAIM_CONTEXT_CHARS = 16_000
CONCLUSION_CHARS = 4_000

CLAIMS_SYSTEM = """\
You are extracting the novelty claims a paper makes about itself.

You are a transcriber, not a reviewer. Do not judge whether a claim is true, fair, or
important. Do not invent claims the authors did not make.

Extract AT MOST THREE claims — the paper's actual contributions, not a summary of it. If the
paper asserts more, keep the three the authors lead with.

**Exclude performance-only claims.** "We outperform prior work by 4 points" asserts a result,
not a novelty: there is no conceptual intervention for prior work to have anticipated. A
claim qualifies only if it names a mechanism, formulation, task, resource, or finding that is
asserted to be new. List anything you exclude on these grounds so the decision is auditable.

For each claim record:
- the verbatim quote, and where in the paper it came from;
- the **core mechanism** — the thing another paper would have to also do for this claim to be
  anticipated. This is what gets compared, so state it concretely. "A better router" is
  useless; "routes tokens by entropy of the draft model's output distribution" is checkable.
- the setting: task, data regime, model family, and any stated constraint.

Every quote must be copied verbatim from the text you were given."""

CLAIMS_USER = """\
Paper: {title}

{text}

Extract this paper's novelty claims using the submit_novelty_claims tool."""

ADJUDICATE_SYSTEM = """\
You are checking a paper's novelty claims against prior work under a matched-setting gate.

THE COMPARABILITY GATE. A candidate counts as directly comparable to a claim only if all
three hold:
  1. the same task definition,
  2. the same dataset or benchmark,
  3. the same primary evaluation metric.
Model scale, compute budget and architecture family are ordering cues, not gate criteria.

You are given the target paper's own task, datasets and primary metric. Record each of the
three criteria per candidate as "yes", "no", or "unknown". Use "unknown" honestly and often:
you are shown abstracts, and most abstracts do not name their benchmark or their headline
metric. "unknown" means you cannot tell; "no" means you can see it used something different.
Do not guess either way. A candidate counts as comparable when the task matches and neither
other criterion is a positive mismatch.

When a candidate is topically related but fails the gate, put it in background_only with the
reason. It is context; it is never overlap evidence.

THE FOUR VERDICTS.
- "supported" — no directly comparable prior work covers the core mechanism under the
  matched setting.
- "partially_overlapping" — overlap exists AND a clear residual novelty axis remains. Name
  the axis.
- "substantially_overlapped" — directly comparable prior work already covers the core
  mechanism under the matched setting.
- "unclear" — the evidence is insufficient or contradictory, or the claim cannot be mapped
  to a checkable mechanism.

THE RULE THAT GOVERNS ALL FOUR. If the evidence gate is not met, you may NOT answer
"supported". Downgrade to "unclear" or to an overlap tag. "supported" is a positive finding —
it asserts that you looked at directly comparable work and it does not cover this claim. An
empty or off-topic candidate pool does not license it; that situation is "unclear".

Work candidate by candidate before you name a tag. For each of the closest candidates, quote
verbatim from its title or abstract, say what it does, and set the three gate booleans. Then
write your reasoning referring to candidates by id, and only then choose the tag.

Be strict about the setting and generous about wording: two papers describing the same
mechanism in different vocabulary are a match; a paper doing something superficially similar
on a different task or modality is not.

When you return an overlapping verdict, say how the authors should reposition the claim —
the scope bound, the differentiation axis, and revised wording they could actually use.

Judge only against the candidates listed. Do not assert that something is well known without
a candidate to point at."""

ADJUDICATE_USER = """\
Paper: {title}

THE TARGET PAPER'S OWN SETTING (compare candidates against this)
{setting}

CLAIMS TO ADJUDICATE
{claims}

CANDIDATE PRIOR WORK (all published on or before {cutoff})
{candidates}

Adjudicate every claim using the submit_novelty_verdicts tool. Return exactly one verdict per
claim id listed above."""


def claim_context(paper: PaperRecord) -> str:
    """Title + abstract + introduction + conclusion — DeepReviewer's four claim sources."""
    abstract = (paper.abstract() or "").strip()
    body = (paper.body_text() or paper.markdown() or "").strip()

    conclusion = ""
    try:
        from paperlib.sections import extract_sections
        for section in (extract_sections(paper.markdown()) or {}).get("sections", []):
            title = (section.get("title") or "").lower()
            if "conclusion" in title or "discussion" in title:
                conclusion = (section.get("raw") or "")[:CONCLUSION_CHARS]
                break
    except Exception:
        conclusion = ""

    budget = CLAIM_CONTEXT_CHARS - len(abstract) - len(conclusion)
    parts = [f"TITLE: {paper.title}" if paper.title else "",
             f"ABSTRACT\n{abstract}" if abstract else "",
             f"INTRODUCTION AND BODY\n{body[:max(0, budget)]}" if budget > 0 else "",
             f"CONCLUSION\n{conclusion}" if conclusion else ""]
    return "\n\n".join(p for p in parts if p)


def extract_claims(paper: PaperRecord, vendor, *, max_tokens: int = 4000) -> dict:
    """One call → at most three novelty claims, with ids assigned here."""
    return normalize_claims(call_tool_json(
        vendor, CLAIMS_TOOL, CLAIMS_SYSTEM,
        CLAIMS_USER.format(title=paper.title or f"paper {paper.stem}",
                           text=claim_context(paper)),
        max_tokens=max_tokens, label=f"claims[{paper.stem}]",
    ), paper)


def normalize_claims(raw: dict, paper: PaperRecord) -> dict:
    """A raw model answer → the stored claims record, with ids assigned by us.

    Split out of :func:`extract_claims` because the answer does not always arrive from a tool
    call: the DeepReviewer notebook asks an open-weight model for the same object as plain
    JSON. Both judges must produce the same record shape, or their gates are not comparable —
    and in particular the ``C01…`` ids must be assigned *here* in both paths, since every
    later step matches verdicts against them.
    """
    claims = []
    for i, item in enumerate(raw.get("claims") or [], start=1):
        if not isinstance(item, dict) or not (item.get("claim") or "").strip():
            continue
        claims.append({
            "claim_id": f"C{i:02d}",
            "quote": (item.get("quote") or "").strip(),
            "source_hint": (item.get("source_hint") or "").strip(),
            "claim": item["claim"].strip(),
            "core_mechanism": (item.get("core_mechanism") or "").strip(),
            "claimed_gain": (item.get("claimed_gain") or "").strip(),
            "claim_type": item.get("claim_type"),
            "strength": item.get("strength"),
            "setting": (item.get("setting") or "").strip(),
            "quote_verified": _quote_verified(item.get("quote"), paper),
        })
    return {
        "stem": paper.stem,
        "claims": claims,
        "excluded_performance_only": [s for s in (raw.get("excluded_performance_only") or [])
                                      if isinstance(s, str) and s.strip()],
        "claims_nothing_new": bool(raw.get("claims_nothing_new")),
        "n_claims": len(claims),
        "quote_verified_rate": (sum(c["quote_verified"] for c in claims) / len(claims)
                                if claims else None),
        "prompt_version": PROMPT_VERSIONS["claims"],
        "input_hash": short_hash(claim_context(paper), 16),
    }


def _quote_verified(quote: str | None, paper: PaperRecord) -> bool:
    """Is the quote really in the paper? Same tolerance the evidence ledger verifies with."""
    if not quote or not quote.strip():
        return False
    from paperlib.textmatch import contains
    return contains(quote, paper.markdown())


def format_claims(claims: Sequence[dict]) -> str:
    return "\n\n".join(
        f"[{c['claim_id']}] ({c.get('claim_type')}, {c.get('strength')}) {c['claim']}\n"
        f"    core mechanism: {c.get('core_mechanism') or '(unstated)'}\n"
        f"    setting: {c.get('setting') or '(unstated)'}"
        for c in claims)


def adjudicate(paper: PaperRecord, claims: dict, pool: dict, setting: dict, vendor,
               *, max_tokens: int = 14000) -> dict:
    """One call → a verdict per claim, validated against the ids we issued.

    ``max_tokens`` is generous because the output is: per claim, up to three candidate
    comparisons each carrying a verbatim quote, plus reasoning and a repositioning
    paragraph. Truncation here is the dominant failure mode and it surfaces as an
    unterminated string rather than as a missing field.
    """
    if not claims.get("claims"):
        return {"stem": paper.stem, "verdicts": [], "background_only": [],
                "pool_adequacy": "unusable", "repairs": {}, "n_repairs": 0,
                "prompt_version": PROMPT_VERSIONS["adjudicate"],
                "note": "no novelty claims extracted"}

    raw = call_tool_json(
        vendor, ADJUDICATE_TOOL, ADJUDICATE_SYSTEM,
        ADJUDICATE_USER.format(title=paper.title or f"paper {paper.stem}",
                               setting=format_setting(setting),
                               claims=format_claims(claims["claims"]),
                               cutoff=pool.get("cutoff", "the submission date"),
                               candidates=format_candidates(pool)),
        max_tokens=max_tokens, label=f"novelty[{paper.stem}]",
    )
    return validate_verdicts(raw, claims, pool, paper.stem)


def _comparable(comparison: dict) -> bool:
    """DeepReviewer's three criteria, over evidence that is often silent on two of them.

    The task must positively match, and neither the dataset nor the metric may positively
    *mismatch*. An ``unknown`` does not block: we show the judge abstracts, and an abstract
    naming its benchmark is the exception. Requiring three ``yes``es against that evidence
    made the gate unsatisfiable — every claim on the trial corpus came back ``unclear`` — so
    it measured our metadata rather than the papers. A positive mismatch still blocks, which
    is the part of the rule that does the work.

    :func:`gate_basis` records which of the two it was, so a verdict resting on unconfirmed
    criteria is never silently equated with a fully confirmed one.
    """
    if comparison.get("task_match") != "yes":
        return False
    return (comparison.get("dataset_match") != "no"
            and comparison.get("metric_match") != "no")


def gate_basis(comparison: dict) -> str:
    """``full`` when all three criteria are confirmed, ``partial`` when some are unknown."""
    if all(comparison.get(k) == "yes"
           for k in ("task_match", "dataset_match", "metric_match")):
        return "full"
    return "partial"


def validate_verdicts(raw: dict, claims: dict, pool: dict, stem: str) -> dict:
    """Repair the verdict set against the ids we issued, enforcing the conservative rule.

    Every repair moves in the direction DeepReviewer specifies — *away* from `supported`,
    never toward it — and is counted, so a judge that starts drifting shows up as a number.

    Public because the DeepReviewer notebook's ``ingest`` runs its raw generations through
    this exact function. The repair policy *is* the contract, so a second judge that skipped
    it would produce verdicts that look like the first judge's and are not.
    """
    expected = [c["claim_id"] for c in claims["claims"]]
    known = candidate_ids(pool)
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
        dropped = len(item.get("comparisons") or []) - len(comparisons)
        repairs["hallucinated_candidate"] += dropped

        verdict = item.get("verdict")
        if verdict not in VERDICTS:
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
        # "supported" is a positive finding: it asserts that directly comparable work was
        # examined and does not cover the claim. No comparable work examined, no finding.
        elif verdict == "supported" and not matched:
            repairs["downgraded_supported_no_evidence"] += 1
            verdict = "unclear"
        # "partially_overlapping" requires an explicit residual novelty axis by definition.
        elif verdict == "partially_overlapping" and not (item.get("residual_novelty") or "").strip():
            repairs["downgraded_partial_no_residual"] += 1
            verdict = "substantially_overlapped"

        confidence = item.get("confidence")
        by_id[cid] = {
            "claim_id": cid,
            "comparisons": comparisons,
            "n_comparable": len(matched),
            # Derived from what was *examined*, not from what covered the claim: a
            # `supported` verdict has no covering candidate by definition, and reporting its
            # basis as "none" would erase the comparable work that licensed it.
            "gate_basis": ("full" if any(gate_basis(c) == "full" for c in matched)
                           else ("partial" if matched else "none")),
            "reasoning": item.get("reasoning", ""),
            "verdict": verdict,
            "residual_novelty": item.get("residual_novelty", ""),
            "confidence": confidence if confidence in CONFIDENCE else "low",
            "required_repositioning": item.get("required_repositioning", ""),
            "evidence_ids": [c["candidate_id"] for c in covering] or
                            [c["candidate_id"] for c in matched],
        }

    for cid in expected:
        if cid not in by_id:
            repairs["missing"] += 1
            by_id[cid] = {"claim_id": cid, "comparisons": [], "n_comparable": 0,
                          "reasoning": "", "verdict": "unclear", "residual_novelty": "",
                          "confidence": "low", "required_repositioning": "",
                          "evidence_ids": [], "gate_basis": "none"}

    background = [b for b in (raw.get("background_only") or [])
                  if isinstance(b, dict) and b.get("candidate_id") in known]

    return {
        "stem": stem,
        "verdicts": [by_id[cid] for cid in expected],
        "background_only": background,
        "pool_adequacy": raw.get("pool_adequacy"),
        "repairs": repairs,
        "n_repairs": sum(repairs.values()),
        "prompt_version": PROMPT_VERSIONS["adjudicate"],
    }


def support(claims: dict, verdicts: dict) -> dict:
    """How much of the paper's novelty survived contact with prior work.

    ``novelty_support`` is over **decided** claims only — `unclear` is excluded from both
    numerator and denominator, because it is a statement about our evidence rather than about
    the paper. That makes ``assessable`` the number to check first: a paper whose claims are
    all `unclear` has no support value at all, rather than a misleadingly perfect one.
    """
    counts = {v: 0 for v in VERDICTS}
    for verdict in verdicts.get("verdicts", []):
        tag = verdict.get("verdict", "unclear")
        counts[tag] = counts.get(tag, 0) + 1

    decided = sum(counts[t] for t in DECIDED)
    n_claims = claims.get("n_claims", 0)
    return {
        "n_claims": n_claims,
        "counts": counts,
        "n_decided": decided,
        "n_unclear": counts["unclear"],
        "unclear_rate": (counts["unclear"] / n_claims) if n_claims else None,
        # Reported over decided claims only; None when nothing was decidable.
        "novelty_support": ((counts["supported"] + 0.5 * counts["partially_overlapping"])
                            / decided) if decided else None,
        "overlap_rate": (counts["substantially_overlapped"] / decided) if decided else None,
        "assessable": decided > 0,
        "pool_adequacy": verdicts.get("pool_adequacy"),
        "n_candidates": None,
    }
