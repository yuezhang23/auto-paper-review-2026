"""The two LLM steps: extract the paper's novelty claims, then adjudicate them.

Both are **arm-independent** — they are properties of the paper and its prior work, not of
any review — so they are computed once and every arm's check reuses them for free. That is
the same economics as the p01 issue list, and for the same reason: the expensive part of an
evaluation harness should be paid once per paper, never once per arm.

Claim ids are assigned here (``C01``…), and every verdict is validated against them: a
missing claim is injected as ``unjudged`` rather than dropped, an unknown id is discarded,
and a ``matched_ids`` entry naming a candidate that is not in the pool is stripped. All four
repairs are counted and reported as protocol health. A judge that starts hallucinating
citations shows up as a number instead of as quietly wrong output.
"""
from __future__ import annotations

from typing import Sequence

from experiments.common.corpus import PaperRecord
from experiments.common.envelope import short_hash
from experiments.common.llm import call_tool_json
from experiments.p01_e2_novelty_gate import PROMPT_VERSIONS
from experiments.p01_e2_novelty_gate.evidence import candidate_ids, format_candidates
from experiments.p01_e2_novelty_gate.schemas import ADJUDICATE_TOOL, CLAIMS_TOOL, VERDICTS

#: How much of the paper the claim extractor reads. Novelty claims live in the abstract,
#: introduction and contribution list; feeding the whole paper costs tokens and invites the
#: model to synthesize claims the authors never made.
CLAIM_CONTEXT_CHARS = 14000

CLAIMS_SYSTEM = """\
You are extracting the novelty claims a paper makes about itself.

You are a transcriber, not a reviewer. Do not judge whether a claim is true, fair, or
important. Do not add claims the authors did not make. If the paper only says its method
"works well", that is a performance claim, not a novelty claim — leave it out.

A novelty claim asserts that something here is new: a first, an improvement over prior work,
a unification, or a simplification. Look for "we are the first", "unlike prior work", "in
contrast to existing approaches", "we introduce", "novel", and the contribution list.

For each claim, record the setting it is made in — task, data regime, model family, and any
stated constraint. The setting is the crux: a claim of the form "first method to do X" is
refuted only by prior work that also does X *under comparable conditions*. Write the setting
precisely enough that someone else could decide whether another paper matches it.

Every quote must be copied verbatim from the text you were given."""

CLAIMS_USER = """\
Paper: {title}

{text}

Extract this paper's novelty claims using the submit_novelty_claims tool."""

ADJUDICATE_SYSTEM = """\
You are checking a paper's novelty claims against prior work, in matched settings.

For each claim you have the claim, the setting it is made in, and a pool of candidate prior
works with titles and abstracts. Decide, per claim:

- "anticipated" — a listed work already does this, in a setting that matches. Matching means
  the same task and a comparable data regime and model family; it does not require identical
  numbers. This verdict requires you to name the work.
- "narrowed" — the claim is true only because of a restriction the paper does not foreground.
  A listed work does the general thing; the paper's claim survives only under its extra
  condition. Name the work.
- "novel" — no listed work does this in a matched setting.

Be strict about the setting and generous about wording. Two papers that describe the same
mechanism in different vocabulary are a match. A paper doing something superficially similar
on a different task, modality, or scale is not — say "adjacent" in setting_match and, unless
the claim itself is setting-independent, return "novel".

Judge only against the candidates listed. You have no other knowledge of the literature for
this purpose; do not assert that something is well known without a candidate to point at. If
the pool contains nothing close to a claim, that claim is "novel" with setting_match
"none_close" — and if that is true of most claims, say the pool is "thin".

Write your reasoning before choosing each verdict."""

ADJUDICATE_USER = """\
Paper: {title}

CLAIMS
{claims}

CANDIDATE PRIOR WORK
{candidates}

Adjudicate every claim using the submit_novelty_verdicts tool. Return exactly one verdict per
claim id listed above."""


def claim_context(paper: PaperRecord) -> str:
    """Abstract + the front of the body — where novelty claims live."""
    abstract = (paper.abstract() or "").strip()
    body = (paper.body_text() or paper.markdown() or "").strip()
    budget = CLAIM_CONTEXT_CHARS - len(abstract)
    head = body[:max(0, budget)]
    parts = [p for p in (f"ABSTRACT\n{abstract}" if abstract else "", head) if p]
    return "\n\n".join(parts)


def extract_claims(paper: PaperRecord, vendor, *, max_tokens: int = 4000) -> dict:
    """One call → the paper's novelty claims, with ids assigned here."""
    raw = call_tool_json(
        vendor, CLAIMS_TOOL, CLAIMS_SYSTEM,
        CLAIMS_USER.format(title=paper.title or f"paper {paper.stem}",
                           text=claim_context(paper)),
        max_tokens=max_tokens, label=f"claims[{paper.stem}]",
    )
    claims = []
    for i, item in enumerate(raw.get("claims") or [], start=1):
        if not isinstance(item, dict) or not (item.get("claim") or "").strip():
            continue
        claims.append({
            "claim_id": f"C{i:02d}",
            "quote": (item.get("quote") or "").strip(),
            "claim": item["claim"].strip(),
            "claim_type": item.get("claim_type"),
            "strength": item.get("strength"),
            "setting": (item.get("setting") or "").strip(),
            "quote_verified": _quote_verified(item.get("quote"), paper),
        })
    return {
        "stem": paper.stem,
        "claims": claims,
        "claims_nothing_new": bool(raw.get("claims_nothing_new")),
        "n_claims": len(claims),
        "quote_verified_rate": (sum(c["quote_verified"] for c in claims) / len(claims)
                                if claims else None),
        "prompt_version": PROMPT_VERSIONS["claims"],
        "input_hash": short_hash(claim_context(paper), 16),
    }


def _quote_verified(quote: str | None, paper: PaperRecord) -> bool:
    """Is the quote really in the paper? Same tolerance as the p01 coverage protocol."""
    if not quote or not quote.strip():
        return False
    from experiments.p01_e1_issue_coverage.textmatch import contains
    return contains(quote, paper.markdown())


def format_claims(claims: Sequence[dict]) -> str:
    return "\n\n".join(
        f"[{c['claim_id']}] ({c.get('claim_type')}, {c.get('strength')}) {c['claim']}\n"
        f"    setting: {c.get('setting') or '(unstated)'}"
        for c in claims)


def adjudicate(paper: PaperRecord, claims: dict, pool: dict, vendor,
               *, max_tokens: int = 6000) -> dict:
    """One call → a verdict per claim, validated against the ids we issued."""
    if not claims.get("claims"):
        return {"stem": paper.stem, "verdicts": [], "pool_adequacy": "unusable",
                "repairs": {}, "prompt_version": PROMPT_VERSIONS["adjudicate"],
                "note": "no novelty claims extracted"}

    raw = call_tool_json(
        vendor, ADJUDICATE_TOOL, ADJUDICATE_SYSTEM,
        ADJUDICATE_USER.format(title=paper.title or f"paper {paper.stem}",
                               claims=format_claims(claims["claims"]),
                               candidates=format_candidates(pool)),
        max_tokens=max_tokens, label=f"novelty[{paper.stem}]",
    )
    return _validate(raw, claims, pool, paper.stem)


def _validate(raw: dict, claims: dict, pool: dict, stem: str) -> dict:
    """Repair the verdict set against the ids we issued, counting every repair."""
    expected = [c["claim_id"] for c in claims["claims"]]
    known_candidates = candidate_ids(pool)
    repairs = {"unknown_claim_id": 0, "duplicate": 0, "missing": 0,
               "invalid_verdict": 0, "hallucinated_candidate": 0}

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
        verdict = item.get("verdict")
        if verdict not in VERDICTS:
            repairs["invalid_verdict"] += 1
            verdict = "novel"               # the conservative direction: claim survives
        matched = [m for m in (item.get("matched_ids") or []) if isinstance(m, str)]
        clean = [m for m in matched if m in known_candidates]
        repairs["hallucinated_candidate"] += len(matched) - len(clean)
        if verdict in ("anticipated", "narrowed") and not clean:
            # A verdict against the paper with nothing to point at is not evidence.
            repairs["hallucinated_candidate"] += 1
            verdict = "novel"
        by_id[cid] = {
            "claim_id": cid,
            "reasoning": item.get("reasoning", ""),
            "setting_match": item.get("setting_match"),
            "verdict": verdict,
            "matched_ids": clean,
            "evidence": item.get("evidence", ""),
        }

    for cid in expected:
        if cid not in by_id:
            repairs["missing"] += 1
            by_id[cid] = {"claim_id": cid, "reasoning": "", "setting_match": None,
                          "verdict": "unjudged", "matched_ids": [], "evidence": ""}

    return {
        "stem": stem,
        "verdicts": [by_id[cid] for cid in expected],
        "pool_adequacy": raw.get("pool_adequacy"),
        "repairs": repairs,
        "n_repairs": sum(repairs.values()),
        "prompt_version": PROMPT_VERSIONS["adjudicate"],
    }


def support(claims: dict, verdicts: dict) -> dict:
    """How much of the paper's novelty survived contact with prior work.

    ``novelty_support`` is the fraction of claims that held up, crediting a ``narrowed``
    claim half — it survived, but only under a caveat the paper does not make. Claims the
    judge could not reach are excluded from the denominator rather than counted either way.
    """
    counts = {v: 0 for v in (*VERDICTS, "unjudged")}
    for verdict in verdicts.get("verdicts", []):
        counts[verdict.get("verdict", "unjudged")] = \
            counts.get(verdict.get("verdict", "unjudged"), 0) + 1
    judged = counts["novel"] + counts["narrowed"] + counts["anticipated"]
    return {
        "n_claims": claims.get("n_claims", 0),
        "counts": counts,
        "n_judged": judged,
        "novelty_support": ((counts["novel"] + 0.5 * counts["narrowed"]) / judged
                            if judged else None),
        "anticipated_rate": (counts["anticipated"] / judged) if judged else None,
        "pool_adequacy": verdicts.get("pool_adequacy"),
        "n_candidates": None,
    }
