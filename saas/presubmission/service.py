"""The pre-submission triage gate — five failure modes, pass/fail + an actionable flag each.

Runs synchronously in the request (no job queue): it skips related-work search entirely and
reuses the same evidence ledger the 7-dimension scorer builds
(:mod:`paperlib.scoring.ledger`), so it answers in well under a minute — meant to be cheap
feedback before a user commits to (and waits on) a full review.

Follows ``.claude/skills/presubmission-check/SKILL.md`` for what each check means; this module
only wires the ledger + the tool call, the same split ``paperlib/scoring/scorer.py`` uses
between rubric/context (prompt content) and the calling code (mechanics).
"""
from __future__ import annotations

import time

from paperlib.clients import LLMVendor
from paperlib.scoring import context as ctx_mod
from paperlib.scoring import ledger as ledger_mod
from paperlib.utils import call_tool_json

from saas import usage

CHECKS: tuple[str, ...] = (
    "unclear_contribution",
    "weak_method_description",
    "disconnected_results",
    "overstated_conclusions",
    "poor_reviewer_readability",
)

_SYSTEM = (
    "You are triaging a paper for five common submission-readiness problems BEFORE a full "
    "peer review — you are not scoring quality or novelty. You are given the paper and its "
    "evidence ledger, the same checkable evidence a reviewer would use: every quote was "
    "located character-for-character in the paper. For each of the five checks, decide pass "
    "or fail. On a fail, give one actionable sentence the author could act on, and cite the "
    "ledger record ids ([E007]) the verdict rests on. Never invent an id. A paper can fail "
    "every check here and still be original and sound work — these are five narrow, "
    "mechanical checks, not a quality judgment."
)

_CHECK_SCHEMA = {
    "type": "object",
    "required": ["check", "passed", "flag", "cited_record_ids"],
    "properties": {
        "check": {"type": "string", "enum": list(CHECKS)},
        "passed": {"type": "boolean"},
        "flag": {
            "type": ["string", "null"],
            "description": "One actionable sentence on failure; null when passed=true.",
        },
        "cited_record_ids": {"type": "array", "items": {"type": "string"}},
    },
}

PRESUBMISSION_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_presubmission_checks",
        "description": (
            "Submit pass/fail verdicts for all five pre-submission checks, in this order: "
            f"{', '.join(CHECKS)}."
        ),
        "parameters": {
            "type": "object",
            "required": ["checks"],
            "properties": {
                "checks": {"type": "array", "minItems": 5, "maxItems": 5, "items": _CHECK_SCHEMA}
            },
        },
    },
}


def run_presubmission_check(
    paper_md: str,
    vendor: LLMVendor,
    *,
    user_id: str | None = None,
    paper_id: str | None = None,
) -> dict:
    """Returns ``{"checks": [...], "ledger_stats": {...}}``."""
    from paperlib.sections import extract_sections

    sections = extract_sections(paper_md)
    ledger = ledger_mod.build_ledger(paper_md, sections, vendor)

    user = "\n\n".join([
        ctx_mod.paper_card(sections),
        "=== PAPER ===",
        ctx_mod.render_body(sections, ledger),
        "=== EVIDENCE LEDGER ===",
        ledger_mod.format_ledger(ledger),
        "Now call submit_presubmission_checks for all five checks.",
    ])

    start = time.monotonic()
    payload = call_tool_json(vendor, PRESUBMISSION_TOOL, _SYSTEM, user, max_tokens=2048, thinking=False)
    latency_ms = int((time.monotonic() - start) * 1000)

    known_ids = {r["id"] for r in ledger.get("records", [])}
    checks = payload.get("checks", []) if isinstance(payload, dict) else []
    for check in checks:
        check["cited_record_ids"] = [i for i in (check.get("cited_record_ids") or []) if i in known_ids]

    usage.log_usage_event(
        feature="presubmission", stage="check", vendor=vendor.provider, model=vendor.model,
        tokens_in=len(user) // 4, tokens_out=len(str(payload)) // 4, latency_ms=latency_ms,
        user_id=user_id, paper_id=paper_id,
    )
    return {"checks": checks, "ledger_stats": ledger.get("stats", {})}
