"""Stage 9b Pass B — all 7 dimensions in one call, each citing the evidence ledger.

What changed and why, in one paragraph: the previous backend ran seven Claude Agent SDK
agents, each over its own rendering of the paper. Measured on this corpus those seven
renderings were 62-81% byte-identical and totalled ~159k tokens per paper where ~31k would
do, and no section was omitted for all seven dimensions in more than one paper — so the
per-dimension tailoring bought a 20-38% delta at 5.2x the input. Papers here are 17-59k
tokens against a 1M window, so the split was never solving a capacity problem: it bought
specialization by varying the *context*, which is the one lever that multiplies cost, when
specialization is a *prompt* property that costs nothing.

So: one context, one call, seven scores — and every score must cite ledger ids whose quotes
were verified against the paper. ``tools.GROUNDED_SCORE_TOOL`` extends the reason-before-score
ordering ``SCORE_TOOL`` already used by one stage: **ids, then rationale, then number**.

Context order is deliberate. Long stable material first, short varying instruction last —
which is both the lost-in-the-middle mitigation (the paper card is at the head, the ledger at
the tail, bulk prose in the middle where dilution is cheapest) and the shape a prefix cache
wants. Omitted sections appear as *visible stubs*: the model always sees the paper's complete
table of contents and is told exactly what it was not shown, so it can never penalize a paper
for an ablation that was merely withheld from it.
"""
from __future__ import annotations

import logging
from typing import Any, Sequence

from review_pipeline.infra.tools import (
    DIMENSIONS,
    grounded_score_tool,
    SCORE_SCALE_GUIDE,
    _DIMENSION_DESCRIPTIONS,
)
from review_pipeline.modules.shared.utils import build_related_work_context, call_tool_json
from review_pipeline.modules.understanding import context as ctx_mod
from review_pipeline.modules.understanding import ledger as ledger_mod
from review_pipeline.modules.understanding.rubric import DIMENSION_ANCHORS

logger = logging.getLogger(__name__)

# The rendering primitives moved to `context.py` when the `agents` backend needed the same
# operation with a per-dimension section recipe. Re-exported so this module's public surface
# (used by `score_one.py` and the experiments harness) is unchanged.
BODY_BUDGET_CHARS = ctx_mod.BODY_BUDGET_CHARS
render_body = ctx_mod.render_body
_paper_card = ctx_mod.paper_card
_reference_facts = ctx_mod.reference_facts


_SYSTEM = (
    "You are a meticulous peer reviewer for top ML/CS venues. You are scoring ONE paper on "
    "{n_dims} quality {dim_word}.\n\n"
    "{scale}\n\n"
    "You are given the paper, an evidence ledger, and per-dimension anchors. The ledger is "
    "the checkable part: every record was extracted from this paper and its quote was "
    "verified character-for-character against the source. Records marked [UNVERIFIED QUOTE] "
    "could not be located — treat them with suspicion. Records of kind 'absence' record "
    "something the paper does NOT contain, and were each corroborated against the full text.\n\n"
    "For every dimension, in this order: name the ledger record ids you are relying on, "
    "write the rationale that reads them, then choose the score the rationale implies. Cite "
    "ids inline as [E007]. Never invent an id. If the ledger carries nothing bearing on a "
    "dimension, cite nothing and say so — the scale reserves 5 for exactly that.\n\n"
    "Sections shown as '[not shown in full — …]' exist in the paper but were not included "
    "here. Do not treat them as missing content; the ledger records named in the stub stand "
    "in for them.\n\n"
    "You must NOT use this paper's peer reviews, ratings, rebuttals or accept/reject "
    "decision. Score on merits only."
)


def resolve_dimensions(dimensions: Sequence[str] | None) -> list[str]:
    """Normalize a requested dimension subset to ``DIMENSIONS`` order, validating names.

    Canonical order matters beyond tidiness: it makes the rendered context and the cache key
    independent of the order the caller happened to list dimensions in, so
    ``--dimensions clarity_of_writing,originality`` and the reverse are the same run.
    """
    if dimensions is None:
        return list(DIMENSIONS)
    wanted = [str(d).strip() for d in dimensions if str(d).strip()]
    unknown = [d for d in wanted if d not in DIMENSIONS]
    if unknown:
        raise ValueError(
            f"unknown dimension(s) {unknown}; expected from {list(DIMENSIONS)}"
        )
    if not wanted:
        raise ValueError("no dimensions requested")
    return [d for d in DIMENSIONS if d in set(wanted)]


def build_context(
    paper_sections: dict,
    ledger: dict,
    summaries: dict | None = None,
    dimensions: Sequence[str] | None = None,
) -> str:
    """The user message: card, body, related work, ledger — then the dimension anchors.

    Everything up to the anchors is identical for every dimension by construction, because they
    are all answered in one call. That is the whole cost argument. When ``dimensions`` is a
    subset, only those anchors are included — the body is unchanged, so a single-dimension run
    here costs nearly the same as all seven. (That asymmetry is the point of comparing this
    backend against ``agents``, where a single-dimension run costs a seventh.)
    """
    dims = resolve_dimensions(dimensions)
    related = build_related_work_context(summaries or {})
    anchors = "\n\n".join(
        f"### {dim}\n{_DIMENSION_DESCRIPTIONS[dim].splitlines()[0]}\n{DIMENSION_ANCHORS[dim]}\n"
        f"ledger records tagged for this dimension: "
        f"{', '.join(ledger_mod.relevant_ids(ledger, dim)) or '(none)'}"
        for dim in dims
    )
    listed = ", ".join(dims)
    return "\n\n".join(filter(None, [
        _paper_card(paper_sections),
        "=== PAPER ===",
        render_body(paper_sections, ledger),
        related.strip() or None,
        "=== EVIDENCE LEDGER ===",
        ledger_mod.format_ledger(ledger),
        "=== DIMENSION ANCHORS ===",
        anchors,
        f"Now call submit_grounded_scores for exactly these {len(dims)} dimension(s): {listed}.",
    ]))


def _audit(payload: dict, ledger: dict, dimensions: Sequence[str] | None = None) -> dict:
    """Resolve every citation against the ledger. A score citing nothing verifiable is
    reported as ungrounded — it is not silently rewritten.

    The resolution itself is :func:`ledger.audit_citations`, shared with the ``agents``
    backend so ``grounded`` and ``defaulted`` mean the same thing in both artifacts.
    """
    out: dict[str, dict] = {}
    for dim in resolve_dimensions(dimensions):
        entry = payload.get(dim) if isinstance(payload, dict) else None
        entry = entry if isinstance(entry, dict) else {}
        out[dim] = ledger_mod.audit_citations(
            ledger,
            cited_ids=entry.get("cited_record_ids"),
            rationale=entry.get("rationale"),
            score=entry.get("score"),
            missing_rationale="(no rationale returned)",
        )
    return out


def score_paper_grounded(
    paper_sections: dict,
    summaries: dict,
    vendor: Any,
    paper_md: str,
    ledger: dict | None = None,
    dimensions: Sequence[str] | None = None,
) -> tuple[dict, dict, dict, int]:
    """``(scores, judgments, ledger, context_chars)`` — the dimensions, their audit trail, the
    evidence, and the size of the context they were judged from.

    ``scores`` keeps the exact ``{dim: {rationale, score}}`` shape every consumer expects, so
    nothing downstream changes. ``dimensions`` defaults to all 7; a subset scores only those and
    returns only those keys, so a caller can never mistake an unrequested dimension's default
    for a real judgment.

    ``context_chars`` is returned rather than left for the caller to recompute: ``scorer`` used
    to call :func:`build_context` a second time purely to measure it, re-rendering up to the
    full 170k-char body on every scored paper.
    """
    dims = resolve_dimensions(dimensions)
    if ledger is None:
        ledger = ledger_mod.build_ledger(paper_md, paper_sections, vendor)

    system = _SYSTEM.format(
        scale=SCORE_SCALE_GUIDE,
        n_dims=len(dims),
        dim_word="dimension" if len(dims) == 1 else "dimensions",
    )
    user = build_context(paper_sections, ledger, summaries, dimensions=dims)
    logger.info("[scorer] one context, %d chars, %d ledger records, %d dimension(s)",
                len(user), len(ledger.get("records", [])), len(dims))

    payload = call_tool_json(vendor, grounded_score_tool(dims), system, user,
                             max_tokens=8192, thinking=False)
    judgments = _audit(payload if isinstance(payload, dict) else {}, ledger, dimensions=dims)
    scores = {d: {"rationale": j["rationale"], "score": j["score"]} for d, j in judgments.items()}

    grounded = sum(1 for j in judgments.values() if j["grounded"])
    invented = sum(len(j["invented_ids"]) for j in judgments.values())
    logger.info("[scorer] %d/%d dimensions grounded in verified evidence; %d invented ids",
                grounded, len(dims), invented)
    return scores, judgments, ledger, len(user)
