"""Stage 9b — dimensional quality scoring. The pipeline, its router, and the default backend.

Scoring is a two-pass pipeline over one paper. Read the package in this order:

===============================================================================================
  stage 0   ``rubric``       the fixed vocabulary: what a section *is* (``section_role``), how
                             Pass A shards the paper (``SHARDS``), and what each 1-10 band
                             means for each dimension (``DIMENSION_ANCHORS``). No LLM, no I/O.
                                       │
  stage 1   ``context``      the paper rendered for a judge: title card, body (each section
                             raw / a visible stub / omitted), reference facts. Shared verbatim
                             by both backends, which is what makes their contexts comparable.
                                       │
  stage 2   ``ledger``       **Pass A** — read the paper once into checkable evidence. Every
                             record pins a fact to a verbatim quote located character-for-
                             character in the markdown, so a hallucinated quote is caught
                             before any judgment reads it. Built once per paper and shared.
                                       │
  stage 3   **Pass B** — judge, citing ledger ids. Two interchangeable backends:
                             │
              ``grounded``   *this module, the default* — one context, one structured call,
                             every requested dimension answered together.
                             │
            ``agent_scorer`` one autonomous Agent SDK agent per dimension, run in parallel,
                             each configured from ``.claude/scoring-agents/``.
                                       │
  audit     ``ledger.audit_citations`` resolves every citation for whichever backend ran, so
            ``grounded`` and ``defaulted`` mean the same thing in both artifacts.
===============================================================================================

``docs/scoring-redesign.md`` records why ``grounded`` is the default: rendering seven
per-dimension contexts cost about 5x the input of one shared context for tailoring that was
62-81% byte-identical, on papers of 17-59k tokens against a 1M window. The split was never
solving a capacity problem — it bought specialization by varying the *context*, the one lever
that multiplies cost, when specialization is a *prompt* property that is free.

``agent_scorer`` is kept because it does two things this backend structurally cannot: it makes
per-dimension context an experimental variable, and it lets only the two prior-art dimensions
hold web tools. It is also cheaper for a **single dimension** — one agent, versus re-sending
the whole paper — so it is the right backend for iterating on one dimension's rubric.

Select with ``backend=`` or ``SCORE_BACKEND`` (default ``grounded``).

Both backends accept a ``dimensions`` subset and return **only** the requested keys. Nothing
pads a missing dimension with a neutral 5, because a defaulted score that looks like a judgment
is the failure mode that silently corrupts an aggregate.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Sequence, TypedDict

from review_pipeline.infra.tools import (
    DIMENSION_DESCRIPTIONS,
    DIMENSIONS,  # re-exported for main.py / eval
    SCORE_SCALE_GUIDE,
    grounded_score_tool,
)
from review_pipeline.modules.shared.utils import build_related_work_context, call_tool_json
from review_pipeline.modules.understanding import agent_scorer
from review_pipeline.modules.understanding import context as ctx_mod
from review_pipeline.modules.understanding import ledger as ledger_mod
from review_pipeline.modules.understanding.agent_scorer import DIMENSION_LABELS
from review_pipeline.modules.understanding.rubric import DIMENSION_ANCHORS

logger = logging.getLogger(__name__)

BACKENDS = ("grounded", "agents")
DEFAULT_BACKEND = "grounded"


class DimensionEntry(TypedDict):
    rationale: str
    score: int


class DimensionScores(TypedDict, total=False):
    """The 7 dimensions. ``total=False`` because a subset run returns only what was asked for."""

    originality: DimensionEntry
    importance_of_research_question: DimensionEntry
    claims_well_supported: DimensionEntry
    soundness_of_experiments: DimensionEntry
    clarity_of_writing: DimensionEntry
    value_to_research_community: DimensionEntry
    contextualization_relative_to_prior_work: DimensionEntry


def resolve_backend(backend: str | None = None) -> str:
    name = (backend or os.getenv("SCORE_BACKEND") or DEFAULT_BACKEND).strip().lower()
    if name not in BACKENDS:
        raise ValueError(f"unknown scoring backend {name!r}; expected one of {list(BACKENDS)}")
    return name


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
        raise ValueError(f"unknown dimension(s) {unknown}; expected from {list(DIMENSIONS)}")
    if not wanted:
        raise ValueError("no dimensions requested")
    return [d for d in DIMENSIONS if d in set(wanted)]


# ══ Pass B, backend `grounded` — every requested dimension in one call ══════════════════════
#
# Context order is deliberate: long stable material first, short varying instruction last.
# That is both the lost-in-the-middle mitigation (the paper card at the head, the dense ledger
# at the recency-privileged tail, bulk prose in the middle where dilution is cheapest) and the
# shape a prefix cache wants. Omitted sections appear as *visible stubs*, so the model always
# sees the paper's complete table of contents and can never penalize a paper for an ablation
# that was merely withheld from it.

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
        f"### {dim}\n{DIMENSION_DESCRIPTIONS[dim].splitlines()[0]}\n{DIMENSION_ANCHORS[dim]}\n"
        f"ledger records tagged for this dimension: "
        f"{', '.join(ledger_mod.relevant_ids(ledger, dim)) or '(none)'}"
        for dim in dims
    )
    listed = ", ".join(dims)
    return "\n\n".join(filter(None, [
        ctx_mod.paper_card(paper_sections),
        "=== PAPER ===",
        ctx_mod.render_body(paper_sections, ledger),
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

    ``tools.grounded_score_tool(dims)`` builds the schema per call, restricted to the requested
    dimensions — listing all 7 as required when one was asked for makes the model invent the
    other six — and enforces the ordering **ids → rationale → score**.

    ``context_chars`` is returned rather than left for the caller to recompute: the router used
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


# ══ The router ══════════════════════════════════════════════════════════════════════════════

def score_paper_detailed(
    paper_sections: dict,
    summaries: dict,
    vendor: Any = None,
    *,
    paper_md: str = "",
    ledger: dict | None = None,
    dimensions: Sequence[str] | None = None,
    backend: str | None = None,
    variant: str = "default",
    agent_vendor: str | None = None,
) -> tuple[DimensionScores, dict, dict, dict]:
    """``(scores, judgments, ledger, run_info)`` from the selected backend.

    ``judgments`` is the citation audit per dimension (resolved ids, invented ids, whether the
    judgment is grounded in a verified quote, whether it was defaulted). ``run_info`` carries the
    configuration fingerprint and cost/token telemetry a comparison needs.

    ``paper_md`` is required unless ``ledger`` is supplied — Pass A locates every quote in the
    raw markdown, which is what makes a citation checkable.
    """
    name = resolve_backend(backend)
    dims = resolve_dimensions(dimensions)
    logger.info("[scorer] backend=%s dimensions=%s", name, ",".join(dims))

    if name == "agents":
        return agent_scorer.score_paper_agents(
            paper_sections, summaries, vendor,
            paper_md=paper_md, ledger=ledger, dimensions=dims,
            variant=variant, agent_vendor=agent_vendor,
        )

    if ledger is None and not paper_md:
        raise ValueError(
            "the 'grounded' backend needs paper_md to build the evidence ledger (quotes are "
            "verified against the raw markdown). Pass paper_md=… or a prebuilt ledger=…."
        )
    scores, judgments, ledger, ctx_chars = score_paper_grounded(
        paper_sections, summaries, vendor, paper_md=paper_md, ledger=ledger, dimensions=dims,
    )
    paper_chars = sum(len(s.get("raw") or "") for s in paper_sections.get("sections", []))
    run_info = {
        "backend": "grounded",
        "prompt_version": ledger.get("prompt_version"),
        "dimensions": dims,
        "vendor": getattr(vendor, "provider", None),
        "model": getattr(vendor, "model", None),
        "total_context_chars": ctx_chars,
        "paper_chars": paper_chars,
        # One shared context, so this sits near 1.0 by construction whatever the dimension
        # count — the number the `agents` backend is measured against.
        "context_duplication_ratio": round(ctx_chars / paper_chars, 2) if paper_chars else None,
        # Reported on both backends, so an arm comparison reads the same field for each.
        "n_defaulted": sum(1 for j in judgments.values() if j["defaulted"]),
        "n_grounded": sum(1 for j in judgments.values() if j["grounded"]),
        "n_invented_ids": sum(len(j["invented_ids"]) for j in judgments.values()),
        "ledger_stats": ledger.get("stats", {}),
    }
    return scores, judgments, ledger, run_info


def score_paper(
    paper_sections: dict,
    summaries: dict,
    vendor: Any = None,
    cost_log_path: str | Path | None = None,
    paper_id: str | None = None,
    *,
    paper_md: str = "",
    ledger: dict | None = None,
    dimensions: Sequence[str] | None = None,
    backend: str | None = None,
    variant: str = "default",
    agent_vendor: str | None = None,
) -> DimensionScores:
    """Score the paper and return just the scores — the shape ``main.run_pipeline`` persists.

    ``paper_sections`` is Module 2's deterministic split, ``{"sections": [{title, raw,
    subheadings}, ...]}``. ``dimensions`` defaults to all 7. Use :func:`score_paper_detailed`
    when you also want the citation audit and the telemetry.
    """
    scores, _judgments, _ledger, run_info = score_paper_detailed(
        paper_sections, summaries, vendor,
        paper_md=paper_md, ledger=ledger, dimensions=dimensions,
        backend=backend, variant=variant, agent_vendor=agent_vendor,
    )
    if cost_log_path:
        agent_scorer.write_run_log(cost_log_path, paper_id, run_info)
    return scores


def format_scores_markdown(scores: DimensionScores) -> str:
    """A one-row-per-dimension table, in canonical dimension order."""
    lines = ["| Dimension | Score | Rationale |", "| --- | ---: | --- |"]
    for dim in DIMENSIONS:
        entry = scores.get(dim)
        if not entry:
            continue
        rationale = str(entry.get("rationale", "")).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {DIMENSION_LABELS[dim]} | {entry.get('score')}/10 | {rationale} |")
    return "\n".join(lines)


__all__ = [
    "BACKENDS",
    "DEFAULT_BACKEND",
    "DIMENSIONS",
    "DIMENSION_LABELS",
    "DimensionEntry",
    "DimensionScores",
    "build_context",
    "format_scores_markdown",
    "resolve_backend",
    "resolve_dimensions",
    "score_paper",
    "score_paper_detailed",
    "score_paper_grounded",
]
