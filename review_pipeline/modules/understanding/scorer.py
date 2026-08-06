"""Stage 9b — dimensional quality scoring. This module is the **backend router**.

Two backends produce the same ``{dimension: {rationale, score}}`` shape, and both score from a
verified evidence ledger (Pass A, :mod:`ledger`) so their outputs are comparable rather than
merely similarly shaped:

``grounded`` (**default**, :mod:`scorer_grounded`)
    One context, one structured call, every requested dimension answered together, each citing
    ledger record ids. ``docs/scoring-redesign.md`` records why this is the default: rendering
    seven per-dimension contexts cost about 5x the input of one shared context for tailoring
    that was 62-81% byte-identical, on papers of 17-59k tokens against a 1M window. The split
    was never solving a capacity problem — it bought specialization by varying the *context*,
    the one lever that multiplies cost, when specialization is a *prompt* property that is free.

``agents`` (:mod:`agent_scorer`)
    One autonomous Claude Agent SDK agent per dimension, run in parallel, each configured
    entirely from ``.claude/scoring-agents/score-<dimension>.md`` — model, tools, hooks,
    skills, and
    which sections of the paper it is shown. Kept because it does two things the single-context
    backend structurally cannot: it makes per-dimension context design an experimental variable,
    and it lets only the two prior-art dimensions hold web tools. It is also the cheaper backend
    for a **single dimension**, where it runs one agent instead of re-sending the whole paper.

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

from review_pipeline.infra.tools import DIMENSIONS  # re-exported for main.py / eval
from review_pipeline.modules.understanding import agent_scorer, scorer_grounded
from review_pipeline.modules.understanding.agent_scorer import DIMENSION_LABELS
from review_pipeline.modules.understanding.scorer_grounded import resolve_dimensions

# `section_control` and the cached section-prep orchestration live in `section_prep`. Neither
# shipped backend uses the 0/1/2 reading plan any more — a deterministic role classifier
# (`rubric.section_role`) replaced it, removing an LLM call and a git-tracked file that worker
# threads mutated at runtime, which had made the reading plan a function of corpus processing
# order. Re-exported only so existing
# `from ...scorer import section_control` imports keep resolving.
from review_pipeline.modules.understanding.section_prep import (  # noqa: F401
    prepare_paper_sections,
    section_control,
)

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
    scores, judgments, ledger, ctx_chars = scorer_grounded.score_paper_grounded(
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
    selections: list[dict[str, int]] | None = None,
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

    ``selections`` is accepted and ignored: the 0/1/2 per-section reading plan was replaced by
    the deterministic role classifier in :mod:`rubric`, so there is no LLM-generated plan left
    to thread through. It stays in the signature so existing callers do not break.
    """
    if selections is not None:
        logger.debug("[scorer] 'selections' is ignored — section disposition is now decided by "
                     "rubric.section_role and, for the agents backend, each agent's recipe.")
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
    "format_scores_markdown",
    "prepare_paper_sections",
    "resolve_backend",
    "resolve_dimensions",
    "score_paper",
    "score_paper_detailed",
    "section_control",
]
