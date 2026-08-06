"""Modules 4 + 5 — Related & Target Paper Understanding, and the Stage 9b scoring pipeline.

Two things live here, and the split is the one worth knowing:

``summarize_and_review``
    Modules 4 and 5 themselves — related-work summarization (Stages 7 + 8) and ICLR review
    generation (Stage 9a), plus the two ``PipelineModule`` classes the orchestrator runs.

**The scoring pipeline** (Stage 9b), which only Module 5 consumes, as four modules in
dependency order — each one is a stage, and each imports only from the ones above it::

    rubric        the fixed vocabulary. What a section *is* (`section_role`), how Pass A
                  shards the paper (`SHARDS`), what each 1-10 band means per dimension
                  (`DIMENSION_ANCHORS`). No LLM, no I/O, no dependencies.
      │
    context       the paper rendered for a judge: card, body (each section raw / a visible
                  stub / omitted), reference facts. Shared verbatim by both backends.
      │
    ledger        Pass A — one read of the paper into checkable evidence, every record
                  pinned to a quote located character-for-character in the markdown. Built
                  once per paper, shared by both backends. Owns `audit_citations`, which
                  resolves the citations either backend produces.
      │
    scorer        Pass B and the router. Holds the default `grounded` backend inline (one
      │           context, one call, every dimension) and dispatches to:
      │
    agent_scorer  the `agents` backend — the `.claude/scoring-agents/` control plane and the
                  Agent SDK dispatcher that runs one agent per dimension.

``score_one`` is the standalone CLI over that pipeline. Analysis *over* its outputs lives in
``eval/``, not here.
"""
from review_pipeline.modules.understanding.summarize_and_review import (
    RelatedUnderstandingModule,
    TargetUnderstandingModule,
)

__all__ = ["RelatedUnderstandingModule", "TargetUnderstandingModule"]
