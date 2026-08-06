"""
Object-oriented backbone for the review pipeline.

Two abstractions live here:

* :class:`PipelineContext` — the per-run state bag threaded through every
  module: the shared clients, the (persistent) stage cache, run options, and a
  ``data`` dict that modules read inputs from and write outputs to.
* :class:`PipelineModule` — a flowchart box. It runs one or more *cached* steps
  via :meth:`PipelineModule.stage`, which owns the ``force_rerun`` / ``exists``
  / ``load`` / ``save`` envelope that used to be copy-pasted into every branch
  of ``main.run_pipeline``.

Flowchart *modules* (see the sibling files) read their inputs from and write
their outputs to :class:`PipelineContext.data`.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass
class PipelineContext:
    """Everything a module needs to execute for one paper.

    ``data`` is the shared blackboard: each module writes its output(s) under a
    well-known key (``paper_md``, ``ranked_papers``, ``summaries``,
    ``paper_structure``, …) and reads its inputs from keys written by upstream
    modules.
    """

    paper_id: str
    cache_key: str
    cache: Any                       # StageCache / _PersistentStageCache (exists/load/save/dir)
    clients: Any                     # PipelineClients

    venue: str = "ICLR"
    force_rerun: bool = False
    #: Summarize related papers from their abstracts only, instead of downloading and
    #: converting each PDF to markdown. Cheaper, and what every experiment arm uses.
    skip_fulltext_related: bool = False
    skip_related: bool = False
    score_dimensions: bool = False

    #: Stage 9b configuration. ``score_backend`` is "grounded" (default) or "agents";
    #: ``score_dimension_subset`` is None for all 7, or the subset to score;
    #: ``agent_variant`` names an ablation arm from ``.claude/scoring-agents/variants.yaml``.
    #: All three participate in the ``dimension_scores`` cache key, so a subset or a variant
    #: can never be served a different configuration's cached answer.
    score_backend: str | None = None
    score_dimension_subset: tuple[str, ...] | None = None
    agent_variant: str = "default"

    pdf_path: Path | None = None
    markdown_path: Path | None = None
    arxiv_id: str | None = None
    #: Explicit submission cutoff (``YYYY-MM-DD``), overriding everything the resolver would
    #: infer. The honest escape hatch for the common path, where a bare ``.md`` carries no
    #: arXiv id and the bibliography can only establish a lower bound.
    cutoff_date: str | None = None
    output_path: Path | None = None

    data: dict[str, Any] = field(default_factory=dict)

    def vendor(self, stage: str):
        """Per-stage LLM vendor (falls back to the default vendor)."""
        return self.clients.vendor(stage)


class PipelineModule(ABC):
    """A flowchart box: runs one or more cached steps (via :meth:`stage`) and
    wires their inputs/outputs through :class:`PipelineContext.data`.
    """

    #: Human-readable module name for logging (e.g. "Module 3 · Literature Search").
    name: str = ""

    @abstractmethod
    def run(self, ctx: PipelineContext) -> None:
        """Execute the module, reading from and writing to ``ctx.data``."""

    def stage(
        self,
        ctx: PipelineContext,
        stage_key: str,
        compute: Callable[[], Any],
        *,
        label: str | None = None,
    ) -> Any:
        """Run one cached step keyed by ``stage_key`` in ``cache._STAGE_FILES``.

        Caching contract (identical to the old procedural code):
          * ``force_rerun`` bypasses the cache entirely;
          * otherwise a cached value is reused only when it ``exists`` *and* is
            truthy — so empty lists / dicts are treated as misses, matching the
            old ``or not cache.load(...)`` guards.

        ``compute`` is a zero-argument callable invoked only on a miss / rerun.
        """
        cache = ctx.cache
        if not ctx.force_rerun and cache.exists(stage_key):
            data = cache.load(stage_key)
            if data:
                print(f"  [{label or stage_key}] cache hit ({stage_key})")
                return data
        data = compute()
        cache.save(stage_key, data)
        return data

    def _banner(self, message: str = "") -> None:
        suffix = f" — {message}" if message else ""
        print(f"\n[{self.name}]{suffix}")
