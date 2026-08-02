"""The Co-Reviewer chain as a drop-in replacement for Module 5's review mode.

Subclasses ``TargetUnderstandingModule`` and overrides **only** ``_run_review``, so score
mode (Stage 9b) is inherited untouched and this module can also serve an arm that wants
dimension scores out of the refined review.

Unlike the baseline, this persists the **structured** ``ILCRReview``, not just its rendered
markdown. The baseline discards the dict (``understanding.py`` keeps ``[1]`` of the
``generate_review`` tuple and stage ``review`` is a text stage), which would force every
downstream metric to re-parse prose. Markdown is re-derived from the dict on read, so
nothing is lost.
"""
from __future__ import annotations

from typing import Any, Sequence

from experiments.p02_coreviewer_chain import (
    STAGE_AGENT1, STAGE_CRITIQUE, STAGE_FINAL, STAGE_FLAGS,
)
from experiments.p02_coreviewer_chain.agents import ALL_AGENTS, run_chain


def _target_module_base():
    """Imported lazily — ``modules.understanding`` pulls in the heavy ``infra.config``."""
    from review_pipeline.modules.understanding.understanding import TargetUnderstandingModule
    return TargetUnderstandingModule


def build_module(agents: Sequence[str] = ALL_AGENTS, *, year: int = 2026,
                 context_mode: str = "full"):
    """Construct a ``CoReviewerModule``. A factory, so the class is defined lazily."""
    base = _target_module_base()

    class CoReviewerModule(base):  # type: ignore[misc,valid-type]
        name = "Module 5 · Target Understanding (Co-Reviewer chain)"

        def __init__(self, agents_: Sequence[str], year_: int, context_mode_: str):
            super().__init__()
            self.agents = tuple(agents_)
            self.year = year_
            self.context_mode = context_mode_

        def _run_review(self, ctx) -> None:
            from review_pipeline.modules.understanding.understanding import (
                format_review_markdown, generate_review,
            )

            chain_label = "→".join(("gen",) + self.agents) if self.agents else "gen (single pass)"
            self._banner(f"review mode — Co-Reviewer chain: {chain_label}")

            paper_md = ctx.data["paper_md"]
            summaries = ctx.data.get("summaries", {})
            vendor = ctx.vendor("review")

            def generate():
                # Agent 1 is the baseline generator, unchanged — that is what makes the
                # comparison an ablation. Only the structured dict is kept.
                return generate_review(paper_md, summaries, vendor=vendor,
                                       venue=ctx.venue, year=self.year)[0]

            def step(stage_key: str, compute):
                return self.stage(ctx, stage_key, compute, label=f"Co-Reviewer · {stage_key}")

            result = run_chain(
                paper_md, generate, vendor,
                agents=self.agents, venue=ctx.venue, year=self.year,
                context_mode=self.context_mode, step=step,
                stage_keys={"crit_draft": STAGE_AGENT1, "critique": STAGE_CRITIQUE,
                            "flags": STAGE_FLAGS, "final": STAGE_FINAL},
            )

            review = result["review"]
            output_md = format_review_markdown(review, venue=ctx.venue, year=self.year)
            draft = result["draft"]
            print(f"[Stage 9a·cr] rating {draft.get('rating')} → {review.get('rating')}"
                  f" after {chain_label}")

            ctx.data["result"] = {
                "mode": "review",
                "output_md": output_md,
                "review": review,
                "chain": {
                    "agents": result["agents"],
                    "context_mode": result["context_mode"],
                    "draft_rating": draft.get("rating"),
                    "final_rating": review.get("rating"),
                    "critique": result["critique"],
                    "flags": result["flags"],
                    "draft": draft,
                },
            }

    return CoReviewerModule(agents, year, context_mode)
