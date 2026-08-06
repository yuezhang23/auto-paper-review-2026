"""The bias-controlled review arm — LLM-REVal's findings turned into a mitigation.

:mod:`experiments.p03_e2_style_bias_check` measures whether v0's scores track writing style
and shy away from critical topics. This is the other half: an arm that is told not to, so
the diagnostic becomes a testable intervention rather than an observation.

Identical to v0's Stage 9a in every other respect — same generator, same tool, same context
— so any difference in coverage, calibration or classifier accuracy is attributable to the
clause alone. The clause text lives in :mod:`.prompt`, and this package deliberately does
not import the eval-side package: the two halves of p03 are separate experiments that happen
to share a source paper.
"""
from __future__ import annotations

from experiments.common.cache import register_stage
from experiments.common.driver import ArmSpec
from experiments.p03_g2_debias_prompt import ARM, EXPERIMENT
from experiments.p03_g2_debias_prompt.prompt import BIAS_CONTROL_CLAUSE, CLAUSE_VERSION

STAGE_REVIEW = "ba_review_debiased"
register_stage(STAGE_REVIEW, "ba_review_debiased.json")

PRIVATE_STAGES = frozenset({STAGE_REVIEW})


def build_module(clause: str = BIAS_CONTROL_CLAUSE, *, year: int = 2026):
    """A Stage-9a module with the fairness clause appended to the system prompt."""
    from review_pipeline.modules.understanding.summarize_and_review import TargetUnderstandingModule

    class DebiasedReviewModule(TargetUnderstandingModule):
        name = "Module 5 · Target Understanding (bias-controlled)"

        def __init__(self, clause_: str, year_: int):
            super().__init__()
            self.clause = clause_
            self.year = year_

        def _run_review(self, ctx) -> None:
            from review_pipeline.modules.shared.utils import build_related_work_context
            from review_pipeline.modules.understanding import summarize_and_review as U

            self._banner("review mode — bias-controlled prompt")
            paper_md = ctx.data["paper_md"]
            vendor = ctx.vendor("review")

            def compute():
                # Mirrors U.generate_review exactly, with the clause appended. Inlined rather
                # than monkeypatched so the only difference from the baseline is visible here.
                system = (U._REVIEW_SYSTEM_PREAMBLE + "\n\n" + U._ICLR_CRITERIA
                          + "\n\n" + self.clause + "\n\n" + paper_md)
                related = build_related_work_context(ctx.data.get("summaries", {}))
                if related:
                    system += "\n\n" + related
                user = (f"Please write a complete {ctx.venue} {self.year} peer review for the "
                        f"paper above. Be specific and cite concrete evidence from the paper. "
                        f"Use the submit_review tool.")
                from experiments.common.llm import call_tool_json
                return call_tool_json(vendor, U._REVIEW_TOOL, system, user,
                                      max_tokens=4096, label=f"debias[{ctx.cache_key}]")

            review = self.stage(ctx, STAGE_REVIEW, compute, label="Stage 9a · debiased")
            output_md = U.format_review_markdown(review, venue=ctx.venue, year=self.year)
            print(f"[Stage 9a·debias] rating {review.get('rating')}")
            ctx.data["result"] = {"mode": "review", "output_md": output_md, "review": review}

    return DebiasedReviewModule(clause, year)


def make_arm(*, venue: str = "ICLR", related_work: bool = False) -> ArmSpec:
    return ArmSpec(
        experiment=EXPERIMENT,
        name=ARM,
        params={"clause": CLAUSE_VERSION, "venue": venue, "related_work": related_work},
        module_overrides={"target_understanding": lambda: build_module()},
        private_stages=PRIVATE_STAGES,
        venue=venue,
        skip_related=not related_work,
        skip_fulltext_related=True,
        calls_per_paper=1 + (12 if related_work else 0),
    )
