"""
Module 2 — Paper Classification (NEW).

Classifies the target paper (area / problem / method / type / keywords) via the
``classifier`` stage function, caches it under the ``classification`` stage, and
writes it to ``ctx.data["classification"]``. Downstream, the Literature Search
module feeds this classification into query generation to focus the search.
"""
from __future__ import annotations

from review_pipeline.stages import classifier
from review_pipeline.modules.base import PipelineContext, PipelineModule


class ClassificationModule(PipelineModule):
    name = "Module 2 · Paper Classification"

    def run(self, ctx: PipelineContext) -> None:
        self._banner("classifying area / problem / method / type")
        classification = self.stage(
            ctx, "classification",
            lambda: classifier.classify_paper(ctx.data["paper_md"], vendor=ctx.vendor("classification")),
        )
        ctx.data["classification"] = classification
        print(
            f"  area={classification.get('primary_area', '')!r} "
            f"type={classification.get('paper_type', '')!r}"
        )
