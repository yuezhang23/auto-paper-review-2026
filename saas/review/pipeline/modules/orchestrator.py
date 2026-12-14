"""
ReviewPipeline — wires the flowchart modules together for one paper.

    Paper source
        │
        ▼
    1. Markdown
        │
        ▼
    2. Section Parsing  (paper_md → paper_structure)
        │
        │   (--skip-related-work bypasses 3 + 4)
          ┌───────────────┴───────────────┐
          ▼ optional related-work path    │
    3. Literature Search                  |
          │                               |
          ▼                               │
    4. Related Understanding              │
          └───────────────┬───────────────┘
                          ▼
    5. Target Understanding  (terminal — mode: review | score)
                          │
                          ▼
             Review Markdown or Score JSON
"""
from __future__ import annotations
from saas.review.pipeline.modules.base import PipelineContext
from saas.review.pipeline.modules.markdown import MarkdownModule
from saas.review.pipeline.modules.sections import SectionParseModule
from saas.review.pipeline.modules.literature import LiteratureSearchModule
from saas.review.pipeline.modules.understanding import (
    RelatedUnderstandingModule,
    TargetUnderstandingModule,
)

class ReviewPipeline:
    """Sequences the flowchart modules for a single paper."""

    def __init__(self, ctx: PipelineContext):
        self.ctx = ctx
        self.markdown = MarkdownModule()
        self.sections = SectionParseModule()
        self.literature = LiteratureSearchModule()
        self.related_understanding = RelatedUnderstandingModule()
        self.target_understanding = TargetUnderstandingModule()

    def run(self) -> dict:
        """Execute the modules in order. Returns ``ctx.data["result"]``:
        ``{"mode": "review", "output_md": ...}`` or ``{"mode": "score", "scores": ...}``.
        """
        ctx = self.ctx

        # 1 → paper_md
        self.markdown.run(ctx)

        # 2 → paper_structure (major-section JSON; always runs)
        self.sections.run(ctx)

        # 3 + 4: optional related-work grounding (skipped as a unit).
        if ctx.skip_related:
            print("\n[Modules 3 + 4] skipped (--skip-related-work) — no related-work context.")
            ctx.data["summaries"] = {}
        else:
            self.literature.run(ctx)             # 3 → ranked_papers, arxiv_metadata
            self.related_understanding.run(ctx)  # 4 → summaries

        self.target_understanding.run(ctx)  # 5 (terminal) → result

        return ctx.data["result"]
