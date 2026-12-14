"""
Object-oriented pipeline layer.

Each flowchart box is its own sub-package (``markdown/``, ``sections/``,
``literature/``, ``understanding/``) containing a
:class:`~saas.review.pipeline.modules.base.PipelineModule` that runs its cached steps
via :meth:`PipelineModule.stage`;
:class:`~saas.review.pipeline.modules.orchestrator.ReviewPipeline` wires the modules
together. Stage functions live either inline in the owning module package or —
when shared by 2+ modules — in ``saas.review.pipeline.modules.shared``.
"""
from saas.review.pipeline.modules.base import (
    PipelineContext,
    PipelineModule,
)
from saas.review.pipeline.modules.markdown import MarkdownModule
from saas.review.pipeline.modules.sections import SectionParseModule
from saas.review.pipeline.modules.literature import LiteratureSearchModule
from saas.review.pipeline.modules.understanding import (
    RelatedUnderstandingModule,
    TargetUnderstandingModule,
)
from saas.review.pipeline.modules.orchestrator import ReviewPipeline

__all__ = [
    "PipelineContext",
    "PipelineModule",
    "MarkdownModule",
    "SectionParseModule",
    "LiteratureSearchModule",
    "RelatedUnderstandingModule",
    "TargetUnderstandingModule",
    "ReviewPipeline",
]
