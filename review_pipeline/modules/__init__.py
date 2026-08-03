"""
Object-oriented pipeline layer.

Each flowchart box is its own sub-package (``markdown/``, ``sections/``,
``literature/``, ``understanding/``) containing a
:class:`~review_pipeline.modules.base.PipelineModule` that runs its cached steps
via :meth:`PipelineModule.stage`;
:class:`~review_pipeline.modules.orchestrator.ReviewPipeline` wires the modules
together. Stage functions live either inline in the owning module package or —
when shared by 2+ modules — in ``review_pipeline.modules.shared``.
"""
from review_pipeline.modules.base import (
    PipelineContext,
    PipelineModule,
)
from review_pipeline.modules.markdown import MarkdownModule
from review_pipeline.modules.sections import SectionParseModule
from review_pipeline.modules.literature import LiteratureSearchModule
from review_pipeline.modules.understanding import (
    RelatedUnderstandingModule,
    TargetUnderstandingModule,
)
from review_pipeline.modules.orchestrator import ReviewPipeline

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
