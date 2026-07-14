"""
Object-oriented pipeline layer.

Each flowchart box is a :class:`~review_pipeline.modules.base.PipelineModule`,
which runs its cached steps via :meth:`PipelineModule.stage`;
:class:`~review_pipeline.modules.orchestrator.ReviewPipeline` wires the modules
together. Modules delegate to the stage functions (either inline in the module
or in ``review_pipeline.stages``), so behaviour and caching are unchanged.
"""
from review_pipeline.modules.base import (
    PipelineContext,
    PipelineModule,
)
from review_pipeline.modules.markdown import MarkdownModule
from review_pipeline.modules.classification import ClassificationModule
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
    "ClassificationModule",
    "LiteratureSearchModule",
    "RelatedUnderstandingModule",
    "TargetUnderstandingModule",
    "ReviewPipeline",
]
