"""Modules 4 + 5 — Related & Target Paper Understanding (package).

Also home to the single-owner scoring cluster (``scorer``, ``section_prep``) that only
Module 5 consumes. (The section splitter ``paper_prep`` now lives in ``modules/sections/``,
owned by Module 2.)
"""
from saas.review.pipeline.modules.understanding.understanding import (
    RelatedUnderstandingModule,
    TargetUnderstandingModule,
)

__all__ = ["RelatedUnderstandingModule", "TargetUnderstandingModule"]
