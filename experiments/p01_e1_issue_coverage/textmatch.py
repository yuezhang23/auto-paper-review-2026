"""Re-export of the span locator, which now lives in the pipeline.

It moved to ``review_pipeline.modules.shared.textmatch`` when Stage 9b started verifying its
own evidence quotes: the pipeline cannot import from ``experiments/``, and two copies of a
matcher that decides what counts as a verified quote would be worse than one indirection.
Importers here (the coverage judge, the novelty gate, the renderer, the tests) are unchanged.
"""
from review_pipeline.modules.shared.textmatch import (  # noqa: F401
    MATCH_RATIO,
    contains,
    locate,
    normalize,
    normalize_with_map,
)

__all__ = ["MATCH_RATIO", "contains", "locate", "normalize", "normalize_with_map"]
