"""The minimal self-contained spine.

Every module here is a deliberately trimmed port of an ``experiments/common/`` equivalent,
named in that module's docstring so the two can be diffed. They are ports rather than imports
because this package must not depend on ``experiments.*`` — see ``novelty_rag/__init__.py``.

Trimmed means trimmed: ``stats.py`` carries the handful of estimators this package actually
uses rather than the correlation/Steiger/Benjamini-Hochberg machinery in the original, and
``envelope.py`` drops the ten-package environment probe. A port that grows back to the size of
its source is a signal the boundary was wrong.
"""
from __future__ import annotations

from novelty_rag import CACHE_DIR, GOLDSET_DIR, PACKAGE_ROOT, ROOT, RUNS_DIR

__all__ = ["ROOT", "PACKAGE_ROOT", "GOLDSET_DIR", "CACHE_DIR", "RUNS_DIR"]
