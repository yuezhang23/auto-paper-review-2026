"""Finding an arm's 7-dimension scores, wherever the experiment that produced them put them.

Searched rather than configured. Each experiment names its own score file — p03 writes
``scores_<arm>.json`` into its run directory, the comparison writes into
``results/compare/dimension_scores/`` — and a use-case-2 harness should pick up a new one
without needing to be edited. The alternative, a registry of score-file locations, goes
stale the first time someone adds an experiment and forgets to update it.

Both the nested ``{dim: {rationale, score}}`` and the flat ``{dim: int}`` shapes are
accepted; a paper missing any dimension is dropped rather than filled with a default, since
a partial score vector would silently distort every downstream mean.
"""
from __future__ import annotations

import json
from pathlib import Path

from experiments.common import RESULTS_ROOT
from experiments.common.corpus import DIMENSIONS


def flatten(payload) -> dict[str, int] | None:
    """``{dim: {rationale, score}}`` or ``{dim: int}`` → ``{dim: int}``; ``None`` if partial."""
    if not isinstance(payload, dict):
        return None
    out: dict[str, int] = {}
    for dim in DIMENSIONS:
        value = payload.get(dim)
        if isinstance(value, dict):
            value = value.get("score")
        if value is None:
            return None
        try:
            out[dim] = int(value)
        except (TypeError, ValueError):
            return None
    return out


#: Where score files are looked for, relative to ``results/``. Ordered least- to
#: most-specific; a later match wins, so a comparison-level override beats an experiment's
#: own copy.
SEARCH_PATTERNS = (
    "*/*/scores_{arm}.json",
    "*/{arm}_dimension_scores.json",
    "compare/*/scores_{arm}.json",
    "compare/dimension_scores/scores_{arm}.json",
)


def find(arm_id: str) -> dict[str, dict[str, int]]:
    """``{stem: {dimension: score}}`` for one arm, merged across every file that has some."""
    out: dict[str, dict[str, int]] = {}
    for pattern in SEARCH_PATTERNS:
        for path in sorted(RESULTS_ROOT.glob(pattern.format(arm=arm_id))):
            out.update(_read(path))
    return out


def _read(path: Path) -> dict[str, dict[str, int]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {stem: flat for stem, payload in raw.items()
            if (flat := flatten(payload)) is not None}
