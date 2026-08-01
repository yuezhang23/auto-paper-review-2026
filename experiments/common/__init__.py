"""Shared spine for every experiment instance.

Nothing in here imports ``review_pipeline.infra`` at module level — see the note in
:mod:`experiments`.
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_ROOT = REPO_ROOT / "experiments"
RESULTS_ROOT = EXPERIMENTS_ROOT / "results"
STEP_OUTPUTS_ROOT = EXPERIMENTS_ROOT / "step_outputs"

__all__ = ["REPO_ROOT", "EXPERIMENTS_ROOT", "RESULTS_ROOT", "STEP_OUTPUTS_ROOT"]
