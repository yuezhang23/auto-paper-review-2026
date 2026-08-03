"""Content-addressed cache for the two judge steps.

Every cached artifact carries a ``_meta`` block with the inputs' hash and the prompt
version. A stale entry is therefore *detected*, not silently reused: change a prompt, bump
``PROMPT_VERSIONS``, and every affected artifact recomputes while everything else stays put.

Artifacts live under ``experiments/results/alignment/`` and are committed — they are the
expensive part of the pipeline and the thing a reviewer of this work would want to inspect.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from experiments.common import RESULTS_ROOT
from experiments.common.envelope import short_hash, write_json_atomic

ALIGNMENT_ROOT = RESULTS_ROOT / "p01_e1_issue_coverage"
ISSUES_DIR = ALIGNMENT_ROOT / "issues"
COVERAGE_DIR = ALIGNMENT_ROOT / "coverage"
SIDEBYSIDE_DIR = ALIGNMENT_ROOT / "sidebyside"
METRICS_DIR = ALIGNMENT_ROOT / "metrics"
CONSENSUS_DIR = ALIGNMENT_ROOT / "consensus"


def issues_path(stem: str, variant: str = "") -> Path:
    """Issue list for a paper.

    ``variant`` namespaces alternative reference sets. The human-holdout arm needs one:
    scoring a held-out reviewer against a list that includes their own text would be
    circular, so that arm gets a list built from their colleagues only.
    """
    return (ISSUES_DIR / variant / f"{stem}.json") if variant else ISSUES_DIR / f"{stem}.json"


def coverage_path(arm: str, stem: str) -> Path:
    return COVERAGE_DIR / arm / f"{stem}.json"


def extras_path(stem: str) -> Path:
    """Cross-arm clustering of the AI-only concerns for one paper.

    The reverse pass tells us *that* an arm raised something the humans did not, but each
    arm labels its own concerns ``A1, A2, …`` independently, so "three arms raised the same
    extra concern" is not answerable from the coverage artifacts alone. This is where that
    identity is established.
    """
    return CONSENSUS_DIR / "extras" / f"{stem}.json"


def consensus_paper_path(stem: str) -> Path:
    return CONSENSUS_DIR / "papers" / f"{stem}.md"


def make_meta(*, kind: str, prompt_version: str, inputs: Any, **extra) -> dict:
    return {"kind": kind, "prompt_version": prompt_version,
            "input_hash": short_hash(inputs, 16), **extra}


def load_if_fresh(path: Path, meta: dict) -> dict | None:
    """Return the cached artifact when its ``_meta`` matches, else ``None``."""
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    cached = payload.get("_meta") or {}
    if (cached.get("input_hash") == meta["input_hash"]
            and cached.get("prompt_version") == meta["prompt_version"]):
        return payload
    return None


def save(path: Path, payload: dict, meta: dict) -> dict:
    payload = {**payload, "_meta": meta}
    write_json_atomic(path, payload)
    return payload


def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
