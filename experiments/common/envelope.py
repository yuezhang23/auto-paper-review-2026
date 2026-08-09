"""The run-result envelope every experiment writes.

Generalizes the ``{config, papers, summary}`` shape of the retrieval-overlap analysis that
preceded it — the first artifact in the repo that recorded enough of its own configuration to
be compared across runs. The additions are the
provenance block (``run_id``, git SHA, corpus descriptor, vendor, arm params, probed
environment) and the incremental atomic flush.

Two conventions that matter:

- **Flush after every paper.** A long run is inspectable while it is still going, and a
  crash never loses completed work.
- **Timestamps live here, never in rendered markdown.** Otherwise every re-render produces
  a spurious diff.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from experiments.common import RESULTS_ROOT, REPO_ROOT

# Optional third-party packages an experiment may or may not have. Probed once and recorded
# in the envelope, so a run on a machine missing one is still self-describing.
#
# The list is deliberately *not* trimmed to what the surviving experiments import: an envelope
# recording "textstat: null" is what lets a new run be compared against an archived one that
# had it, and a probe costs one import attempt.
_PROBED_PACKAGES = (
    "numpy", "pandas", "scipy", "sklearn", "spacy", "rouge_score",
    "textstat", "vaderSentiment", "sentence_transformers", "bert_score",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_sha() -> tuple[str, bool]:
    """``(short_sha, dirty)``; ``("unknown", False)`` outside a git checkout."""
    def _run(*args: str) -> str | None:
        try:
            out = subprocess.run(("git", *args), cwd=REPO_ROOT, capture_output=True,
                                 text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    sha = _run("rev-parse", "--short", "HEAD")
    if sha is None:
        return "unknown", False
    status = _run("status", "--porcelain")
    return sha, bool(status)


def probe_environment() -> dict[str, Any]:
    import importlib
    import importlib.metadata as md

    packages: dict[str, str | None] = {}
    for name in _PROBED_PACKAGES:
        try:
            importlib.import_module(name)
        except Exception:
            packages[name] = None
            continue
        try:
            packages[name] = md.version(name.replace("_", "-"))
        except Exception:
            packages[name] = "present"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages,
    }


def short_hash(payload: Any, length: int = 8) -> str:
    """Stable short digest of any JSON-serializable payload."""
    blob = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.blake2b(blob.encode("utf-8"), digest_size=16).hexdigest()[:length]


def new_run_id(experiment: str, arm: str | None = None, params: Any = None) -> str:
    """``20260801T2312Z-<arm>-<paramhash>`` — sorts chronologically, distinguishes configs."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
    parts = [stamp]
    if arm:
        parts.append(arm)
    parts.append(short_hash({"experiment": experiment, "params": params or {}}, 6))
    return "-".join(parts)


def run_dir(experiment: str, run_id: str, *, create: bool = True) -> Path:
    path = RESULTS_ROOT / experiment / run_id
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def latest_run(experiment: str) -> Path | None:
    root = RESULTS_ROOT / experiment
    if not root.is_dir():
        return None
    runs = sorted((p for p in root.iterdir() if p.is_dir() and (p / "run.json").exists()),
                  key=lambda p: p.name)
    return runs[-1] if runs else None


def resolve_run(experiment: str, run_id: str | None) -> Path:
    """``run_id`` or the literal ``"latest"``/``None`` → an existing run directory."""
    if run_id and run_id != "latest":
        path = RESULTS_ROOT / experiment / run_id
        if not (path / "run.json").exists():
            raise FileNotFoundError(f"no run.json under {path}")
        return path
    path = latest_run(experiment)
    if path is None:
        raise FileNotFoundError(f"no completed runs under {RESULTS_ROOT / experiment}")
    return path


def write_json_atomic(path: Path, payload: Any) -> None:
    """Write JSON via ``.tmp`` + ``os.replace`` so a reader never sees a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, default=str, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if not text.endswith("\n"):
        text += "\n"
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _merge_corpus(prior: dict | None, current: dict | None) -> dict:
    """Union of two corpus descriptors — a resume must never shrink the recorded scope.

    Keeps the newer descriptor's metadata (paths, counts of papers with human data) but
    unions the stem list, so an envelope always describes every paper the run has covered
    rather than only the most recent invocation's filter.
    """
    if not prior:
        return current or {}
    if not current:
        return prior
    merged = {**prior, **current}
    stems = list(dict.fromkeys(list(prior.get("stems") or []) + list(current.get("stems") or [])))
    if stems:
        merged["stems"] = stems
        merged["n"] = len(stems)
    return merged


@dataclass
class RunEnvelope:
    """``{config, papers, summary}`` with provenance, flushed after every paper.

    Usage::

        env = RunEnvelope.create("alignment", arm="pipeline", corpus=corpus.describe(),
                                 params={"prompt_version": "1"})
        env.set_paper("6", {...})     # flushes
        env.finish({"overall": ...})  # flushes summary
    """

    experiment: str
    path: Path
    config: dict[str, Any]
    papers: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    filename: str = "run.json"
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def create(
        cls,
        experiment: str,
        *,
        arm: str | None = None,
        corpus: dict | None = None,
        params: dict | None = None,
        vendors: dict | None = None,
        run_id: str | None = None,
        filename: str = "run.json",
        extra_config: dict | None = None,
    ) -> "RunEnvelope":
        rid = run_id or new_run_id(experiment, arm, params)
        sha, dirty = git_sha()
        path = run_dir(experiment, rid)

        # Resuming into an existing run id (retrying failed papers, adding an arm) must
        # extend the record, not replace it. Re-creating from scratch would describe only
        # the last invocation — a `--ids 14 26` retry would leave the envelope claiming the
        # run covered two papers when the directory holds the whole corpus.
        prior: dict = {}
        existing = path / filename
        if existing.exists():
            try:
                prior = json.loads(existing.read_text(encoding="utf-8")) or {}
            except (json.JSONDecodeError, OSError):
                prior = {}
        prior_config = prior.get("config", {})

        config: dict[str, Any] = {
            "run_id": rid,
            "experiment": experiment,
            "arm": arm or prior_config.get("arm"),
            "timestamp": prior_config.get("timestamp", utc_now()),
            "git_sha": sha,
            "git_dirty": dirty,
            "corpus": _merge_corpus(prior_config.get("corpus"), corpus),
            "params": params or prior_config.get("params") or {},
            "vendors": vendors or prior_config.get("vendors") or {},
            "environment": probe_environment(),
        }
        if prior_config:
            config["resumed_at"] = utc_now()
        if extra_config:
            config.update(extra_config)

        env = cls(experiment=experiment, path=path, config=config,
                  papers=prior.get("papers", {}), filename=filename)
        env.flush()
        return env

    @classmethod
    def load(cls, path: Path, filename: str = "run.json") -> "RunEnvelope":
        path = Path(path)
        target = path if path.is_file() else path / filename
        data = json.loads(target.read_text(encoding="utf-8"))
        return cls(
            experiment=data.get("config", {}).get("experiment", ""),
            path=target.parent,
            config=data.get("config", {}),
            papers=data.get("papers", {}),
            summary=data.get("summary", {}),
            filename=target.name,
        )

    # ── mutation ──────────────────────────────────────────────────────────────────
    @property
    def run_id(self) -> str:
        return self.config.get("run_id", "")

    def set_paper(self, stem: str, payload: Any, *, flush: bool = True) -> None:
        with self._lock:
            self.papers[stem] = payload
            if flush:
                self._flush_locked()

    def update_config(self, **kwargs) -> None:
        with self._lock:
            self.config.update(kwargs)
            self._flush_locked()

    def finish(self, summary: dict[str, Any]) -> Path:
        with self._lock:
            self.summary = summary
            self.config["finished_at"] = utc_now()
            self._flush_locked()
        return self.path / self.filename

    def done_stems(self) -> set[str]:
        """Keys already present — the resume set."""
        return set(self.papers)

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        write_json_atomic(self.path / self.filename, self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {"config": self.config, "papers": self.papers, "summary": self.summary}


def load_envelope(path: Path | str, filename: str = "run.json") -> dict:
    path = Path(path)
    target = path if path.is_file() else path / filename
    return json.loads(target.read_text(encoding="utf-8"))
