"""Run manifests, atomic writes, and content hashing.

A trimmed port of ``experiments/common/envelope.py``. The original's ``RunEnvelope`` is
*arm*-shaped — it carries an arm id and merges corpus descriptors across resumes. This package
has policies rather than arms, and a policy is a hashable object, so ``RunManifest`` records a
policy hash and its per-stage sub-hashes instead.

Three things here are load-bearing for the loop:

- **Atomic writes.** A killed run must not leave a half-written ``metrics.json`` that the loop
  then reads as a result. Write to ``.tmp`` and ``os.replace``.
- **``short_hash`` is canonical.** It hashes sorted-key JSON, so a policy that differs only in
  key order hashes the same and its caches are shared. That is what makes ~80% of iterations
  cost zero API calls.
- **The tree's dirtiness is disclosed, not hidden.** A run from a dirty tree cannot be
  reproduced from its recorded git sha, and the loop refuses to accept a keep from one.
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
from typing import Any

from novelty_rag.core import RUNS_DIR


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_sha() -> tuple[str, bool]:
    """``(short_sha, dirty)``. ``("unknown", True)`` when git is unavailable.

    Unavailable counts as dirty: the pessimistic reading is the safe one, since the whole point
    of recording it is to know whether a result can be reproduced.
    """
    def _run(*args: str) -> str | None:
        try:
            out = subprocess.run(args, capture_output=True, text=True, timeout=10, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout if out.returncode == 0 else None

    sha = _run("git", "rev-parse", "--short", "HEAD")
    if sha is None:
        return "unknown", True
    status = _run("git", "status", "--porcelain")
    return sha.strip(), bool((status or "x").strip())


def probe_environment() -> dict[str, Any]:
    """Just enough to know whether two runs are comparable.

    Deliberately four entries, not the original's ten-package probe: this package's only
    numeric dependency is numpy, and an environment block nobody reads is noise in every
    manifest.
    """
    versions: dict[str, str | None] = {}
    for name in ("numpy", "yaml"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[name] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
    }


def short_hash(payload: Any, length: int = 12) -> str:
    """Canonical content hash: sorted-key JSON through blake2b.

    ``sort_keys`` is the point. Two policies differing only in key order must hash identically,
    or the cache misses and a free iteration silently costs a full pass.
    """
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.blake2b(blob.encode("utf-8"), digest_size=32).hexdigest()[:length]


def file_sha256(path: Path | str) -> str:
    """Full SHA-256 of a file — used by the ``FROZEN`` manifest, so no truncation."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False, default=str) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def write_text_atomic(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def new_run_id(prefix: str, *, policy_hash: str = "", params: Any = None) -> str:
    """``20260806T1432Z-<prefix>-<hash6>``. Sorts chronologically as a string."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
    tag = (policy_hash or short_hash(params))[:6]
    return f"{stamp}-{prefix}-{tag}"


def run_dir(run_id: str, *, root: Path | None = None, create: bool = True) -> Path:
    path = (root or RUNS_DIR) / run_id
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_run(run_id: str | None, *, root: Path | None = None) -> Path:
    """A run directory by id, or the most recent one for ``None``/``"latest"``.

    "Most recent" is by directory name, which is safe *because* ``new_run_id`` leads with a
    sortable UTC stamp. The original resolves "latest" by artifact count instead, to avoid
    picking a newer-but-emptier run; here a run directory is written in one pass and is either
    complete or absent, so the name is the honest key.
    """
    root = root or RUNS_DIR
    if run_id and run_id != "latest":
        path = root / run_id
        if not path.is_dir():
            raise FileNotFoundError(f"no run directory {path}")
        return path
    candidates = sorted((d for d in root.glob("*") if d.is_dir()), key=lambda d: d.name)
    if not candidates:
        raise FileNotFoundError(f"no runs under {root}")
    return candidates[-1]


@dataclass
class RunManifest:
    """What a run was, written before it starts and finished when it ends.

    Held separately from ``metrics.json`` on purpose: the loop reads *metrics* to decide keep or
    discard, and reads the *manifest* to decide whether the run is admissible at all (clean
    tree, frozen hashes intact, cache warm, error rate under the gate). Mixing them would let a
    run argue for its own admissibility with the same file it reports its score in.
    """

    run_id: str
    path: Path
    config: dict[str, Any] = field(default_factory=dict)
    papers: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    filename: str = "manifest.json"
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def create(
        cls,
        prefix: str,
        *,
        corpus: dict | None = None,
        policy: dict | None = None,
        policy_hash: str = "",
        policy_subhashes: dict[str, str] | None = None,
        params: Any = None,
        vendors: dict[str, str] | None = None,
        run_id: str | None = None,
        root: Path | None = None,
        filename: str = "manifest.json",
    ) -> "RunManifest":
        sha, dirty = git_sha()
        rid = run_id or new_run_id(prefix, policy_hash=policy_hash, params=params)
        path = run_dir(rid, root=root)
        existing = path / filename
        prior = json.loads(existing.read_text(encoding="utf-8")) if existing.exists() else {}
        manifest = cls(
            run_id=rid,
            path=path,
            config={
                "run_id": rid,
                "prefix": prefix,
                "started_at": prior.get("config", {}).get("started_at") or utc_now(),
                "git_sha": sha,
                "git_dirty": dirty,
                "corpus": corpus or {},
                "policy": policy or {},
                "policy_hash": policy_hash,
                "policy_subhashes": policy_subhashes or {},
                "params": params,
                "vendors": vendors or {},
                "environment": probe_environment(),
            },
            papers=prior.get("papers", {}),
            summary={},
            filename=filename,
        )
        if prior:
            manifest.config["resumed_at"] = utc_now()
        manifest.flush()
        return manifest

    @classmethod
    def load(cls, path: Path, filename: str = "manifest.json") -> "RunManifest":
        payload = json.loads((Path(path) / filename).read_text(encoding="utf-8"))
        return cls(
            run_id=payload.get("config", {}).get("run_id", Path(path).name),
            path=Path(path),
            config=payload.get("config", {}),
            papers=payload.get("papers", {}),
            summary=payload.get("summary", {}),
            filename=filename,
        )

    def set_paper(self, stem: str, payload: Any, *, flush: bool = True) -> None:
        with self._lock:
            self.papers[stem] = payload
            if flush:
                self._flush_locked()

    def update_config(self, **kwargs) -> None:
        with self._lock:
            self.config.update(kwargs)
            self._flush_locked()

    def done_stems(self) -> set[str]:
        return set(self.papers)

    def finish(self, summary: dict[str, Any]) -> Path:
        with self._lock:
            self.summary = summary
            self.config["finished_at"] = utc_now()
            self._flush_locked()
        return self.path / self.filename

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        write_json_atomic(self.path / self.filename, self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {"config": self.config, "papers": self.papers, "summary": self.summary}
