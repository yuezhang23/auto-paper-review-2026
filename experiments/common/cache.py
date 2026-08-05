"""Per-arm stage cache with a shared layer underneath.

The baseline ``StageCache`` keys only on the paper stem, so switching model or prompt does
**not** invalidate anything — two experiment arms pointed at the same cache would silently
read each other's results and the ablation would measure nothing. Here the arm identity
lives in the *path*, so arms cannot collide.

Three capabilities the baseline cache lacks:

1. **Experiment-registered stage keys.** ``StageCache.path`` does a bare
   ``_STAGE_FILES[stage]`` lookup and raises ``KeyError`` for anything new.
   :func:`register_stage` adds keys in this layer, so ``infra/cache.py`` needs no edit.
2. **A durable mirror.** Every stage is also written under ``experiments/step_outputs/``,
   which survives a ``/tmp`` wipe — the same trick as ``main._PersistentStageCache``.
3. **Read-through layering.** Stages that are identical across arms (reading the paper,
   splitting sections, the first-pass review) live in a ``_shared`` layer that every arm
   reads and writes; only stages listed as *private* are per-arm. That is what makes an
   N-arm sweep cost far less than N full runs.

This is a duck-typed drop-in: ``PipelineModule.stage`` only ever calls
``exists`` / ``load`` / ``save``, and modules only additionally touch ``.dir``.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Iterable

from experiments.common import STEP_OUTPUTS_ROOT

#: Default primary (scratch) cache root. Kept out of the baseline's
#: ``/tmp/paper_reviewer_cache`` so an experiment can never poison a baseline run.
PRIMARY_ROOT = Path(os.getenv("EXPERIMENTS_CACHE_DIR", "/tmp/paper_reviewer_cache_experiments"))

#: Stage keys introduced by experiments, on top of ``infra.cache._STAGE_FILES``.
EXPERIMENT_STAGE_FILES: dict[str, str] = {}
EXPERIMENT_TEXT_STAGES: set[str] = set()

_registry_lock = threading.Lock()


def register_stage(key: str, filename: str, *, text: bool = False) -> None:
    """Register a new cache stage key. Idempotent; conflicting re-registration raises."""
    with _registry_lock:
        existing = EXPERIMENT_STAGE_FILES.get(key)
        if existing is not None and existing != filename:
            raise ValueError(f"stage {key!r} already registered as {existing!r}")
        EXPERIMENT_STAGE_FILES[key] = filename
        if text:
            EXPERIMENT_TEXT_STAGES.add(key)


def _baseline_tables() -> tuple[dict[str, str], set[str]]:
    """Imported lazily — ``infra.cache`` is cheap, but ``infra`` as a package is not."""
    from review_pipeline.infra.cache import _STAGE_FILES, _TEXT_STAGES
    return _STAGE_FILES, _TEXT_STAGES


def stage_filename(stage: str) -> str:
    """Filename for a stage key. A ``@variant`` suffix is folded into the stem.

    Variants matter here for the same reason arms do: Stage 9b can be run with a different
    backend, dimension subset, or agent ablation on the same paper, and each must occupy its
    own file even inside one arm.
    """
    from review_pipeline.infra.cache import split_stage
    base, variant = split_stage(stage)
    files, _ = _baseline_tables()
    if base in files:
        name = files[base]
    elif base in EXPERIMENT_STAGE_FILES:
        name = EXPERIMENT_STAGE_FILES[base]
    else:
        raise KeyError(
            f"unknown stage {base!r}; call experiments.common.cache.register_stage first"
        )
    if not variant:
        return name
    stem, dot, ext = name.rpartition(".")
    safe = "".join(c if (c.isalnum() or c in "-_") else "-" for c in variant)
    return f"{stem}.{safe}{dot}{ext}" if dot else f"{name}.{safe}"


def is_text_stage(stage: str) -> bool:
    from review_pipeline.infra.cache import split_stage
    base = split_stage(stage)[0]
    _, text = _baseline_tables()
    return base in text or base in EXPERIMENT_TEXT_STAGES


def known_stages() -> set[str]:
    files, _ = _baseline_tables()
    return set(files) | set(EXPERIMENT_STAGE_FILES)


class _Layer:
    """One (scratch dir, durable mirror dir) pair for a single paper."""

    def __init__(self, primary: Path, mirror: Path):
        self.primary = primary
        self.mirror = mirror
        self.primary.mkdir(parents=True, exist_ok=True)
        self.mirror.mkdir(parents=True, exist_ok=True)

    def primary_path(self, stage: str) -> Path:
        return self.primary / stage_filename(stage)

    def mirror_path(self, stage: str) -> Path:
        return self.mirror / f"{stage}.json"

    def exists(self, stage: str) -> bool:
        return self.primary_path(stage).exists() or self.mirror_path(stage).exists()

    def load(self, stage: str) -> Any:
        p = self.primary_path(stage)
        if p.exists():
            text = p.read_text(encoding="utf-8")
            return text if is_text_stage(stage) else json.loads(text)
        # Rehydrate the scratch layer from the durable mirror so later loads are direct.
        data = json.loads(self.mirror_path(stage).read_text(encoding="utf-8"))
        self.save(stage, data, mirror=False)
        return data

    def save(self, stage: str, data: Any, *, mirror: bool = True) -> None:
        p = self.primary_path(stage)
        payload = data if is_text_stage(stage) else json.dumps(data, ensure_ascii=False, indent=2)
        _atomic_write(p, payload)
        if mirror:
            try:
                _atomic_write(self.mirror_path(stage),
                              json.dumps(data, indent=2, default=str, ensure_ascii=False))
            except (TypeError, ValueError):
                # Mirroring is best-effort; a non-serializable payload must not kill the run.
                pass


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class ArmStageCache:
    """Duck-typed ``StageCache`` with an arm-private layer over a shared layer.

    A stage in ``private_stages`` is read and written in the arm layer only. Everything
    else prefers the arm layer for reads (so a forced arm-level recompute wins) and writes
    to the shared layer, where sibling arms pick it up.
    """

    def __init__(
        self,
        paper_stem: str,
        *,
        experiment: str,
        arm: str,
        private_stages: Iterable[str] = (),
        primary_root: Path | None = None,
        mirror_root: Path | None = None,
    ):
        self.paper_stem = paper_stem
        self.experiment = experiment
        self.arm = arm
        self.private_stages = frozenset(private_stages)
        primary_root = Path(primary_root or PRIMARY_ROOT) / experiment
        mirror_root = Path(mirror_root or STEP_OUTPUTS_ROOT) / experiment
        self._arm = _Layer(primary_root / arm / paper_stem, mirror_root / arm / paper_stem)
        self._shared = _Layer(primary_root / "_shared" / paper_stem,
                              mirror_root / "_shared" / paper_stem)

    @property
    def dir(self) -> Path:
        """Where modules that write side files (e.g. related PDFs) should put them."""
        return self._arm.primary

    def _is_private(self, stage: str) -> bool:
        """Privacy is a property of the *stage*, not of its variant.

        ``private_stages={"dimension_scores"}`` must also cover
        ``dimension_scores@agents-originality``. Matching the full key would silently push
        every variant into the shared layer, which is precisely the cross-arm bleed the
        private list exists to prevent — and it would be invisible, because the value loaded
        would be a well-formed score from the wrong arm.
        """
        from review_pipeline.infra.cache import split_stage
        return split_stage(stage)[0] in self.private_stages or stage in self.private_stages

    def _layer_for_write(self, stage: str) -> _Layer:
        return self._arm if self._is_private(stage) else self._shared

    def path(self, stage: str) -> Path:
        return self._layer_for_write(stage).primary_path(stage)

    def exists(self, stage: str) -> bool:
        if self._is_private(stage):
            return self._arm.exists(stage)
        return self._arm.exists(stage) or self._shared.exists(stage)

    def load(self, stage: str) -> Any:
        if not self._is_private(stage) and not self._arm.exists(stage):
            return self._shared.load(stage)
        return self._arm.load(stage)

    def save(self, stage: str, data: Any) -> None:
        self._layer_for_write(stage).save(stage, data)

    def invalidate(self, *stages: str) -> None:
        """Drop cached values for these stages in **both** layers. Used by --force-rerun."""
        for stage in stages:
            for layer in (self._arm, self._shared):
                for p in (layer.primary_path(stage), layer.mirror_path(stage)):
                    p.unlink(missing_ok=True)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (f"ArmStageCache(stem={self.paper_stem!r}, experiment={self.experiment!r}, "
                f"arm={self.arm!r}, private={sorted(self.private_stages)})")
