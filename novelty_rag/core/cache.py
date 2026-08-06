"""Content-addressed stage cache: keyed by paper and by the policy sub-hash that produced it.

A reimplementation rather than a port. ``experiments/common/cache.py`` keys on ``(experiment,
arm, stem)`` because there the varying thing is an arm. Here the varying thing is a *policy*,
and the whole cost model of the loop depends on knowing which **part** of the policy a given
artifact depended on:

    cache/queries/<stem>.<query_subhash>.json      depends on the query stage only
    cache/channels/<stem>.<graph_subhash>/…        depends on the graph stage only

Change a fusion weight and neither sub-hash moves, so a "T0" iteration re-fuses cached channel
output and issues **zero** API calls. Change the query prompt and only the query artifacts
recompute. That decomposition is the difference between a loop that can run 40 iterations and
one that cannot afford five.

Two invariants:

- **Immutability for external facts.** Semantic Scholar re-indexes: citation counts move,
  abstracts appear, result order drifts. A node once fetched is never refetched unless a caller
  explicitly asks, because otherwise an *unchanged* policy re-scores against a changed graph
  and the loop's keep/discard becomes noise rather than signal.
- **A cached value is reused only when it exists *and* parses.** A truncated JSON file from a
  killed run must not be silently treated as a result; it is discarded and recomputed, and the
  discard is counted.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from novelty_rag.core import CACHE_DIR
from novelty_rag.core.envelope import write_json_atomic, write_text_atomic


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    writes: int = 0
    #: Files that existed but could not be parsed — a killed run's leftovers. Counted rather
    #: than swallowed: a nonzero value means something is truncating writes.
    corrupt: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def note(self, what: str) -> None:
        with self._lock:
            setattr(self, what, getattr(self, what) + 1)

    @property
    def hit_ratio(self) -> float | None:
        total = self.hits + self.misses
        return (self.hits / total) if total else None

    def to_dict(self) -> dict:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
            "corrupt": self.corrupt,
            "hit_ratio": self.hit_ratio,
        }


STATS = CacheStats()


#: Characters a cache key may carry that a filename should not. ``:`` comes from S2 lookup keys
#: (``ARXIV:2502.11811``), ``/`` from legacy arXiv ids (``cs/9901002``). The mapping is
#: injective over the keys we actually generate — kinds and ids never contain ``__`` — so two
#: distinct ids cannot collide onto one file.
_UNSAFE = str.maketrans({":": "__", "/": "_", "\\": "_", " ": "_"})


def _safe_name(key: str) -> str:
    return str(key).translate(_UNSAFE)


def _bucket(key: str) -> str:
    """Two-character shard, so a directory never holds 100k sibling files.

    S2 node caches are global across papers and ML bibliographies overlap heavily, so this one
    directory is where the file count actually gets large.
    """
    cleaned = "".join(ch for ch in key.lower() if ch.isalnum()) or "00"
    return cleaned[-2:].rjust(2, "0")


def stage_path(
    stage: str,
    key: str,
    *,
    subhash: str = "",
    version: str = "",
    root: Path | None = None,
    shard: bool = False,
    suffix: str = ".json",
) -> Path:
    """Where one artifact lives.

    ``key`` is a paper stem or a canonical id; ``subhash`` is the policy sub-hash the artifact
    depended on; ``version`` is the prompt version. Both are folded into the *filename* rather
    than a parent directory so that two policies' artifacts for the same paper sit side by side
    and neither can be mistaken for the other.
    """
    base = (root or CACHE_DIR) / stage
    if shard:
        base = base / _bucket(key)
    parts = [_safe_name(key)]
    if version:
        parts.append(version)
    if subhash:
        parts.append(subhash)
    return base / (".".join(parts) + suffix)


def load_cached(path: Path, *, stats: CacheStats | None = None) -> Any | None:
    """The cached value, or ``None`` when absent, empty or unparseable."""
    st = stats or STATS
    if not path.exists():
        st.note("misses")
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        st.note("misses")
        return None
    if not text.strip():
        st.note("corrupt")
        return None
    if path.suffix == ".md":
        st.note("hits")
        return text
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        # A killed run's half-written file. Recompute rather than propagate a partial answer.
        st.note("corrupt")
        return None
    if value in (None, {}, []):
        # Matches v0's envelope rule: a cached value is reused only when it is truthy, so an
        # empty artifact from a failed stage does not stand in for a real one.
        st.note("misses")
        return None
    st.note("hits")
    return value


def save_cached(path: Path, payload: Any, *, stats: CacheStats | None = None) -> None:
    st = stats or STATS
    if path.suffix == ".md":
        write_text_atomic(path, payload)
    else:
        write_json_atomic(path, payload)
    st.note("writes")


def cached_call(
    path: Path,
    compute: Callable[[], Any],
    *,
    force: bool = False,
    stats: CacheStats | None = None,
) -> Any:
    """``load or compute-and-save``. The one place the envelope lives.

    ``force`` skips the read but still writes, which is what ``--force`` and ``--refresh-nodes``
    want: recompute this artifact, keep every other one.
    """
    if not force:
        cached = load_cached(path, stats=stats)
        if cached is not None:
            return cached
    value = compute()
    if value is not None:
        save_cached(path, value, stats=stats)
    return value


def versioned_call(
    path: Path,
    compute: Callable[[], Any],
    *,
    version: str,
    version_key: str = "prompt_version",
    force: bool = False,
    stats: CacheStats | None = None,
) -> Any:
    """Like :func:`cached_call`, but a version mismatch recomputes instead of going stale.

    The convention comes from ``p01_e2_novelty_gate``/``p04_e1_dim_agent_ablation``: a cached
    artifact records the prompt version that produced it, and a bumped ``PROMPT_VERSIONS`` entry
    invalidates it. Without this, editing a prompt changes nothing on a warm cache and the
    iteration reports the old prompt's score as the new prompt's result — a silent false
    negative, which is the worst kind for a loop that writes permanent ledger rows.
    """
    if not force:
        cached = load_cached(path, stats=stats)
        if cached is not None and isinstance(cached, dict) and cached.get(version_key) == version:
            return cached
    value = compute()
    if isinstance(value, dict):
        value.setdefault(version_key, version)
    if value is not None:
        save_cached(path, value, stats=stats)
    return value


class ImmutableStore:
    """A write-once cache for external facts — S2 nodes, edges, search results.

    ``get_or_fetch`` never refetches an existing key. That is the point: Semantic Scholar's
    answers drift, and a loop whose metric moves because an upstream index was reindexed is
    measuring the weather. ``refresh=True`` is the deliberate, recorded exception, and the run
    manifest reports ``n_from_cache`` / ``n_fetched`` so a cache-cold run is visibly not
    comparable to a warm one.
    """

    def __init__(self, stage: str, *, root: Path | None = None, shard: bool = True) -> None:
        self.stage = stage
        self.root = root or CACHE_DIR
        self.shard = shard
        self.n_from_cache = 0
        self.n_fetched = 0
        self._lock = threading.Lock()

    def path_for(self, key: str) -> Path:
        return stage_path(self.stage, key, root=self.root, shard=self.shard)

    def peek(self, key: str) -> Any | None:
        return load_cached(self.path_for(key))

    def has(self, key: str) -> bool:
        return self.path_for(key).exists()

    def get_or_fetch(
        self,
        key: str,
        fetch: Callable[[], Any],
        *,
        refresh: bool = False,
    ) -> Any:
        path = self.path_for(key)
        if not refresh:
            cached = load_cached(path)
            if cached is not None:
                with self._lock:
                    self.n_from_cache += 1
                return cached
        value = fetch()
        if value is not None:
            save_cached(path, value)
        with self._lock:
            self.n_fetched += 1
        return value

    def stats(self) -> dict:
        return {
            "stage": self.stage,
            "n_from_cache": self.n_from_cache,
            "n_fetched": self.n_fetched,
        }
