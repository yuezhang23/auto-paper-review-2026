"""The policy: schema, validation, and the sub-hashes the whole cost model rests on.

``policy.yaml`` is the ``train.py`` analogue — the one file the loop rewrites. This module is
what makes that safe and what makes it cheap.

**Safe.** :func:`validate` rejects a policy that could win without improving. The load-bearing
check is ``max(bench.K_VALUES) <= final_cap <= 60``: ``recall@k`` reads only the top *k*, so as
long as the pool is *k* deep the cap cannot influence the metric at all — enlarging it appends
candidates below rank *k*. Allow a cap below 40 and ``recall@40`` quietly becomes "recall at
whatever the pool happened to hold", which a policy improves by simply asking for more. The seed
and the *k* values are not here and cannot be put here; they live in ``bench/``.

**Cheap.** The policy hashes into **three** sub-hashes rather than one, because the cost of an
iteration depends entirely on which part changed:

===================  ==========================================================
sub-hash             moves when…
===================  ==========================================================
``query``            a channel's enablement or query count changes, or a prompt
``channels``         the query sub-hash moves, or expansion changes
``judge``            the adjudication parameters change
===================  ==========================================================

Fusion weights and ``final_cap`` are in **none** of them. Retune those and the next iteration
re-fuses cached channel output and issues zero API calls — which is the difference between a loop
that can run 40 iterations and one that cannot afford five.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from novelty_rag import POLICY_SCHEMA_VERSION, PROMPT_VERSIONS
from novelty_rag.bench import K_VALUES
from novelty_rag.core.envelope import short_hash
from novelty_rag.system import POLICY_PATH

#: The channels shipped in the box. A stagnation-hatch module registers itself by adding a name
#: here *and* a module under ``channels/`` — validation fails a policy naming one without the
#: other, so a half-landed idea cannot silently score as the baseline.
BUILTIN_CHANNELS: tuple[str, ...] = (
    "title", "abstract", "per_claim", "hyde", "method_terms",
)

#: The cap's allowed range. Lower bound from ``bench.K_VALUES``; upper bound is a cost ceiling —
#: every candidate past it is adjudicator context nobody reads.
MIN_FINAL_CAP = max(K_VALUES)
MAX_FINAL_CAP = 60

#: Guards against a policy that is technically valid and practically a denial-of-service.
MAX_QUERIES_PER_CHANNEL = 8
MAX_CITATION_HOPS = 2


@dataclass(frozen=True)
class Channel:
    name: str
    enabled: bool = False
    weight: float = 1.0
    n_queries: int = 1

    def to_dict(self) -> dict:
        return {"enabled": self.enabled, "weight": self.weight, "n_queries": self.n_queries}


@dataclass(frozen=True)
class Policy:
    """One configuration of the system under test."""

    channels: dict[str, Channel] = field(default_factory=dict)
    expansion: dict[str, Any] = field(default_factory=dict)
    fusion: dict[str, Any] = field(default_factory=dict)
    rerank: dict[str, Any] = field(default_factory=dict)
    final_cap: int = 50
    judge: dict[str, Any] = field(default_factory=dict)
    schema_version: int = POLICY_SCHEMA_VERSION
    notes: str = ""
    source_path: Path | None = None

    # ── views ─────────────────────────────────────────────────────────────────────
    @property
    def enabled_channels(self) -> tuple[Channel, ...]:
        """Enabled channels in a fixed order, so a run is reproducible."""
        return tuple(c for _, c in sorted(self.channels.items()) if c.enabled)

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "notes": self.notes,
            "channels": {name: c.to_dict() for name, c in sorted(self.channels.items())},
            "expansion": dict(sorted(self.expansion.items())),
            "fusion": dict(sorted(self.fusion.items())),
            "rerank": dict(sorted(self.rerank.items())),
            "final_cap": self.final_cap,
            "judge": dict(sorted(self.judge.items())),
        }

    # ── hashing ───────────────────────────────────────────────────────────────────
    def channel_subhash(self, name: str) -> str:
        """Moves when *this one channel's* queries would change. Nothing else touches it.

        Per-channel rather than global, and that is not a micro-optimization. With one shared
        query hash, enabling a free deterministic channel invalidated every *other* channel's
        cached queries and re-spent a full paper's worth of calls to add a channel that costs
        none — which would make "try turning this on" the most expensive move in the sweep, for
        no reason.
        """
        channel = self.channels.get(name)
        return short_hash({
            "name": name,
            "n_queries": channel.n_queries if channel else 0,
            "prompts": {k: PROMPT_VERSIONS[k] for k in ("query", "hyde")},
        }, length=10)

    @property
    def query_subhash(self) -> str:
        """Moves when the queries *any* channel would issue change.

        Kept as the coarse identity for the manifest and for :attr:`channels_subhash`; the
        per-channel hashes above are what the query cache actually keys on.
        """
        return short_hash({
            "channels": {
                name: {"enabled": c.enabled, "n_queries": c.n_queries}
                for name, c in sorted(self.channels.items())
            },
            "prompts": {k: PROMPT_VERSIONS[k] for k in ("query", "hyde")},
        }, length=10)

    @property
    def channels_subhash(self) -> str:
        """Moves when the *candidates a channel returns* change.

        Includes the query sub-hash: different queries mean different results. Excludes fusion
        and the cap, which reorder and truncate what the channels already produced.
        """
        return short_hash({
            "query": self.query_subhash,
            "expansion": dict(sorted(self.expansion.items())),
        }, length=10)

    @property
    def judge_subhash(self) -> str:
        return short_hash({
            "judge": dict(sorted(self.judge.items())),
            "prompt": PROMPT_VERSIONS.get("adjudicate", "adjudicate.v1"),
        }, length=10)

    @property
    def policy_hash(self) -> str:
        """Identity of the whole policy. Names run directories and ledger rows."""
        return short_hash(self.to_dict(), length=12)

    def subhashes(self) -> dict[str, str]:
        return {
            "query": self.query_subhash,
            "channels": self.channels_subhash,
            "judge": self.judge_subhash,
            "policy": self.policy_hash,
        }

    def describe(self) -> dict:
        return {
            **self.to_dict(),
            "policy_hash": self.policy_hash,
            "subhashes": self.subhashes(),
            "enabled_channels": [c.name for c in self.enabled_channels],
            "source_path": str(self.source_path) if self.source_path else None,
        }


# ── loading ───────────────────────────────────────────────────────────────────────

def from_dict(payload: dict, *, source_path: Path | None = None) -> Policy:
    raw_channels = payload.get("channels") or {}
    channels = {
        name: Channel(
            name=name,
            enabled=bool((spec or {}).get("enabled", False)),
            weight=float((spec or {}).get("weight", 1.0)),
            n_queries=int((spec or {}).get("n_queries", 1)),
        )
        for name, spec in raw_channels.items()
    }
    return Policy(
        channels=channels,
        expansion=dict(payload.get("expansion") or {}),
        fusion=dict(payload.get("fusion") or {}),
        rerank=dict(payload.get("rerank") or {}),
        final_cap=int(payload.get("final_cap", 50)),
        judge=dict(payload.get("judge") or {}),
        schema_version=int(payload.get("schema_version", POLICY_SCHEMA_VERSION)),
        notes=str(payload.get("notes") or ""),
        source_path=source_path,
    )


def load(path: Path | None = None) -> Policy:
    """Read and validate ``policy.yaml``. Raises on an invalid policy rather than degrading.

    Degrading would be the wrong failure here: a loop that silently repaired an invalid policy
    would write a ledger row attributing the repaired configuration's score to the proposed one,
    and the whole record of what was tried becomes fiction.
    """
    target = Path(path or POLICY_PATH)
    payload = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    policy = from_dict(payload, source_path=target)
    if problems := validate(policy):
        raise ValueError(
            f"{target} is not a valid policy:\n" + "\n".join(f"  - {p}" for p in problems)
        )
    return policy


#: Re-emitted on every write. ``yaml.safe_dump`` cannot round-trip comments, so without this the
#: loop's first accepted iteration silently strips the documentation from the one file a human is
#: expected to read and edit by hand.
_HEADER = """\
# The tunable surface. The loop edits this file and nothing else.
#
# REGENERATED by novelty_rag.system.policy.dump() — comments below this header are preserved by
# being re-emitted from _HEADER, not by round-tripping. Add durable notes there, or in `notes:`.
#
# Two validation rules are not negotiable, and exist to close the two obvious ways of scoring
# better without retrieving better:
#
#   * final_cap is clamped to [40, 60]. recall@k reads only the top k, so as long as the pool is
#     k deep the cap cannot move the metric — but allow a cap below 40 and recall@40 silently
#     becomes "recall at whatever the pool happened to hold".
#   * bench/ owns the bootstrap seed and the k values. They are not here, and validate() rejects
#     any policy that tries to introduce them.
#
# Cost model: every field belongs to at most one sub-hash (see policy.py). Changing a channel's
# n_queries re-spends that ONE channel's queries. Changing a fusion weight, fusion.k or final_cap
# re-spends NOTHING — the next iteration re-fuses cached channel output for free.
"""


def dump(policy: Policy, path: Path | None = None) -> Path:
    """Write a policy back. Used by the loop to apply a proposed edit."""
    target = Path(path or policy.source_path or POLICY_PATH)
    body = yaml.safe_dump(policy.to_dict(), sort_keys=False, default_flow_style=False)
    target.write_text(_HEADER + "\n" + body, encoding="utf-8")
    return target


def mutate(policy: Policy, changes: dict[str, Any]) -> Policy:
    """A copy with a nested dotted-path edit applied — ``{"fusion.k": 30}``.

    The loop proposes changes in this form rather than handing over a whole YAML document, so a
    proposal is a *diff* that can be printed on a scorecard in one line, and so a model cannot
    quietly drop a field it forgot to restate.
    """
    payload = copy.deepcopy(policy.to_dict())
    for dotted, value in changes.items():
        parts = dotted.split(".")
        cursor: Any = payload
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = value
    return from_dict(payload, source_path=policy.source_path)


# ── validation ────────────────────────────────────────────────────────────────────

def available_channels() -> set[str]:
    """Builtins plus any module the stagnation hatch has landed under ``channels/``."""
    from novelty_rag.system import CHANNELS_DIR

    extra = set()
    if CHANNELS_DIR.is_dir():
        extra = {p.stem for p in CHANNELS_DIR.glob("*.py") if not p.stem.startswith("_")}
    return set(BUILTIN_CHANNELS) | extra


def validate(policy: Policy) -> list[str]:
    """Structural problems, most serious first. ``[]`` means the policy may run."""
    problems: list[str] = []

    if policy.schema_version != POLICY_SCHEMA_VERSION:
        problems.append(
            f"schema_version {policy.schema_version} != {POLICY_SCHEMA_VERSION}; a policy "
            f"written against another schema would be read with fields silently defaulted"
        )

    known = available_channels()
    for name, channel in sorted(policy.channels.items()):
        if name not in known:
            problems.append(
                f"channel {name!r} is neither a builtin nor a module under system/channels/ — "
                f"a half-landed idea would silently score as the baseline"
            )
        if channel.n_queries < 0 or channel.n_queries > MAX_QUERIES_PER_CHANNEL:
            problems.append(
                f"channel {name!r}: n_queries {channel.n_queries} outside "
                f"[0, {MAX_QUERIES_PER_CHANNEL}]"
            )
        if channel.enabled and channel.n_queries == 0:
            problems.append(f"channel {name!r} is enabled but issues no queries")
        if channel.weight < 0:
            problems.append(f"channel {name!r}: negative weight {channel.weight}")

    if not policy.enabled_channels:
        problems.append("no channel is enabled; the system would retrieve nothing")

    if not (MIN_FINAL_CAP <= policy.final_cap <= MAX_FINAL_CAP):
        problems.append(
            f"final_cap {policy.final_cap} outside [{MIN_FINAL_CAP}, {MAX_FINAL_CAP}]. The lower "
            f"bound is max(bench.K_VALUES): below it, recall@{MIN_FINAL_CAP} would silently "
            f"become 'recall at whatever the pool held', which a policy improves by asking for "
            f"more rather than by retrieving better"
        )

    hops = int(policy.expansion.get("citation_hops", 0) or 0)
    if hops < 0 or hops > MAX_CITATION_HOPS:
        problems.append(f"expansion.citation_hops {hops} outside [0, {MAX_CITATION_HOPS}]")

    if policy.fusion.get("method", "rrf") != "rrf":
        problems.append(f"fusion.method {policy.fusion.get('method')!r} is not implemented")
    if int(policy.fusion.get("k", 60) or 0) <= 0:
        problems.append("fusion.k must be positive")

    max_claims = int(policy.judge.get("max_claims", 3) or 0)
    if not (1 <= max_claims <= 5):
        problems.append(
            f"judge.max_claims {max_claims} outside [1, 5]; the vendored contract caps novelty "
            f"claims at 3 and more than 5 stops being a claim list"
        )

    # A policy may not name a bench constant, however it spells it. This catches the whole class
    # of "move the goalposts into the tunable file" edits in one check, including a future field
    # nobody thought to validate individually.
    forbidden = {"seed", "bootstrap_seed", "k_values", "n_bootstrap", "headline_metric"}
    flat = policy.to_dict()
    for section in ("fusion", "judge", "expansion", "rerank"):
        for key in flat.get(section) or {}:
            if key.lower() in forbidden:
                problems.append(
                    f"{section}.{key} is a benchmark constant and cannot live in the policy; "
                    f"a tunable seed is the purest possible way to make the test easier"
                )
    return problems
