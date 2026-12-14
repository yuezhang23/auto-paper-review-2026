"""The adjudication contract, vendored from ``experiments/p01_e2_novelty_gate``.

**Vendored rather than imported, and that is not laziness.** This package may not import
``experiments.*`` — an AST scan in ``tests/test_boundaries.py`` enforces it — because that layer
is organized around prior-work slots and carries its own corpus, cache and arm machinery.
Depending on it would make this benchmark's results move when an unrelated experiment was
refactored.

But a silent copy rots. So the copy is **mechanical** (``vendored_contract.json``, generated from
the upstream module objects rather than retyped) and **checked**:
``tests/test_vendored_contract.py`` imports the upstream — the tests are the one place allowed to
cross the boundary — and fails when the two drift. That asymmetry is the whole point of the
boundary rule: the test reaches across so the shipped code does not have to.

What is preserved is DeepReviewer 2.0's actual released contract, which this repo already got
wrong once by reimplementing from the paper alone:

- at most **three** claims, performance-only claims excluded;
- comparability is **three explicit criteria** — same task, same dataset, same primary metric —
  each ``yes``/``no``/``unknown``, because abstracts usually do not name their benchmark;
- **an unmet evidence gate must downgrade to ``unclear``**, never default to ``supported``.
  Inverting that last one turned absence of evidence into evidence of novelty and drove 14 of 22
  papers to maximum novelty support.

Loaded lazily through a module ``__getattr__``. A module-level read would make importing this
file cost a JSON parse, and both ``--dry-run`` and the offline tests claim to be free — a claim
that decays one convenient module-level read at a time.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

CONTRACT_PATH = Path(__file__).resolve().parent / "vendored_contract.json"

#: How a verdict maps onto a graph edge. This is *our* mapping, not DeepReviewer's — their
#: contract answers "is this claim novel", and the graph answers "which prior work bears on which
#: claim, and how hard". ``unclear`` and ``supported`` deliberately produce **no edge**: an edge
#: is an assertion, and the conservative tag exists precisely to decline to assert one.
VERDICT_TO_EDGE: dict[str, str] = {
    "substantially_overlapped": "anticipated_by",
    "partially_overlapping": "partially_overlaps",
    "supported": "",
    "unclear": "",
}

#: Names served from the vendored JSON, mapped to their section in it.
_LAZY: dict[str, tuple[str, str]] = {
    "SOURCE": ("", "_source"),
    "CLAIM_TYPES": ("vocabularies", "CLAIM_TYPES"),
    "CLAIM_STRENGTHS": ("vocabularies", "CLAIM_STRENGTHS"),
    "VERDICTS": ("vocabularies", "VERDICTS"),
    "DECIDED": ("vocabularies", "DECIDED"),
    "CONFIDENCE": ("vocabularies", "CONFIDENCE"),
    "CLAIMS_TOOL": ("tools", "CLAIMS_TOOL"),
    "ADJUDICATE_TOOL": ("tools", "ADJUDICATE_TOOL"),
    "CLAIMS_SYSTEM": ("prompts", "CLAIMS_SYSTEM"),
    "CLAIMS_USER": ("prompts", "CLAIMS_USER"),
    "ADJUDICATE_SYSTEM": ("prompts", "ADJUDICATE_SYSTEM"),
    "ADJUDICATE_USER": ("prompts", "ADJUDICATE_USER"),
    "CLAIM_CONTEXT_CHARS": ("constants", "CLAIM_CONTEXT_CHARS"),
    "CONCLUSION_CHARS": ("constants", "CONCLUSION_CHARS"),
}

#: These are tuples in the upstream and must stay tuples here, or a schema built from them
#: would serialize as a different JSON type and the two contracts would not be byte-comparable.
_AS_TUPLE = frozenset({"CLAIM_TYPES", "CLAIM_STRENGTHS", "VERDICTS", "DECIDED", "CONFIDENCE"})


@lru_cache(maxsize=1)
def payload() -> dict[str, Any]:
    """The whole vendored contract. Parsed once, on first use."""
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def __getattr__(name: str) -> Any:  # PEP 562
    try:
        section, key = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = payload()[key] if not section else payload()[section][key]
    return tuple(value) if name in _AS_TUPLE else value


def __dir__() -> list[str]:  # pragma: no cover - REPL affordance
    return sorted({*globals(), *_LAZY})


__all__ = [*sorted(_LAZY), "VERDICT_TO_EDGE", "CONTRACT_PATH", "payload"]
