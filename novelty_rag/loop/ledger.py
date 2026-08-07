"""The append-only record of what was tried and what happened.

TSV, one row per iteration, never rewritten. Append-only is the whole point: the ledger is the
only artifact that survives a loop, and a loop that could rewrite its own history could not be
audited by the person reading it in the morning.

``status`` is the column that matters, and it has four values rather than two:

=================  ==============================================================
``keep``           the paired interval cleared zero; the policy was adopted
``discard``        it did not; the policy was reverted
``crash``          the run raised; nothing is known about the policy
``over_budget``    the call budget stopped the run; the score is partial and unused
=================  ==============================================================

Collapsing ``crash`` and ``over_budget`` into ``discard`` would be the tempting simplification
and it would be wrong: a discarded policy has been *measured and rejected*, and the proposer
should not try it again. A crashed one has not been measured at all, and re-proposing it after
the bug is fixed is exactly right.
"""
from __future__ import annotations

import csv
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

STATUSES: tuple[str, ...] = ("keep", "discard", "crash", "over_budget")

COLUMNS: tuple[str, ...] = (
    "iteration", "status", "policy_hash", "parent_hash", "change",
    "metric", "value", "ci_low", "ci_high", "n",
    "delta", "delta_ci_low", "delta_ci_high",
    "edge_precision", "argument_recall",
    "calls", "seconds", "stagnation", "note",
)


@dataclass
class Row:
    iteration: int
    status: str
    policy_hash: str
    parent_hash: str = ""
    #: The proposed edit as one line — ``fusion.k=30`` — so the ledger is skimmable.
    change: str = ""
    metric: str = ""
    value: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    n: int = 0
    delta: float | None = None
    delta_ci_low: float | None = None
    delta_ci_high: float | None = None
    edge_precision: float | None = None
    argument_recall: float | None = None
    calls: int = 0
    seconds: float = 0.0
    stagnation: int = 0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Typed, for the scorecard. ``None`` stays ``None`` — an absent CI is not a zero."""
        return asdict(self)

    def to_row(self) -> dict[str, Any]:
        """Flattened for TSV, where the only way to write ``None`` is an empty cell."""
        payload = asdict(self)
        return {k: ("" if payload[k] is None else payload[k]) for k in COLUMNS}


@dataclass
class Ledger:
    path: Path
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with self.path.open("w", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fieldnames=COLUMNS, delimiter="\t").writeheader()

    def append(self, row: Row) -> None:
        if row.status not in STATUSES:
            raise ValueError(f"unknown ledger status {row.status!r}; expected one of {STATUSES}")
        with self._lock, self.path.open("a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=COLUMNS, delimiter="\t").writerow(row.to_row())

    def rows(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open(newline="", encoding="utf-8") as fh:
            return [self._typed(r) for r in csv.DictReader(fh, delimiter="\t")]

    @staticmethod
    def _typed(raw: dict[str, str]) -> dict[str, Any]:
        out: dict[str, Any] = dict(raw)
        for key in ("iteration", "n", "calls", "stagnation"):
            out[key] = int(raw.get(key) or 0)
        for key in ("value", "ci_low", "ci_high", "delta", "delta_ci_low", "delta_ci_high",
                    "edge_precision", "argument_recall", "seconds"):
            out[key] = float(raw[key]) if (raw.get(key) or "") != "" else None
        return out

    # ── what the driver and the proposer read back ────────────────────────────────
    def next_iteration(self) -> int:
        rows = self.rows()
        return (max((r["iteration"] for r in rows), default=0) + 1) if rows else 1

    def incumbent_hash(self) -> str:
        """The policy in force: the most recent ``keep``, or nothing yet."""
        for row in reversed(self.rows()):
            if row["status"] == "keep":
                return row["policy_hash"]
        return ""

    def stagnation(self) -> int:
        """Consecutive measured-and-rejected iterations since the last ``keep``.

        Crashes do not count. A run that never produced a number is not evidence that the knobs
        have stopped paying, and letting it advance the counter would open the code-writing
        hatch because of a transport error.
        """
        streak = 0
        for row in reversed(self.rows()):
            if row["status"] == "keep":
                break
            if row["status"] == "discard":
                streak += 1
        return streak

    def tried(self) -> set[str]:
        """Policy hashes already measured. The proposer must not re-propose these."""
        return {r["policy_hash"] for r in self.rows()
                if r["status"] in ("keep", "discard") and r["policy_hash"]}

    def best(self) -> dict[str, Any] | None:
        scored = [r for r in self.rows() if r["value"] is not None]
        return max(scored, key=lambda r: r["value"]) if scored else None

    def trace(self) -> list[dict[str, Any]]:
        """Every scored iteration in order — what the scorecard's metric panel plots."""
        return [r for r in self.rows() if r["value"] is not None]


def summarize(rows: Sequence[dict[str, Any]]) -> dict:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    scored = [r for r in rows if r["value"] is not None]
    return {
        "n_iterations": len(rows),
        "by_status": dict(sorted(counts.items())),
        "n_kept": counts.get("keep", 0),
        "best_value": max((r["value"] for r in scored), default=None),
        "first_value": scored[0]["value"] if scored else None,
        "total_calls": sum(r["calls"] for r in rows),
        "total_seconds": round(sum(r["seconds"] or 0 for r in rows), 1),
    }


def render(rows: Iterable[dict[str, Any]]) -> str:
    """The ledger as markdown, for the run report."""
    from novelty_rag.core import mdfmt as md

    glyph = {"keep": md.HIT, "discard": md.MISS, "crash": "💥", "over_budget": md.QUARANTINED}
    return md.md_table(
        ["#", "", "change", "value", "Δ vs incumbent", "calls", "s"],
        [
            [r["iteration"], glyph.get(r["status"], r["status"]), md.esc_cell(r["change"]),
             "—" if r["value"] is None else f"{r['value']:.3f}",
             "—" if r["delta"] is None else
             f"{r['delta']:+.3f} [{r['delta_ci_low']:+.3f}, {r['delta_ci_high']:+.3f}]"
             if r["delta_ci_low"] is not None else f"{r['delta']:+.3f}",
             r["calls"], f"{r['seconds']:.0f}" if r["seconds"] else "—"]
            for r in rows
        ],
    )
