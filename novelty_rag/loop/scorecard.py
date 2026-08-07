"""One PNG per iteration, on a fixed template. The loop's log, readable at a glance.

Four panels, always the same four, always in the same places — that is the point of a fixed
template. Forty of these in a directory should be flippable like a stack of cards, and a panel
that moves between iterations breaks that.

    ┌──────────────────────────────────────────────────────────────────┐
    │ #7  KEEP   channels.hyde.enabled=True        41 calls · 96s      │  header band
    ├───────────────────────────────┬──────────────────────────────────┤
    │ headline metric vs iteration  │  per-paper hit / miss strip      │
    ├───────────────────────────────┼──────────────────────────────────┤
    │ channel contribution          │  stagnation + Δ interval         │
    └───────────────────────────────┴──────────────────────────────────┘

**Deterministic by construction.** No timestamp is drawn — it lives in ``manifest.json`` — axis
limits are derived from the data rather than from autoscaling where that would wobble, and every
ordering is explicit. Re-rendering an unchanged iteration produces a byte-identical file, which
is what makes the whole directory diffable and what one of the tests asserts.

The palette is the project's, lifted from ``experiments/compare/charts.py``: fixed categorical
slots never cycled, the incumbent drawn in neutral ink rather than a hue because it is a
reference and not a competitor, and a direct value label on every mark — three of the five
palette slots fall below 3:1 on this surface, so colour is never the only channel.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# ── design tokens, matching experiments/compare/charts.py ─────────────────────────
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_MUTED = "#8a8880"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
#: The incumbent is a reference, not a competitor: neutral ink, dashed, never a hue.
INCUMBENT_INK = "#52514e"
DPI = 200

STATUS_STYLE: dict[str, tuple[str, str]] = {
    "keep": ("#1baf7a", "KEEP"),
    "discard": ("#8a8880", "DISCARD"),
    "crash": ("#eb6834", "CRASH"),
    "over_budget": ("#eda100", "OVER BUDGET"),
}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT_PRIMARY, "axes.titlesize": 11, "axes.titleweight": "600",
        "axes.titlelocation": "left", "axes.titlepad": 10, "axes.labelsize": 9,
        "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "font.size": 9, "legend.frameon": False, "legend.fontsize": 8.5,
        "figure.dpi": DPI,
    })


def _strip_spines(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)


def _header(ax, row: dict, policy_hash: str, note: str) -> None:
    ax.set_axis_off()
    colour, label = STATUS_STYLE.get(row["status"], (TEXT_MUTED, row["status"].upper()))
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                           facecolor=colour, alpha=0.10, edgecolor="none"))
    ax.text(0.012, 0.62, f"#{row['iteration']}", transform=ax.transAxes,
            fontsize=19, fontweight="700", color=TEXT_PRIMARY, va="center")
    ax.text(0.055, 0.62, label, transform=ax.transAxes,
            fontsize=12, fontweight="700", color=colour, va="center")
    ax.text(0.055, 0.22, row.get("change") or "(baseline)", transform=ax.transAxes,
            fontsize=10.5, color=TEXT_PRIMARY, va="center", family="monospace")
    right = f"{row['calls']} calls · {row['seconds']:.0f}s · policy {policy_hash[:8]}"
    ax.text(0.988, 0.62, right, transform=ax.transAxes,
            fontsize=9, color=TEXT_SECONDARY, ha="right", va="center")
    if note:
        ax.text(0.988, 0.22, note[:90], transform=ax.transAxes,
                fontsize=8.5, color=TEXT_MUTED, ha="right", va="center", style="italic")


def _trace(ax, trace: Sequence[dict], row: dict, incumbent: float | None) -> None:
    """The headline metric across iterations, with this run's CI drawn as a band."""
    xs = [r["iteration"] for r in trace]
    ys = [r["value"] for r in trace]
    if xs:
        ax.plot(xs, ys, "-o", color=SERIES[0], linewidth=1.6, markersize=4.5, zorder=3)
        lows = [r["ci_low"] if r["ci_low"] is not None else r["value"] for r in trace]
        highs = [r["ci_high"] if r["ci_high"] is not None else r["value"] for r in trace]
        ax.fill_between(xs, lows, highs, color=SERIES[0], alpha=0.12, linewidth=0, zorder=1)
        ax.annotate(f"{ys[-1]:.3f}", (xs[-1], ys[-1]), textcoords="offset points",
                    xytext=(6, 4), fontsize=9, color=SERIES[0], fontweight="600")
    if incumbent is not None:
        ax.axhline(incumbent, color=INCUMBENT_INK, linestyle="--", linewidth=1.2, zorder=2)
        ax.annotate("incumbent", (xs[0] if xs else 0, incumbent), textcoords="offset points",
                    xytext=(2, 4), fontsize=8, color=INCUMBENT_INK)
    # Fixed, not autoscaled: an axis that rescales every iteration makes the stack unflippable.
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(0.5, max([*xs, row["iteration"]], default=1) + 0.5)
    ax.set_xlabel("iteration")
    ax.set_ylabel(row.get("metric") or "recall_absent@20")
    ax.set_title("Headline metric")
    _strip_spines(ax)


def _hit_strip(ax, per_paper: Sequence[dict]) -> None:
    """One bar per paper: golds found out of golds available. Raw counts, not just a rate."""
    rows = sorted(per_paper, key=lambda r: r["stem"])
    if not rows:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "no scored papers", ha="center", va="center", color=TEXT_MUTED)
        return
    labels = [r["stem"] for r in rows]
    totals = [r["n_scoop"] for r in rows]
    hits = [r["n_scoop_hit"] for r in rows]
    y = range(len(rows))
    ax.barh(list(y), totals, color=GRID, height=0.62, zorder=1)
    ax.barh(list(y), hits, color=SERIES[2], height=0.62, zorder=2)
    for i, (hit, total) in enumerate(zip(hits, totals)):
        ax.text(total + 0.12, i, f"{hit}/{total}", va="center", fontsize=8.5,
                color=TEXT_SECONDARY)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(totals) + 1.2)
    ax.set_xlabel("gold scoops found / available")
    ax.set_title("Per paper")
    ax.grid(axis="y", visible=False)
    _strip_spines(ax)


def _channels(ax, contribution: dict[str, int]) -> None:
    if not contribution:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "no channel found a gold yet", ha="center", va="center",
                color=TEXT_MUTED, fontsize=9)
        ax.set_title("Channel contribution")
        return
    names = list(contribution)
    values = [contribution[n] for n in names]
    ax.bar(names, values, color=[SERIES[i % len(SERIES)] for i in range(len(names))],
           width=0.62)
    for i, v in enumerate(values):
        ax.text(i, v + max(values) * 0.03, str(v), ha="center", fontsize=8.5,
                color=TEXT_SECONDARY, fontweight="600")
    ax.set_ylim(0, max(values) * 1.22)
    ax.set_ylabel("gold hits")
    ax.set_title("Which channel found them")
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", rotation=20)
    _strip_spines(ax)


def _decision(ax, row: dict, stagnation: int, patience: int) -> None:
    """The accept test, drawn as the interval it actually is."""
    ax.set_title("Accept test and stagnation")
    delta, lo, hi = row.get("delta"), row.get("delta_ci_low"), row.get("delta_ci_high")
    ax.axvline(0.0, color=TEXT_MUTED, linewidth=1.0, linestyle="-", zorder=1)
    if delta is not None:
        lo = delta if lo is None else lo
        hi = delta if hi is None else hi
        clears = lo > 0
        colour = SERIES[2] if clears else TEXT_MUTED
        ax.plot([lo, hi], [1, 1], color=colour, linewidth=3.0, solid_capstyle="round", zorder=3)
        ax.plot([delta], [1], "o", color=colour, markersize=7, zorder=4)
        ax.text(delta, 1.3, f"Δ {delta:+.3f}  [{lo:+.3f}, {hi:+.3f}]", ha="center",
                fontsize=9, color=colour, fontweight="600")
        ax.text(0.0, 0.45,
                "kept: interval clears zero" if clears
                else "discarded: interval straddles zero",
                ha="center", fontsize=8.5, color=TEXT_SECONDARY)
        span = max(abs(lo), abs(hi), 0.05) * 1.4
        ax.set_xlim(-span, span)
    else:
        ax.text(0.0, 1.0, "no incumbent to compare against", ha="center", fontsize=9,
                color=TEXT_MUTED)
        ax.set_xlim(-1, 1)

    ax.barh([0.1], [stagnation], height=0.16, color=SERIES[1] if stagnation else GRID,
            left=-0.0, zorder=3)
    ax.text(0.0, -0.22, f"stagnation {stagnation}/{patience}"
                        + ("  — hatch open" if stagnation >= patience else ""),
            ha="center", fontsize=8.5,
            color=SERIES[1] if stagnation >= patience else TEXT_SECONDARY)
    ax.set_ylim(-0.45, 1.7)
    ax.set_yticks([])
    ax.set_xlabel("paired Δ on the headline metric")
    ax.grid(axis="y", visible=False)
    _strip_spines(ax)


def render(path: Path | str, *, row: dict, trace: Sequence[dict], summary: dict,
           policy_hash: str, incumbent: float | None = None, stagnation: int = 0,
           patience: int = 5, note: str = "") -> Path:
    """Write one iteration's scorecard. Returns the path."""
    apply_style()
    fig = plt.figure(figsize=(12, 7.5))
    grid = fig.add_gridspec(
        3, 2, height_ratios=[0.42, 1.25, 1.0], hspace=0.55, wspace=0.24,
        left=0.06, right=0.975, top=0.95, bottom=0.09,
    )
    _header(fig.add_subplot(grid[0, :]), row, policy_hash, note)
    _trace(fig.add_subplot(grid[1, 0]), trace, row, incumbent)
    _hit_strip(fig.add_subplot(grid[1, 1]), summary.get("per_paper") or [])
    _channels(fig.add_subplot(grid[2, 0]), summary.get("channel_contribution") or {})
    _decision(fig.add_subplot(grid[2, 1]), row, stagnation, patience)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # `metadata={}` strips matplotlib's CreationDate, which would otherwise make every render
    # of an unchanged iteration a different file and the whole directory undiffable.
    fig.savefig(target, dpi=DPI, facecolor=SURFACE, metadata={})
    plt.close(fig)
    return target


def contact_sheet(paths: Sequence[Path], out: Path | str, *, columns: int = 3) -> Path | None:
    """Every iteration on one page — the thing you actually look at after an overnight run."""
    import matplotlib.image as mpimg

    if not paths:
        return None
    apply_style()
    rows = (len(paths) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(6 * columns, 3.9 * rows))
    flat = list(axes.flat) if hasattr(axes, "flat") else [axes]
    for ax, path in zip(flat, paths):
        ax.imshow(mpimg.imread(path))
        ax.set_axis_off()
    for ax in flat[len(paths):]:
        ax.set_axis_off()
    fig.tight_layout()
    target = Path(out)
    fig.savefig(target, dpi=110, facecolor=SURFACE, metadata={})
    plt.close(fig)
    return target
