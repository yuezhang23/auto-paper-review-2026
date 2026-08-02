"""Charts for the cross-experiment comparison.

Palette and marks follow the project's data-viz method. Specifics that are deliberate:

- **Categorical hues are assigned in fixed slot order and never cycled**, so an arm keeps
  its colour when another arm is added or filtered out.
- The five-slot palette is validated for *adjacent* pairs (categories along an axis: the
  box, violin and bar charts). It does **not** clear the all-pairs floors, so the scatter —
  where every mark can sit beside every other — carries identity with **direct labels** and
  a single hue instead of colour.
- Three slots fall below 3:1 contrast on the light surface, so the relief rule applies:
  every chart ships direct value labels, and the same numbers appear in the report table.
- Distributions are drawn as violin + box + jittered points together. At n=22 a violin
  alone implies a smoothness the data does not have, and the raw points are the honest
  layer — they show that some "distributions" are five distinct values.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# ── design tokens (light mode; see references/palette.md) ─────────────────────────
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_MUTED = "#8a8880"
GRID = "#e4e3df"

#: Fixed categorical order — slot 1..5. Never cycled, never reordered per chart.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
#: The human ceiling is a reference, not a competitor: neutral ink, dashed, never a hue.
HUMAN_INK = "#52514e"

DPI = 200


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT_PRIMARY,
        "axes.titlesize": 13,
        "axes.titleweight": "600",
        "axes.titlelocation": "left",
        "axes.titlepad": 14,
        "axes.labelsize": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "font.size": 10,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "figure.dpi": DPI,
    })


def _color(index: int) -> str:
    """Fixed-order assignment; past the palette we reuse the last slot rather than invent one."""
    return SERIES[index] if index < len(SERIES) else SERIES[-1]


def _finish(ax, *, title: str, subtitle: str = "", xlabel: str = "", ylabel: str = "") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    # Reserve room for the subtitle rather than letting it ride up into the title.
    ax.set_title(title, pad=30 if subtitle else 14)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=9.5,
                color=TEXT_SECONDARY, va="bottom")


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=DPI)
    plt.close(fig)
    return path


def _clean(values: Sequence[float | None]) -> np.ndarray:
    return np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)


# ── distribution: violin + box + points ───────────────────────────────────────────

def distribution_by_arm(series: dict[str, Sequence[float | None]], *, title: str,
                        ylabel: str, path: Path, subtitle: str = "",
                        as_percent: bool = False, human_key: str | None = None,
                        figsize=(9.5, 5.0)) -> Path:
    """One distribution per arm: violin for shape, box for quartiles, points for the truth."""
    apply_style()
    labels = list(series)
    data = [_clean(series[k]) for k in labels]
    fig, ax = plt.subplots(figsize=figsize)
    positions = np.arange(len(labels)) + 1

    for i, (pos, values, label) in enumerate(zip(positions, data, labels)):
        if values.size == 0:
            continue
        is_human = human_key is not None and label == human_key
        color = HUMAN_INK if is_human else _color(i)

        if values.size >= 3 and values.std() > 1e-9:
            parts = ax.violinplot([values], positions=[pos], widths=0.72,
                                  showextrema=False, showmedians=False)
            for body in parts["bodies"]:
                body.set_facecolor(color)
                body.set_alpha(0.16)
                body.set_edgecolor(color)
                body.set_linewidth(1.0)

        bp = ax.boxplot([values], positions=[pos], widths=0.20, patch_artist=True,
                        showfliers=False, medianprops=dict(color=SURFACE, linewidth=1.8),
                        whiskerprops=dict(color=color, linewidth=1.4),
                        capprops=dict(color=color, linewidth=1.4),
                        boxprops=dict(facecolor=color, edgecolor=color, linewidth=1.0,
                                      alpha=0.85))
        # Jittered raw points: at n=22 the reader should see the actual observations.
        rng = np.random.default_rng(7)
        ax.scatter(pos + rng.uniform(-0.16, 0.16, values.size), values,
                   s=16, color=color, alpha=0.55, linewidths=0.6,
                   edgecolors=SURFACE, zorder=3)
        # Direct label — the relief rule, since some slots are under 3:1 on this surface.
        mean = values.mean()
        text = f"{mean * 100:.0f}%" if as_percent else f"{mean:.2f}"
        ax.annotate(text, (pos, values.max()), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=9.5, color=TEXT_PRIMARY, fontweight="600")

    ax.set_xticks(positions)
    ax.set_xticklabels([_wrap(l) for l in labels])
    if as_percent:
        ax.yaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
    ax.set_xlim(0.4, len(labels) + 0.6)
    _finish(ax, title=title, subtitle=subtitle, ylabel=ylabel)
    return _save(fig, path)


def _wrap(label: str, width: int = 16) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(label, width)) or label


# ── paired deltas: forest plot ────────────────────────────────────────────────────

def paired_deltas(rows: Sequence[dict], *, title: str, path: Path, subtitle: str = "",
                  xlabel: str = "paired difference vs baseline", figsize=(9.0, 4.6)) -> Path:
    """Effect + 95% interval per arm. Intervals crossing zero are drawn muted."""
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    ypos = np.arange(len(rows))[::-1]

    for i, (row, y) in enumerate(zip(rows, ypos)):
        value, lo, hi = row.get("value"), row.get("ci_low"), row.get("ci_high")
        if value is None:
            continue
        significant = lo is not None and hi is not None and (lo > 0 or hi < 0)
        color = _color(row.get("slot", i)) if significant else TEXT_MUTED
        if lo is not None and hi is not None:
            ax.plot([lo, hi], [y, y], color=color, linewidth=2.0, solid_capstyle="round",
                    alpha=0.95 if significant else 0.6)
        ax.scatter([value], [y], s=64, color=color, zorder=3,
                   edgecolors=SURFACE, linewidths=1.6)
        ax.annotate(f"{value:+.3f}", (value, y), textcoords="offset points", xytext=(0, 11),
                    ha="center", fontsize=9, color=TEXT_PRIMARY, fontweight="600")

    ax.axvline(0, color=TEXT_SECONDARY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels([r["label"] for r in rows])
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.grid(axis="y", visible=False)
    _finish(ax, title=title, subtitle=subtitle, xlabel=xlabel)
    return _save(fig, path)


# ── alignment vs prediction ───────────────────────────────────────────────────────

def alignment_vs_prediction(points: Sequence[dict], *, path: Path,
                            majority: float | None = None,
                            human_x: float | None = None,
                            figsize=(8.6, 6.0)) -> Path:
    """The headline chart: does better alignment buy better acceptance prediction?

    Every point is directly labelled, so identity is carried by text rather than colour —
    the five-slot palette does not clear the all-pairs separation floors that a scatter
    needs, and a label is a stronger cue than a hue anyway.
    """
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)

    drawn = [p for p in points if p.get("x") is not None and p.get("y") is not None]
    xs = [p["x"] for p in drawn] + ([human_x] if human_x is not None else [])
    ys = [p["y"] for p in drawn] + ([majority] if majority is not None else [])

    # Set the limits BEFORE drawing reference lines: a majority baseline below every arm's
    # AUC would otherwise be clipped out of view, and annotations placed against a stale
    # axis range land off-canvas.
    if xs and ys:
        span_x = (max(xs) - min(xs)) or 0.05
        span_y = (max(ys) - min(ys)) or 0.05
        # Extra room on the right for direct labels, which carry identity here.
        ax.set_xlim(min(xs) - span_x * 0.18, max(xs) + span_x * 0.55)
        ax.set_ylim(min(ys) - span_y * 0.18, max(ys) + span_y * 0.22)
    x_lo, x_hi = ax.get_xlim()
    y_lo, y_hi = ax.get_ylim()

    if majority is not None:
        ax.axhline(majority, color=TEXT_MUTED, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
        ax.annotate(f"majority baseline {majority:.2f}", (x_lo, majority),
                    textcoords="offset points", xytext=(6, 6), fontsize=9, color=TEXT_MUTED)
    if human_x is not None:
        ax.axvline(human_x, color=HUMAN_INK, linewidth=1.2, linestyle=(0, (2, 3)), zorder=1)
        ax.annotate("human reviewer\ncoverage", (human_x, y_hi),
                    textcoords="offset points", xytext=(6, -8), fontsize=9,
                    color=HUMAN_INK, va="top")

    midpoint = x_lo + (x_hi - x_lo) * 0.62
    for point in drawn:
        x, y = point["x"], point["y"]
        ax.scatter([x], [y], s=150, color=_color(0), alpha=0.9, zorder=3,
                   edgecolors=SURFACE, linewidths=2.0)
        # Flip the label inward near the right edge so it never runs off the canvas.
        right = x > midpoint
        ax.annotate(point["label"], (x, y), textcoords="offset points",
                    xytext=(-13 if right else 13, 4),
                    ha="right" if right else "left",
                    fontsize=9.5, color=TEXT_PRIMARY, fontweight="600")

    ax.xaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
    _finish(ax,
            title="Alignment vs acceptance prediction",
            subtitle="Up and to the right is better. The two can move independently.",
            xlabel="major-issue coverage (share of decision-relevant human concerns raised)",
            ylabel="accept/reject AUC from the review's rating")
    return _save(fig, path)


# ── rating distributions against the human scale ──────────────────────────────────

def rating_distributions(series: dict[str, Sequence[float | None]],
                         human: Sequence[float | None], *, path: Path,
                         figsize=(9.5, 5.2)) -> Path:
    """Every arm's rating distribution beside the human average — the leniency picture."""
    apply_style()
    labels = ["Human (committee avg)"] + list(series)
    data = [_clean(human)] + [_clean(series[k]) for k in series]
    fig, ax = plt.subplots(figsize=figsize)
    positions = np.arange(len(labels)) + 1

    human_mean = data[0].mean() if data[0].size else None
    for i, (pos, values) in enumerate(zip(positions, data)):
        if values.size == 0:
            continue
        color = HUMAN_INK if i == 0 else _color(i - 1)
        if values.size >= 3 and values.std() > 1e-9:
            parts = ax.violinplot([values], positions=[pos], widths=0.75,
                                  showextrema=False, showmedians=False)
            for body in parts["bodies"]:
                body.set_facecolor(color)
                body.set_alpha(0.18)
                body.set_edgecolor(color)
                body.set_linewidth(1.0)
        rng = np.random.default_rng(11)
        ax.scatter(pos + rng.uniform(-0.17, 0.17, values.size), values,
                   s=22, color=color, alpha=0.6, edgecolors=SURFACE, linewidths=0.7, zorder=3)
        ax.plot([pos - 0.26, pos + 0.26], [values.mean()] * 2, color=color,
                linewidth=2.4, solid_capstyle="round", zorder=4)
        ax.annotate(f"{values.mean():.2f}", (pos, values.mean()),
                    textcoords="offset points", xytext=(0, 10), ha="center",
                    fontsize=9.5, color=TEXT_PRIMARY, fontweight="600")

    if human_mean is not None:
        ax.axhline(human_mean, color=HUMAN_INK, linewidth=1.1, linestyle=(0, (4, 3)), zorder=1)

    ax.set_xticks(positions)
    ax.set_xticklabels([_wrap(l) for l in labels])
    ax.set_xlim(0.4, len(labels) + 0.6)
    ax.set_ylim(0, 10.6)
    _finish(ax, title="Rating distributions against the human committee",
            subtitle="Dashed line is the human mean. Distance above it is leniency.",
            ylabel="rating (1–10)")
    return _save(fig, path)


# ── per-dimension deltas ──────────────────────────────────────────────────────────

def dimension_deltas(deltas: dict[str, dict[str, float]], dimension_labels: dict[str, str],
                     *, path: Path, figsize=(10.0, 5.4)) -> Path:
    """Mean (arm − human) per dimension, grouped by dimension.

    A signed quantity around zero, so the reference line is the message: bars above it are
    dimensions where we are more generous than the committee.
    """
    apply_style()
    dims = list(next(iter(deltas.values())).keys()) if deltas else []
    arms = list(deltas)
    fig, ax = plt.subplots(figsize=figsize)

    n = max(1, len(arms))
    width = min(0.8 / n, 0.26)
    base = np.arange(len(dims))

    for i, arm in enumerate(arms):
        offset = (i - (n - 1) / 2) * (width + 0.02)   # 2px-equivalent gap between fills
        values = [deltas[arm].get(d) for d in dims]
        ax.bar(base + offset, values, width=width, color=_color(i), label=arm,
               edgecolor=SURFACE, linewidth=1.2, zorder=2)

    ax.axhline(0, color=TEXT_SECONDARY, linewidth=1.2, zorder=3)
    ax.set_xticks(base)
    ax.set_xticklabels([_wrap(dimension_labels.get(d, d), 14) for d in dims], fontsize=9)
    ax.legend(loc="upper left", ncols=min(len(arms), 3))
    _finish(ax, title="Where each arm is more generous than the human committee",
            subtitle="Mean score difference per dimension (arm − human). Zero is agreement.",
            ylabel="score difference")
    return _save(fig, path)


# ── coverage composition ──────────────────────────────────────────────────────────

def coverage_breakdown(rows: Sequence[dict], *, path: Path, figsize=(9.0, 4.8)) -> Path:
    """Major vs minor coverage per arm, with the counts written on the marks."""
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    labels = [r["label"] for r in rows]
    y = np.arange(len(rows))[::-1]
    height = 0.34

    for offset, key, name, slot in ((height / 2 + 0.01, "major", "major issues", 0),
                                    (-height / 2 - 0.01, "minor", "minor issues", 2)):
        values = [r.get(key) or 0 for r in rows]
        ax.barh(y + offset, values, height=height, color=_color(slot), label=name,
                edgecolor=SURFACE, linewidth=1.2, zorder=2)
        for yi, (value, row) in zip(y + offset, zip(values, rows)):
            count = row.get(f"{key}_counts", "")
            ax.annotate(f"{value * 100:.0f}%  {count}", (value, yi),
                        textcoords="offset points", xytext=(6, 0), va="center",
                        fontsize=9, color=TEXT_PRIMARY)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v * 100:.0f}%")
    ax.set_xlim(0, max([r.get("major") or 0 for r in rows] + [0.1]) * 1.45)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    _finish(ax, title="Issue coverage by severity",
            subtitle="Share of the human committee's concerns each system also raised.",
            xlabel="coverage")
    return _save(fig, path)
