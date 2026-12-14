"""Markdown rendering helpers, tuned for artifacts that live in git.

The rendered reports are committed, so re-running the renderer on unchanged inputs must
produce a byte-identical file. That rules out timestamps (they live in the JSON envelope),
non-deterministic ordering, and prose re-wrapping — a re-wrap turns a one-word change into
a whole-paragraph diff.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Sequence

from experiments.common.stats import Estimate

COVERED = "✅"
MISSED = "❌"
EXTRA = "◇"
UNVERIFIED = "⚠️"


def esc_cell(text: Any) -> str:
    """Make a value safe inside a GFM table cell (single line, escaped pipes)."""
    s = "" if text is None else str(text)
    s = s.replace("\\", "\\\\").replace("|", "\\|")
    return re.sub(r"\s*\n\s*", " ", s).strip()


def md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]],
             align: Sequence[str] | None = None) -> str:
    """A GFM table. ``align`` entries are ``"l"``, ``"c"`` or ``"r"``."""
    headers = list(headers)
    sep = []
    for i in range(len(headers)):
        a = (align[i] if align and i < len(align) else "l").lower()
        sep.append({"l": "---", "c": ":---:", "r": "---:"}.get(a, "---"))
    lines = ["| " + " | ".join(esc_cell(h) for h in headers) + " |",
             "| " + " | ".join(sep) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(esc_cell(c) for c in row) + " |")
    return "\n".join(lines)


def fmt_num(value: float | None, digits: int = 3, *, pct: bool = False,
            signed: bool = False, dash: str = "—") -> str:
    if value is None:
        return dash
    try:
        v = float(value)
    except (TypeError, ValueError):
        return dash
    if v != v:  # NaN
        return dash
    if pct:
        s = f"{v * 100:.1f}%"
        return f"+{s}" if signed and v > 0 else s
    s = f"{v:.{digits}f}"
    return f"+{s}" if signed and v > 0 else s


#: Appended to an underpowered estimate. Marking beats hiding: an effect size with a wide
#: interval is information, and the interval already shows the uncertainty. Suppression is
#: reserved for cells so thin the number would be actively misleading (see `fmt_rate`, and
#: `suppress_underpowered=True` for rates broken out by a sparse category).
UNDERPOWERED_MARK = " †"


def fmt_estimate(est: Estimate | None, *, digits: int = 3, pct: bool = False,
                 signed: bool = False, show_n: bool = False, dash: str = "—",
                 suppress_underpowered: bool = False) -> str:
    """``0.376 [0.310, 0.445]`` — never a bare point estimate.

    An underpowered estimate keeps its value but gains a ``†``, so a reader sees both the
    effect and the warning. Pass ``suppress_underpowered=True`` where even showing the
    number would mislead — a coverage rate over three issues, say.
    """
    if not est or est.get("value") is None:
        n = (est or {}).get("n", 0)
        return f"n/a (n={n})" if n else dash
    if est.get("underpowered") and suppress_underpowered:
        return f"n/a (n={est.get('n', 0)})"
    body = fmt_num(est["value"], digits, pct=pct, signed=signed)
    lo, hi = est.get("ci_low"), est.get("ci_high")
    if lo is not None and hi is not None:
        body += f" [{fmt_num(lo, digits, pct=pct)}, {fmt_num(hi, digits, pct=pct)}]"
    if show_n:
        body += f" (n={est.get('n', 0)})"
    if est.get("underpowered"):
        body += UNDERPOWERED_MARK
    return body


def fmt_rate(covered: int, total: int, *, floor: int = 10) -> str:
    """``43% (6/14)``, or ``n/a (n=3)`` when the denominator is too small to mean anything."""
    if total <= 0:
        return "—"
    if total < floor:
        return f"n/a (n={total})"
    return f"{covered / total * 100:.0f}% ({covered}/{total})"


def blockquote(text: str, marker: str = "> ") -> str:
    lines = (text or "").strip().splitlines() or [""]
    return "\n".join(marker + line if line.strip() else marker.rstrip() for line in lines)


def bullets(items: Iterable[str], marker: str = "-") -> str:
    """One bullet per line so diffs stay line-granular."""
    out = [f"{marker} {str(i).strip()}" for i in items if str(i).strip()]
    return "\n".join(out) if out else "_(none)_"


def numbered(items: Iterable[str]) -> str:
    out = [f"{n}. {str(i).strip()}" for n, i in enumerate(items, 1) if str(i).strip()]
    return "\n".join(out) if out else "_(none)_"


def annotate_spans(text: str, spans: Sequence[tuple[int, int, str, str]]) -> str:
    """Wrap character ranges of ``text`` in markers.

    ``spans`` is ``[(start, end, prefix, suffix), ...]``. Insertions are applied
    right-to-left so earlier offsets stay valid, and any span overlapping one already
    applied is skipped rather than producing interleaved tags.
    """
    ordered = sorted((s for s in spans if 0 <= s[0] < s[1] <= len(text)),
                     key=lambda s: (s[0], -s[1]))
    kept: list[tuple[int, int, str, str]] = []
    last_end = -1
    for start, end, pre, suf in ordered:
        if start >= last_end:
            kept.append((start, end, pre, suf))
            last_end = end
    out = text
    for start, end, pre, suf in reversed(kept):
        out = out[:start] + pre + out[start:end] + suf + out[end:]
    return out


def section(title: str, body: str, level: int = 2) -> str:
    return f"{'#' * level} {title}\n\n{body.rstrip()}\n"


def details(summary: str, body: str) -> str:
    return f"<details><summary>{summary}</summary>\n\n{body.rstrip()}\n</details>"


def join_sections(parts: Iterable[str]) -> str:
    """Join blocks with exactly one blank line, ending in a single newline."""
    cleaned = [p.rstrip() for p in parts if p and p.strip()]
    return "\n\n".join(cleaned) + "\n"


def generated_banner(module: str) -> str:
    """No timestamp — deterministic output is worth more than a generation date."""
    return f"<!-- generated by {module} · do not edit by hand -->"


# ── report scaffolding ────────────────────────────────────────────────────────────
# A report has to be readable by someone who has not seen the code that produced it.
# These are the blocks every harness report needs in order to clear that bar, kept here
# so the three of them say the same thing in the same words.

#: How to read the numbers. Every report includes this verbatim.
NOTATION_NOTE = """\
- `0.302 [0.247, 0.353]` — the estimate followed by a **95% confidence interval**. Intervals
  are bootstrapped over *papers*, so they answer "would this hold on a different sample of
  papers", not "on a different sample of issues".
- `†` — **underpowered**: the interval is too wide to support a directional claim. The number
  is still shown, because an effect size with a wide interval is information; it just is not
  a finding.
- `n/a (n=k)` — not computable from k observations at all.
- An interval that **excludes zero** is the only thing that should be read as an effect. At
  this sample size two overlapping intervals routinely hide a real paired difference, and two
  separated ones are rarely available.
"""


def provenance(config: dict, extra: dict | None = None) -> str:
    """The standard "what produced this file" table, from a run envelope's ``config``.

    Answers the questions a reader has before they trust a single number: which papers,
    which model, which prompts, which commit — and whether the tree was dirty when it ran.
    """
    corpus = config.get("corpus") or {}
    vendors = config.get("vendors") or {}
    env = config.get("environment") or {}
    sha = config.get("git_sha", "unknown")
    if config.get("git_dirty"):
        sha += " *(working tree had uncommitted changes)*"

    rows = [
        ["run id", f"`{config.get('run_id', '?')}`"],
        ["experiment", f"`{config.get('experiment', '?')}`"],
        ["corpus", f"{corpus.get('n', '?')} papers from `{corpus.get('name', '?')}`"],
        ["papers", ", ".join(f"`{s}`" for s in (corpus.get("stems") or [])) or "—"],
        ["code", f"`{sha}`"],
        ["started", config.get("timestamp", "—")],
        ["python", env.get("python", "—")],
    ]
    # Only claim a model when one was actually recorded. A harness that makes no LLM call at
    # all should not carry a "model: not recorded" row implying it forgot to log one.
    if vendors:
        rows.insert(4, ["model", ", ".join(f"{k}: `{v}`" for k, v in vendors.items())])
    for key, value in (extra or {}).items():
        rows.append([key, value])
    return md_table(["", ""], rows, align=["l", "l"])
