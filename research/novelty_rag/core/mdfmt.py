"""Deterministic markdown. Re-rendering unchanged inputs produces no diff.

A trimmed port of ``experiments/common/mdfmt.py``. The determinism rule is a repo convention and
it is load-bearing here for a specific reason: the loop commits after every iteration, so a
timestamp or a dict-ordered table would put a spurious diff in every commit and make ``git log``
useless as the record of what actually changed. Timestamps live in the JSON manifest, never in a
report.

``fmt_estimate`` refuses to print a bare number. Every value that leaves this package carries its
interval, and an underpowered estimate is marked with ``†`` rather than hidden — an effect size
with a wide interval is information; a suppressed one is not.
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

from novelty_rag.core.stats import Estimate

UNDERPOWERED_MARK = "†"
HIT = "✅"
MISS = "❌"
QUARANTINED = "⚠️"
WITHHELD = "◇"

#: Included verbatim in every report, so a reader never has to infer what a cell means.
NOTATION_NOTE = f"""
**Notation.** Every rate is `value [ci_low, ci_high]` from a bootstrap over **papers**, not over
gold items — the gold works inside one paper came from the same reviewers arguing about the same
contribution and are correlated, so resampling items would narrow the interval about two-fold.
`{UNDERPOWERED_MARK}` marks an estimate with fewer than 10 resampling units: reported, because a
wide interval is information, but not to be read as a finding. `—` is "not computable", which is
never the same as zero. Differences between configurations are **paired** on the same papers;
read no difference smaller than the measured noise floor as a finding.
""".strip()


def esc_cell(text: Any) -> str:
    """Make a value safe inside a markdown table cell."""
    s = "" if text is None else str(text)
    return s.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").strip()


def md_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    align: Sequence[str] | None = None,
) -> str:
    """A pipe table. Row order is the caller's; nothing is sorted behind their back."""
    if not headers:
        return ""
    seps = []
    for i in range(len(headers)):
        a = (align[i] if align and i < len(align) else "left").lower()
        seps.append({"right": "---:", "center": ":---:"}.get(a, "---"))
    out = ["| " + " | ".join(esc_cell(h) for h in headers) + " |",
           "| " + " | ".join(seps) + " |"]
    for row in rows:
        cells = list(row) + [""] * (len(headers) - len(row))
        out.append("| " + " | ".join(esc_cell(c) for c in cells[:len(headers)]) + " |")
    return "\n".join(out)


def fmt_num(
    value: float | None,
    digits: int = 3,
    *,
    pct: bool = False,
    signed: bool = False,
    dash: str = "—",
) -> str:
    if value is None:
        return dash
    try:
        v = float(value)
    except (TypeError, ValueError):
        return dash
    if v != v:  # NaN
        return dash
    if pct:
        return f"{v * 100:{'+' if signed else ''}.1f}%"
    return f"{v:{'+' if signed else ''}.{digits}f}"


def fmt_estimate(
    est: Estimate | None,
    *,
    digits: int = 3,
    pct: bool = False,
    signed: bool = False,
    dash: str = "—",
) -> str:
    """``value [lo, hi]`` with a ``†`` when underpowered.

    There is deliberately no way to render only the point estimate. A bare number invites a
    reader to compare two configurations that a paired interval would show as indistinguishable,
    which is the exact error this repo's conventions exist to prevent.
    """
    if not est or est.get("value") is None:
        return dash
    body = fmt_num(est.get("value"), digits, pct=pct, signed=signed, dash=dash)
    lo, hi = est.get("ci_low"), est.get("ci_high")
    if lo is not None and hi is not None:
        body += f" [{fmt_num(lo, digits, pct=pct, signed=signed)}, {fmt_num(hi, digits, pct=pct, signed=signed)}]"
    if est.get("underpowered"):
        body += f" {UNDERPOWERED_MARK}"
    return body


def fmt_rate(hits: int, total: int, *, pct: bool = True) -> str:
    """``40.0% (2/5)`` — the denominator always visible."""
    if not total:
        return "— (0/0)"
    frac = hits / total
    head = f"{frac * 100:.1f}%" if pct else f"{frac:.3f}"
    return f"{head} ({hits}/{total})"


def blockquote(text: str, marker: str = "> ") -> str:
    return "\n".join(marker + line if line.strip() else marker.rstrip()
                     for line in str(text or "").splitlines())


def bullets(items: Iterable[Any], marker: str = "-") -> str:
    return "\n".join(f"{marker} {item}" for item in items)


def numbered(items: Iterable[Any]) -> str:
    return "\n".join(f"{i}. {item}" for i, item in enumerate(items, 1))


def section(title: str, body: str, level: int = 2) -> str:
    return f"{'#' * level} {title}\n\n{body}".rstrip()


def details(summary: str, body: str) -> str:
    return f"<details>\n<summary>{summary}</summary>\n\n{body}\n\n</details>"


def join_sections(parts: Iterable[str]) -> str:
    """One blank line between non-empty blocks, exactly one trailing newline."""
    return "\n\n".join(p.rstrip() for p in parts if p and p.strip()) + "\n"


def generated_banner(module: str) -> str:
    return f"<!-- generated by {module} · do not edit by hand -->"


def provenance(config: dict, extra: dict | None = None) -> str:
    """The footer that makes a report traceable. **No timestamp** — that is in the manifest."""
    rows: list[tuple[str, Any]] = [
        ("run id", config.get("run_id")),
        ("corpus", (config.get("corpus") or {}).get("name")),
        ("papers", (config.get("corpus") or {}).get("n")),
        ("policy hash", config.get("policy_hash")),
        ("code", f"{config.get('git_sha')}{' (dirty)' if config.get('git_dirty') else ''}"),
        ("python", (config.get("environment") or {}).get("python")),
    ]
    for key, value in (extra or {}).items():
        rows.append((key, value))
    body = md_table(["field", "value"], [(k, v) for k, v in rows if v not in (None, "")])
    return section("Provenance", body)
