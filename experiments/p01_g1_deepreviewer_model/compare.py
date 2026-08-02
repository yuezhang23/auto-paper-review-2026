"""Put every arm — ours, the open-weight baseline, and the human ceiling — on one table.

    python -m experiments.p01_g1_deepreviewer_model.compare --arms pipeline deepreviewer14b_standard human_holdout

Reads the coverage artifacts the alignment engine already produced, so this makes no API
calls. The caveat block is not decoration: DeepReviewer sees a truncated paper, its licence
forbids real review use, and n=22 means only the paired deltas are trustworthy. A comparison
table without those three facts beside it would be misleading.
"""
from __future__ import annotations

import argparse
from typing import Sequence

from experiments.p01_e1_issue_coverage.metrics import build as build_metrics
from experiments.common import RESULTS_ROOT
from experiments.common.envelope import write_json_atomic, write_text_atomic
from experiments.common.corpus import add_corpus_args, corpus_from_args
from experiments.common.mdfmt import fmt_estimate, fmt_num, generated_banner, join_sections, md_table
from experiments.p01_g1_deepreviewer_model import EXPERIMENT

COMPARE_DIR = RESULTS_ROOT / EXPERIMENT / "compare"

LICENCE_BANNER = (
    "> **Licensing.** DeepReviewer and CycleReviewer weights are released under custom "
    "licenses that forbid use for official peer review in any capacity. They appear here "
    "only as an offline research baseline on ICLR submissions whose decisions are already "
    "public; no output was submitted to a venue or shown to an author."
)


def _truncation_note(arms: Sequence[str]) -> str | None:
    """Report how much of each paper the external model actually saw."""
    import json

    lines = []
    for arm in arms:
        raw = RESULTS_ROOT / EXPERIMENT / "raw" / f"{arm}.json"
        if not raw.exists():
            continue
        envelope = json.loads(raw.read_text(encoding="utf-8"))
        papers = envelope.get("papers", {})
        truncated = [p for p in papers.values() if p.get("input_truncated")]
        if not truncated:
            continue
        seen = [p.get("input_tokens", 0) for p in truncated]
        orig = [p.get("orig_input_tokens", 0) for p in truncated]
        kept = sum(seen) / max(1, sum(orig))
        lines.append(
            f"- `{arm}` ({envelope['config'].get('model_id')}, context "
            f"{envelope['config'].get('max_model_len'):,}): **{len(truncated)}/{len(papers)} "
            f"papers truncated**, seeing about **{kept:.0%}** of each paper's tokens. Our "
            f"pipeline reads the whole paper, so any coverage gap partly reflects input "
            f"budget rather than reviewing ability.")
    return "\n".join(lines) if lines else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_corpus_args(parser)
    parser.add_argument("--arms", nargs="+", required=True,
                        help="Arm names; the FIRST is the reference for paired deltas.")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args(argv)

    corpus = corpus_from_args(args)
    result = build_metrics(corpus, args.arms, n_boot=args.bootstrap)
    summary = result["summary"]

    rows = []
    for arm in args.arms:
        s = summary["arms"].get(arm)
        if not s or not s["n_papers"]:
            rows.append([f"`{arm}`", "—", "—", "—", "—", "—", "—", 0])
            continue
        rating = s["rating"]
        rows.append([
            f"`{arm}`",
            fmt_estimate(s["overall_coverage"], pct=True),
            fmt_estimate(s["major_coverage"], pct=True),
            fmt_estimate(s["critical_miss_rate"], pct=True),
            fmt_estimate(s["extra_rate"], pct=True),
            fmt_num(rating.get("mae"), 2),
            fmt_num(rating.get("bias"), 2, signed=True),
            s["n_papers"],
        ])
    table = md_table(
        ["arm", "issue coverage", "major coverage", "critical miss", "extra rate",
         "rating MAE", "rating bias", "n"],
        rows, align=["l", "r", "r", "r", "r", "r", "r", "r"])

    paired_rows = []
    for name, cmp in summary["paired"].items():
        for key in ("delta_overall", "delta_major"):
            est = cmp.get(key)
            if est and est.get("value") is not None:
                lo, hi = est.get("ci_low"), est.get("ci_high")
                excludes = lo is not None and hi is not None and (lo > 0 or hi < 0)
                paired_rows.append([name, key.replace("delta_", ""),
                                    fmt_estimate(est, pct=True, signed=True),
                                    "yes" if excludes else "no"])

    parts = [
        generated_banner("experiments.p01_g1_deepreviewer_model.compare"),
        "# Cross-system comparison",
        LICENCE_BANNER,
        "All arms are judged against the **same** canonical issue lists, extracted once from "
        "the human reviews, under the same strict binary coverage policy.",
        "## Coverage and rating agreement",
        table,
        "## Paired deltas",
        "_The valid arm-vs-arm comparison: same papers, same issue lists. The independent "
        "intervals above overlap even where a paired difference does not._",
        md_table(["comparison", "metric", "paired Δ", "CI excludes 0"], paired_rows)
        if paired_rows else "_(no paired comparison available)_",
    ]
    note = _truncation_note(args.arms)
    if note:
        parts += ["## Input-budget caveat", note]
    parts += ["## Statistical power", summary["power"]["note"] + " " + summary["power"]["guidance"]]

    COMPARE_DIR.mkdir(parents=True, exist_ok=True)
    write_json_atomic(COMPARE_DIR / "comparison.json",
                      {"config": {"arms": list(args.arms), "corpus": corpus.describe()},
                       "papers": result["papers"], "summary": summary})
    write_text_atomic(COMPARE_DIR / "comparison.md", join_sections(parts))

    print(f"\n[deepreviewer/compare] {len(corpus)} papers · arms {', '.join(args.arms)}")
    for row in rows:
        print(f"  {row[0]:<28} coverage {row[1]:<26} major {row[2]}")
    print(f"  → {COMPARE_DIR / 'comparison.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
