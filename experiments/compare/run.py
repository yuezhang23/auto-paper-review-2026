"""Compare every arm on alignment and prediction, and draw the charts.

    python -m experiments.compare.run                 # all judged arms
    python -m experiments.compare.run --arms v0 coreviewer4

Makes no LLM calls — reads what the experiments already produced. Writes
``experiments/results/compare/<run>/`` with ``comparison.md``, ``comparison.json`` and
``charts/``.

Arms are ranked on two axes that can disagree. Coverage says whether the review contains
what the committee said; AUC says whether its rating predicts the decision. An arm can gain
one without the other, and the scatter exists so that shows up instead of being averaged
into a single misleading score.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from experiments.common import stats as S
from experiments.common.corpus import DIMENSION_LABELS, DIMENSIONS, add_corpus_args, corpus_from_args
from experiments.common.envelope import RunEnvelope, write_text_atomic
from experiments.common.mdfmt import fmt_estimate, fmt_num, generated_banner, join_sections, md_table
from experiments.compare import EXPERIMENT, charts
from experiments.compare.collect import ArmData, collect_all, human_reference
from experiments.registry import (BASE_ARM, PRIOR_WORK, SLOT_ORDER, SLOTS,
                                  arm_by_id, judged_arms)

HUMAN_ARM = "human_holdout"


def _pairs(data: ArmData, key_num: str, key_den: str, stems: Sequence[str]) -> list[tuple[int, int]]:
    out = []
    for stem in stems:
        entry = data.papers.get(stem, {})
        num, den = entry.get(key_num), entry.get(key_den)
        if num is not None and den:
            out.append((int(num), int(den)))
    return out


def summarize(data: ArmData, stems: Sequence[str], *, n_boot: int) -> dict:
    """Alignment and prediction metrics for one arm."""
    ratings = [data.papers.get(s, {}).get("rating") for s in stems]
    humans = [data.papers.get(s, {}).get("human_average_rating") for s in stems]
    accepted = [data.papers.get(s, {}).get("accepted") for s in stems]

    summary = {
        "arm_id": data.arm_id,
        "label": data.label,
        "origin": data.arm.origin,
        "slot": data.arm.slot.value if data.arm.slot else "reference",
        "use_case": (SLOTS[data.arm.slot].number if data.arm.slot else "—"),
        "n_papers": sum(1 for s in stems if data.papers.get(s, {}).get("n_issues")),
        # alignment
        "coverage": S.bootstrap_rate(_pairs(data, "n_covered", "n_issues", stems),
                                     n_boot=n_boot),
        "coverage_major": S.bootstrap_rate(_pairs(data, "n_covered_major", "n_major", stems),
                                           n_boot=n_boot),
        "extra_rate": S.bootstrap_rate(_pairs(data, "n_extra", "n_ai_items", stems),
                                       n_boot=n_boot),
        "rating_agreement": S.rating_agreement(ratings, humans),
        "informativeness": S.bootstrap_mean(data.series("informativeness", stems), n_boot=n_boot),
        "conviction": S.bootstrap_mean(data.series("conviction", stems), n_boot=n_boot),
        "rouge1": S.bootstrap_mean(data.series("rouge1", stems), n_boot=n_boot),
        "leniency": S.bootstrap_mean(data.series("leniency", stems), n_boot=n_boot),
    }
    major = summary["coverage_major"]
    if major["value"] is not None:
        summary["critical_miss_rate"] = 1 - major["value"]

    # prediction
    summary["prediction"] = _prediction(data, stems, ratings, accepted)
    return summary


def _prediction(data: ArmData, stems: Sequence[str], ratings, accepted) -> dict:
    """Accept/reject signal: the rating alone, and the 7 dimensions if this arm has them."""
    from experiments.p03_e2_style_bias_check.classifier import (
        evaluate, majority_baseline, make_cv, make_models, rating_threshold_auc)

    pairs = [(r, a) for r, a in zip(ratings, accepted)
             if r is not None and a is not None and np.isfinite(r)]
    out: dict = {"n": len(pairs)}
    if pairs:
        out["rating_auc"] = rating_threshold_auc([p[0] for p in pairs],
                                                 [p[1] for p in pairs])["auc"]
        out["majority_baseline"] = majority_baseline([p[1] for p in pairs])

    rows, labels = [], []
    for stem in stems:
        scores = data.dimensions.get(stem)
        label = data.papers.get(stem, {}).get("accepted")
        if scores and label is not None:
            rows.append([scores[d] for d in DIMENSIONS])
            labels.append(label)
    out["n_with_dimensions"] = len(rows)
    if len(rows) >= 10 and len(set(labels)) > 1:
        X, y = np.asarray(rows, dtype=float), np.asarray(labels)
        cv, models = make_cv(), make_models()
        out["dimension_classifier"] = {
            name: {"accuracy": evaluate(X, y, factory, cv=cv, scoring="accuracy"),
                   "macro_f1": evaluate(X, y, factory, cv=cv, scoring="f1_macro")}
            for name, factory in models.items()
        }
    return out


def paired_vs_base(arms: Sequence[ArmData], base_id: str, stems: Sequence[str],
                   *, n_boot: int) -> dict:
    """Paired deltas against the base arm — the only valid arm-vs-arm read at this n."""
    base = next((a for a in arms if a.arm_id == base_id), None)
    if base is None:
        return {}
    out = {}
    for data in arms:
        if data.arm_id == base_id:
            continue
        entry = {}
        for key in ("coverage", "coverage_major"):
            num, den = ("n_covered", "n_issues") if key == "coverage" else ("n_covered_major", "n_major")
            entry[key] = S.bootstrap_paired_rate_delta(
                _pairs(data, num, den, stems), _pairs(base, num, den, stems), n_boot=n_boot)
        for key in ("leniency", "informativeness", "conviction", "rouge1"):
            entry[key] = S.bootstrap_paired_delta(
                data.series(key, stems), base.series(key, stems), n_boot=n_boot)
        out[data.arm_id] = entry
    return out


def dimension_deltas(arms: Sequence[ArmData], human: dict, stems: Sequence[str]) -> dict:
    out = {}
    for data in arms:
        if not data.dimensions:
            continue
        per_dim = {}
        for dim in DIMENSIONS:
            diffs = []
            for stem in stems:
                ai = (data.dimensions.get(stem) or {}).get(dim)
                hu = (human.get(stem, {}).get("dimensions") or {}).get(dim)
                if ai is not None and hu is not None:
                    diffs.append(ai - hu)
            if diffs:
                per_dim[dim] = float(np.mean(diffs))
        if per_dim:
            out[data.label] = per_dim
    return out


def draw_charts(arms: Sequence[ArmData], summaries: dict, paired: dict, human: dict,
                stems: Sequence[str], out_dir: Path) -> list[dict]:
    charts_dir = out_dir / "charts"
    ai_arms = [a for a in arms if a.arm_id != HUMAN_ARM]
    made: list[dict] = []

    # 1 · coverage distribution, human ceiling last so it reads as the reference
    ordered = ai_arms + [a for a in arms if a.arm_id == HUMAN_ARM]
    series = {a.label: a.series("coverage", stems) for a in ordered}
    made.append({"file": charts.distribution_by_arm(
        series, title="Issue coverage per paper, by system",
        subtitle="Share of the human committee's concerns each system also raised. "
                 "Points are individual papers.",
        ylabel="coverage", path=charts_dir / "coverage_distribution.png",
        as_percent=True,
        human_key=next((a.label for a in arms if a.arm_id == HUMAN_ARM), None)).name,
        "caption": "Coverage per paper. The human ceiling is what one real reviewer covers "
                   "of their colleagues' concerns."})

    # 2 · severity breakdown
    rows = []
    for data in ordered:
        s = summaries[data.arm_id]
        rows.append({
            "label": data.label,
            "major": s["coverage_major"]["value"], "minor": s["coverage"]["value"],
            "major_counts": f"({s['coverage_major'].get('n', 0)} issues)",
            "minor_counts": f"({s['coverage'].get('n', 0)} issues)",
        })
    made.append({"file": charts.coverage_breakdown(rows, path=charts_dir / "coverage_severity.png").name,
                 "caption": "Major-issue coverage is the decision-relevant number."})

    # 3 · rating distributions vs the human committee
    made.append({"file": charts.rating_distributions(
        {a.label: a.series("rating", stems) for a in ai_arms},
        [human.get(s, {}).get("rating") for s in stems],
        path=charts_dir / "rating_distributions.png").name,
        "caption": "Distance above the dashed human mean is leniency — the bias the "
                   "Co-Reviewer chain is meant to correct."})

    # 4 · paired deltas
    for metric, title, xlabel in (
        ("coverage_major", "Major-issue coverage vs v0",
         "paired difference in major coverage"),
        ("leniency", "Rating leniency vs v0",
         "paired difference in (AI rating − human average)"),
    ):
        rows = []
        for i, data in enumerate(ai_arms):
            est = paired.get(data.arm_id, {}).get(metric)
            if est:
                rows.append({**est, "label": data.label, "slot": i})
        if rows:
            made.append({"file": charts.paired_deltas(
                rows, title=title, path=charts_dir / f"paired_{metric}.png",
                subtitle="Same papers, same issue lists. Muted where the interval crosses zero.",
                xlabel=xlabel).name,
                "caption": f"Paired {metric.replace('_', ' ')} against v0."})

    # 5 · the headline: alignment against prediction
    points = []
    for data in ai_arms:
        s = summaries[data.arm_id]
        points.append({"label": data.label,
                       "x": s["coverage_major"]["value"],
                       "y": (s["prediction"] or {}).get("rating_auc")})
    human_summary = summaries.get(HUMAN_ARM, {})
    majority = next((s["prediction"].get("majority_baseline") for s in summaries.values()
                     if s.get("prediction", {}).get("majority_baseline")), None)
    made.append({"file": charts.alignment_vs_prediction(
        points, path=charts_dir / "alignment_vs_prediction.png", majority=majority,
        human_x=(human_summary.get("coverage_major") or {}).get("value")).name,
        "caption": "The two goals are separable: an arm can raise coverage without "
                   "improving the accept/reject signal."})

    # 6 · per-dimension generosity
    deltas = dimension_deltas(ai_arms, human, stems)
    if deltas:
        made.append({"file": charts.dimension_deltas(
            deltas, DIMENSION_LABELS, path=charts_dir / "dimension_deltas.png").name,
            "caption": "Positive means the arm scores that dimension above the committee."})

    # 7 · review-quality distributions
    made.append({"file": charts.distribution_by_arm(
        {a.label: a.series("informativeness", stems) for a in ai_arms},
        title="Review informativeness", ylabel="informativeness",
        subtitle="Co-Reviewer's R_info: section and aspect coverage, penalised for hedging.",
        path=charts_dir / "informativeness.png").name,
        "caption": "Informativeness by arm."})

    return made


def render_report(summaries: dict, paired: dict, arms: Sequence[ArmData], made: Sequence[dict],
                  stems: Sequence[str], run_id: str) -> str:
    ordered = [a for a in arms if a.arm_id != HUMAN_ARM] + \
              [a for a in arms if a.arm_id == HUMAN_ARM]

    align_rows, predict_rows = [], []
    for data in ordered:
        s = summaries[data.arm_id]
        ra, pred = s["rating_agreement"], s.get("prediction") or {}
        align_rows.append([
            s["label"], s["origin"],
            fmt_estimate(s["coverage"], pct=True),
            fmt_estimate(s["coverage_major"], pct=True),
            fmt_num(s.get("critical_miss_rate"), 2),
            fmt_estimate(s["extra_rate"], pct=True),
            fmt_num(ra.get("mae"), 2),
            fmt_num(ra.get("bias"), 2, signed=True),
            fmt_estimate(s["rouge1"]),
        ])
        clf = (pred.get("dimension_classifier") or {}).get("logreg")
        predict_rows.append([
            s["label"], s["origin"],
            fmt_num(pred.get("rating_auc"), 3),
            fmt_estimate(clf["accuracy"], digits=3) if clf else "—",
            fmt_estimate(clf["macro_f1"], digits=3) if clf else "—",
            pred.get("n_with_dimensions", 0),
        ])

    paired_rows = []
    for data in ordered:
        entry = paired.get(data.arm_id)
        if not entry:
            continue
        for metric, est in entry.items():
            if est and est.get("value") is not None:
                lo, hi = est.get("ci_low"), est.get("ci_high")
                excl = lo is not None and hi is not None and (lo > 0 or hi < 0)
                paired_rows.append([data.label, metric,
                                    fmt_estimate(est, signed=True,
                                                 pct=metric.startswith("coverage")),
                                    "**yes**" if excl else "no"])

    # One row per (paper, use), not per paper: the whole point of the taxonomy is that a
    # single paper is usually doing several unrelated jobs here.
    provenance = md_table(
        ["prior work", "use", "status", "package", "arms"],
        [[(w.citation.split(",")[0] + f" (`{w.index}`)") if i == 0 else "",
          f"{use.info.number} {use.info.title}",
          use.status.value,
          f"`{use.package}`" if use.package else "—",
          " · ".join(use.arms) or "—"]
         for w in PRIOR_WORK
         for i, use in enumerate(sorted(w.uses, key=lambda u: SLOT_ORDER.index(u.slot)))])

    chart_blocks = "\n\n".join(
        f"![{c['caption']}](charts/{c['file']})\n\n*{c['caption']}*" for c in made)

    return join_sections([
        generated_banner("experiments.compare.run"),
        f"# Cross-experiment comparison — `{run_id}`",
        f"{len(stems)} papers · {len(arms)} systems, all judged against the same canonical "
        "issue lists under the same strict binary coverage policy.",
        "## Which prior work produced which arm",
        provenance,
        "## Alignment — does the review contain what the humans said?",
        md_table(["system", "from", "coverage", "major coverage", "critical miss",
                  "extra rate", "rating MAE", "rating bias", "ROUGE-1"],
                 align_rows, align=["l", "l", "r", "r", "r", "r", "r", "r", "r"]),
        "## Prediction — do the scores predict the real decision?",
        md_table(["system", "from", "rating AUC", "7-dim accuracy", "7-dim macro F1",
                  "n scored"], predict_rows, align=["l", "l", "r", "r", "r", "r"]),
        f"## Paired differences against {(arm_by_id(BASE_ARM) or BASE_ARM).label}",
        "_Same papers, same issue lists — the only valid arm-vs-arm comparison at this "
        "sample size. The independent intervals in the tables above overlap even where a "
        "paired difference does not._",
        md_table(["system", "metric", "paired Δ [95% CI]", "CI excludes 0"], paired_rows)
        if paired_rows else "_(no paired comparison available)_",
        "## Charts",
        chart_blocks,
        "## How to read this",
        "- **Alignment and prediction are separate goals.** Coverage asks whether the review "
        "raises the concerns a committee raised; AUC asks whether its rating sorts accepted "
        "from rejected papers. An intervention can move one and not the other.\n"
        "- **The human ceiling is the scale.** A coverage figure is meaningless in the "
        "abstract; what one real reviewer covers of their colleagues' concerns is the "
        "reference point.\n"
        f"- **{S.power_note(len(stems))}** Read the paired deltas, not the absolute "
        "intervals, and treat every correlation here as exploratory.",
    ])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_corpus_args(parser)
    parser.add_argument("--arms", nargs="+", default=None,
                        help="Arm ids to compare (default: every judged arm).")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--run-id", default="latest")
    args = parser.parse_args(argv)

    corpus = corpus_from_args(args)
    arms = ([arm_by_id(a) for a in args.arms] if args.arms else judged_arms())
    arms = [a for a in arms if a is not None]
    if not arms:
        print("No judged arms found. Run the coverage protocol first.", file=sys.stderr)
        return 1

    print(f"\n[compare] {len(corpus)} papers · {len(arms)} arms: "
          f"{', '.join(a.arm_id for a in arms)}")
    data = collect_all(corpus, arms)
    human = human_reference(corpus)
    stems = list(corpus.stems)

    summaries = {d.arm_id: summarize(d, stems, n_boot=args.bootstrap) for d in data}
    paired = paired_vs_base(data, BASE_ARM, stems, n_boot=args.bootstrap)

    env = RunEnvelope.create(EXPERIMENT, arm="+".join(a.arm_id for a in arms),
                             corpus=corpus.describe(),
                             params={"arms": [a.arm_id for a in arms],
                                     "base": BASE_ARM, "bootstrap": args.bootstrap},
                             run_id=args.run_id if args.run_id != "latest" else None)
    for stem in stems:
        env.papers[stem] = {d.arm_id: d.papers.get(stem) for d in data}

    made = draw_charts(data, summaries, paired, human, stems, env.path)
    env.finish({"arms": summaries, "paired_vs_v0": paired,
                "dimension_deltas": dimension_deltas(data, human, stems),
                "charts": made})
    write_text_atomic(env.path / "comparison.md",
                      render_report(summaries, paired, data, made, stems, env.run_id))

    print(f"\n  {'system':<34} {'major cov':>18}  {'rating AUC':>10}")
    for d in data:
        s = summaries[d.arm_id]
        print(f"  {s['label']:<34} {fmt_estimate(s['coverage_major'], pct=True):>18}  "
              f"{fmt_num((s.get('prediction') or {}).get('rating_auc'), 3):>10}")
    print(f"\n  {len(made)} charts → {env.path / 'charts'}")
    print(f"  report → {env.path / 'comparison.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
