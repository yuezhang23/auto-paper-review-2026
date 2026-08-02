"""Run the Co-Reviewer ablation.

    python -m experiments.p02_g2_coreviewer_chain.run --dry-run              # price it
    python -m experiments.p02_g2_coreviewer_chain.run --ids 585 6            # two papers, all arms
    python -m experiments.p02_g2_coreviewer_chain.run                        # full sweep
    python -m experiments.p02_g2_coreviewer_chain.run --metrics-only <run>   # recompute, zero API calls

Arms run sequentially so the shared draft and critique are populated once and reused;
papers within an arm run in parallel. Reviews are written per arm so the alignment engine
can judge them exactly like any other candidate.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from experiments.common import driver as D
from experiments.common import envelope as E
from experiments.common.corpus import add_corpus_args, corpus_from_args
from experiments.common.mdfmt import fmt_estimate, generated_banner, join_sections, md_table
from experiments.common.stats import power_note
from experiments.p02_g2_coreviewer_chain import EXPERIMENT
from experiments.p02_e1_review_quality import metrics as M
from experiments.p02_g2_coreviewer_chain.arms import ARM_NAMES, build_arms

BASE_ARM = "v0_replica"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_corpus_args(parser)
    parser.add_argument("--arms", nargs="+", default=list(ARM_NAMES), choices=list(ARM_NAMES))
    parser.add_argument("--context-mode", default="full", choices=["full", "body", "none"],
                        help="How much of the paper the auditing agents see.")
    parser.add_argument("--related-work", action="store_true",
                        help="Enable Modules 3+4 (~12 extra LLM calls/paper). The Co-Reviewer "
                             "paper uses no retrieved related work, so this is off by default.")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--metrics-only", metavar="RUN_ID", default=None,
                        help="Recompute metrics from an existing run's reviews. No API calls.")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _section_titles(paper) -> list[str]:
    """The paper's own major sections, for the informativeness R_sec term.

    Uses Module 2's deterministic splitter directly — no LLM, no cache dependency.
    """
    try:
        from review_pipeline.modules.sections.sections import extract_sections
        return M._section_titles(extract_sections(paper.markdown()))
    except Exception:
        return []


def compute_metrics(corpus, run_path: Path, arms: Sequence[str], *,
                    n_boot: int, seed: int) -> dict:
    """Metrics for every arm from the reviews on disk. Zero API calls."""
    import json

    titles = {p.stem: _section_titles(p) for p in corpus}
    by_arm: dict[str, dict[str, dict]] = {}
    for arm in arms:
        per_paper: dict[str, dict] = {}
        for paper in corpus:
            path = run_path / "reviews" / arm / f"{paper.stem}.json"
            if not path.exists():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            review = payload.get("review")
            if not review:
                continue
            entry = M.paper_metrics(paper, review, section_titles=titles[paper.stem])
            chain = payload.get("chain") or {}
            entry["draft_rating"] = chain.get("draft_rating")
            entry["n_flags"] = len((chain.get("flags") or {}).get("flags") or [])
            per_paper[paper.stem] = entry
        by_arm[arm] = per_paper

    base = BASE_ARM if BASE_ARM in by_arm else (arms[0] if arms else None)
    return {
        "by_arm": by_arm,
        "summary": {
            "arms": {arm: M.summarize_arm(p, n_boot=n_boot, seed=seed)
                     for arm, p in by_arm.items()},
            "paired": M.compare_arms(by_arm, base, n_boot=n_boot, seed=seed) if base else {},
            "power": {"n_papers": len(corpus),
                      "note": power_note(len(corpus)),
                      "guidance": (
                          "Paired arm-vs-arm deltas are the reliable numbers at this n. "
                          "Absolute correlations (sentiment/rating, score/critique) are "
                          "exploratory: n=22 cannot separate the paper's reported 0.23→0.42 "
                          "progression from noise."
                      )},
        },
    }


def render_report(corpus, arms: Sequence[str], result: dict, run_id: str) -> str:
    summary = result["summary"]
    rows = []
    for arm in arms:
        s = summary["arms"].get(arm)
        if not s:
            continue
        rows.append([
            f"`{arm}`", s["n_papers"],
            fmt_estimate(s["informativeness"]),
            fmt_estimate(s["conviction"]),
            fmt_estimate(s["rating_mean"], digits=2),
            fmt_estimate(s["leniency"], digits=2, signed=True),
            fmt_estimate(s["n_weaknesses"], digits=1),
            fmt_estimate(s.get("rouge1_max")),
        ])
    table = md_table(
        ["arm", "n", "informativeness", "conviction", "mean rating", "leniency vs human",
         "weaknesses", "ROUGE-1 (max)"], rows,
        align=["l", "r", "r", "r", "r", "r", "r", "r"])

    paired_rows = []
    for name, cmp in summary["paired"].items():
        for label, _ in M.PAIRED_METRICS:
            est = cmp.get(f"delta_{label}")
            if est and est.get("value") is not None:
                paired_rows.append([name, label, fmt_estimate(est, signed=True),
                                    "yes" if _significant(est) else "no"])
    paired = (md_table(["comparison", "metric", "paired Δ [95% CI]", "CI excludes 0"],
                       paired_rows) if paired_rows else "_(no paired comparison available)_")

    return join_sections([
        generated_banner("experiments.p02_g2_coreviewer_chain.run"),
        f"# Co-Reviewer ablation — run `{run_id}`",
        "Prior work: Bharti, Dalal & Panchal, *Co-RevieweR*, Scientometrics (2026). "
        "Arms are chain truncations of `R(k+1) = A_revise(A_flag(A_crit(R(k))))`; "
        "`v0_replica` is v0's single-pass Stage 9a, re-run here only so its structured review is persisted.",
        "## Per-arm metrics",
        table,
        "## Paired arm-vs-arm deltas",
        "_Paired over the same papers with the same upstream context — the only valid "
        "comparison at this sample size. Independent per-arm intervals above will overlap "
        "even where the paired difference does not._",
        paired,
        "## Caveats",
        "\n".join(f"- **{k}** — {v}" for k, v in M.OPERATIONALIZATION.items()),
        f"- **Statistical power** — {summary['power']['note']} {summary['power']['guidance']}",
    ])


def _significant(est) -> bool:
    lo, hi = est.get("ci_low"), est.get("ci_high")
    return lo is not None and hi is not None and (lo > 0 or hi < 0)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    corpus = corpus_from_args(args)
    if not len(corpus):
        print("No papers matched the corpus filters.", file=sys.stderr)
        return 1

    arms = build_arms(args.arms, context_mode=args.context_mode,
                      related_work=args.related_work)

    if args.metrics_only:
        run_path = E.resolve_run(EXPERIMENT, args.metrics_only)
        result = compute_metrics(corpus, run_path, args.arms,
                                 n_boot=args.bootstrap, seed=args.seed)
        _persist_metrics(run_path, corpus, args.arms, result)
        print(f"\n[coreviewer] metrics recomputed (0 API calls) → {run_path}")
        return 0

    if args.dry_run:
        D.print_cost_estimate(D.estimate_cost(corpus, arms))
        print("  Arms run in order so the shared draft/critique are paid for once.")
        return 0

    run_id = args.run_id or E.new_run_id(EXPERIMENT, "+".join(args.arms),
                                         {"context_mode": args.context_mode})
    run_path = E.run_dir(EXPERIMENT, run_id)
    D.assert_pipeline_contract()

    env = E.RunEnvelope.create(
        EXPERIMENT, arm="+".join(args.arms), corpus=corpus.describe(),
        params={"arms": [a.describe() for a in arms], "context_mode": args.context_mode,
                "related_work": args.related_work},
        run_id=run_id,
    )

    all_outcomes: dict[str, dict] = {}
    for arm in arms:                      # sequential: see module docstring
        reviews_dir = run_path / "reviews" / arm.name
        reviews_dir.mkdir(parents=True, exist_ok=True)
        done = set() if args.force_rerun else {p.stem for p in reviews_dir.glob("*.json")}
        print(f"\n[coreviewer] arm={arm.name} · {len(corpus) - len(done)} to run"
              + (f" ({len(done)} cached)" if done else ""))

        clients = D.build_clients(arm)
        env.update_config(vendors=D.describe_vendors(clients))

        def persist(outcome: D.PaperOutcome, _arm=arm, _dir=reviews_dir) -> None:
            if outcome.ok and outcome.result:
                payload = {"review": outcome.result.get("review"),
                           "chain": outcome.result.get("chain")}
                E.write_json_atomic(_dir / f"{outcome.stem}.json", payload)
                E.write_text_atomic(_dir / f"{outcome.stem}.md",
                                    outcome.result.get("output_md", ""))
            record = all_outcomes.setdefault(outcome.stem, {})
            record[_arm.name] = outcome.summary()
            env.set_paper(outcome.stem, record)

        D.run_corpus(corpus, arm, clients=clients, workers=args.workers,
                     force_rerun=args.force_rerun, skip=done, on_result=persist)

    result = compute_metrics(corpus, run_path, args.arms,
                             n_boot=args.bootstrap, seed=args.seed)
    _persist_metrics(run_path, corpus, args.arms, result, env=env)

    print(f"\n[coreviewer] run {run_id}")
    for arm_name in args.arms:
        s = result["summary"]["arms"].get(arm_name)
        if s:
            print(f"  {arm_name:<14} informativeness {fmt_estimate(s['informativeness']):<26} "
                  f"leniency {fmt_estimate(s['leniency'], digits=2, signed=True)}")
    print(f"  → {run_path}")
    return 0


def _persist_metrics(run_path: Path, corpus, arms, result, *, env=None) -> None:
    if env is None:
        env = E.RunEnvelope.load(run_path)
    for stem in corpus.stems:
        entry = env.papers.get(stem, {})
        entry["metrics"] = {a: result["by_arm"].get(a, {}).get(stem) for a in arms}
        env.papers[stem] = entry
    env.finish(result["summary"])
    E.write_text_atomic(run_path / "report.md",
                        render_report(corpus, arms, result, env.run_id))


if __name__ == "__main__":
    raise SystemExit(main())
