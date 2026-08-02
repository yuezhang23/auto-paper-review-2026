"""Measure review quality for **every** arm, with Co-Reviewer's metrics.

    python -m experiments.p02_e1_review_quality.run              # all judged/available arms
    python -m experiments.p02_e1_review_quality.run --arms v0 coreviewer4

Zero API calls: every measure in :mod:`.metrics` is lexical, so this is safe to re-run after
any change and cheap enough to run on the full 300-paper corpus.

The human held-out reviewer is included as an arm. That matters more here than anywhere
else in the project — "informativeness 0.34" means nothing until you know what a real
reviewer scores on the same measure, and for the hedging and conviction measures in
particular the paper's own reported human range (0.62-0.86) is the only calibration
available.
"""
from __future__ import annotations

import argparse
import sys
from typing import Sequence

from experiments.common import envelope as E
from experiments.common.arms import loader_for
from experiments.common.corpus import Corpus, add_corpus_args, corpus_from_args
from experiments.common.mdfmt import (NOTATION_NOTE, bullets, fmt_estimate,
                                      generated_banner, join_sections, md_table, provenance)
from experiments.common.stats import power_note
from experiments.p02_e1_review_quality import EXPERIMENT
from experiments.p02_e1_review_quality import metrics as M
from experiments.registry import BASE_ARM, all_arms, arm_by_id


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_corpus_args(parser)
    parser.add_argument("--arms", nargs="+", default=None,
                        help="Arm ids (default: every arm with reviews on disk).")
    parser.add_argument("--base", default=BASE_ARM,
                        help="Arm the paired deltas are taken against.")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def section_titles(corpus: Corpus) -> dict[str, list[str]]:
    """Each paper's own major sections, for the informativeness ``R_sec`` term.

    Module 2's deterministic splitter, called directly — no LLM and no cache dependency.
    """
    out: dict[str, list[str]] = {}
    for paper in corpus:
        try:
            from review_pipeline.modules.sections.sections import extract_sections
            out[paper.stem] = M._section_titles(extract_sections(paper.markdown()))
        except Exception:
            out[paper.stem] = []
    return out


def measure(corpus: Corpus, arm_ids: Sequence[str], *, base: str, n_boot: int, seed: int) -> dict:
    """Per-paper and per-arm metrics, plus paired deltas against ``base``."""
    titles = section_titles(corpus)
    by_arm: dict[str, dict[str, dict]] = {}
    skipped: dict[str, str] = {}

    for arm_id in arm_ids:
        arm = arm_by_id(arm_id)
        if arm is None:
            skipped[arm_id] = "not registered"
            continue
        loader = loader_for(arm)
        if loader is None:
            skipped[arm_id] = "no reviews on disk"
            continue
        per_paper: dict[str, dict] = {}
        for paper in corpus:
            loaded = loader.load(paper)
            if not loaded.ok or not loaded.structured:
                continue
            per_paper[paper.stem] = M.paper_metrics(
                paper, loaded.structured, section_titles=titles[paper.stem],
                # The holdout arm is itself one of the human reviews; leaving it in the
                # ROUGE reference set would score it against its own text.
                exclude_reviewers=loaded.from_reviewers)
        if per_paper:
            by_arm[arm_id] = per_paper
        else:
            skipped[arm_id] = "no review parsed for any paper"

    summary = {
        "arms": {a: M.summarize_arm(p, n_boot=n_boot, seed=seed) for a, p in by_arm.items()},
        "paired": (M.compare_arms(by_arm, base, n_boot=n_boot, seed=seed)
                   if base in by_arm else {}),
        "base": base if base in by_arm else None,
        "skipped": skipped,
        "power": {"n_papers": len(corpus), "note": power_note(len(corpus))},
    }
    return {"by_arm": by_arm, "summary": summary}


def _significant(est) -> bool:
    lo, hi = (est or {}).get("ci_low"), (est or {}).get("ci_high")
    return lo is not None and hi is not None and (lo > 0 or hi < 0)


def render_report(result: dict, arm_ids: Sequence[str], run_id: str, n_papers: int,
                  config: dict | None = None) -> str:
    summary = result["summary"]
    rows = []
    for arm_id in arm_ids:
        s = summary["arms"].get(arm_id)
        if not s:
            continue
        arm = arm_by_id(arm_id)
        rows.append([
            (arm.label if arm else arm_id), s["n_papers"],
            fmt_estimate(s["informativeness"]),
            fmt_estimate(s["conviction"]),
            fmt_estimate(s["hedge_rate"], digits=3),
            fmt_estimate(s["rating_mean"], digits=2),
            fmt_estimate(s["leniency"], digits=2, signed=True),
            fmt_estimate(s.get("rouge1_max")),
        ])
    table = md_table(
        ["arm", "n", "informativeness", "conviction", "hedge rate", "mean rating",
         "leniency vs human", "ROUGE-1 (max)"], rows,
        align=["l", "r", "r", "r", "r", "r", "r", "r"])

    paired_rows = []
    for name, cmp in summary["paired"].items():
        for label, _ in M.PAIRED_METRICS:
            est = cmp.get(f"delta_{label}")
            if est and est.get("value") is not None:
                paired_rows.append([name, label, fmt_estimate(est, signed=True),
                                    "yes" if _significant(est) else "no"])
    paired = (md_table(["comparison", "metric", "paired Δ [95% CI]", "CI excludes 0"],
                       paired_rows)
              if paired_rows else "_(no paired comparison available)_")

    skipped = summary.get("skipped") or {}
    skipped_md = ("\n".join(f"- `{a}` — {why}" for a, why in sorted(skipped.items()))
                  if skipped else "_(none)_")

    return join_sections([
        generated_banner("experiments.p02_e1_review_quality.run"),
        f"# Review quality across all arms — run `{run_id}`",
        "**The question.** Coverage says whether a review contains what the humans said. "
        "This asks something different: is the review *good writing about the paper* — "
        "thorough, decisive, engaged with the actual sections?",
        "**The metric suite** is from prior work **p02** (Bharti, Dalal & Panchal, "
        "*Co-RevieweR*, Scientometrics 2026), a use-case **2.1** review metric. The paper "
        "applies these measures only to its own architecture; here they run over every arm "
        "in the project, **including the held-out human reviewer** — which is what makes an "
        "absolute value readable at all.",
        "## How to read this report",
        "Every measure below is lexical. No LLM call, nothing cached, free to re-run.",
        bullets([
            "**informativeness** `R_info = R_sec / (e^H · e^(1-R_asp))` — Co-Reviewer eq. 1. "
            "`R_sec` is the share of the paper's own major sections the review engages with, "
            "`R_asp` the share of four review aspects (originality, significance, soundness, "
            "clarity) it touches, `H` a hedging penalty. Higher is more informative.",
            "**conviction** `1 - hedged_sentence_ratio` — how decisively the review commits. "
            "The paper names conviction but never defines it; this is ours.",
            "**hedge rate** — hedge cues as a share of tokens, the raw input to the above.",
            "**leniency** — the arm's rating minus the human committee's average. Positive "
            "means more generous than the committee.",
            "**ROUGE-1 (max)** — best lexical overlap against any single human review. A "
            "crude similarity floor, not a quality measure.",
        ]),
        "**Read the human row first.** \"Informativeness 0.38\" means nothing on its own; "
        "against what a real reviewer scores on the same measure, it does. The same applies "
        "to ROUGE — the human row is the human-to-human agreement ceiling, and it is "
        "computed with that reviewer's *own* text excluded from the reference set, or it "
        "would score against itself and return ~0.99.",
        "### Notation",
        NOTATION_NOTE,
        "### This run",
        provenance(config or {}, {
            "cost": "**0 API calls** — every measure is lexical",
            "inputs": "each arm's reviews on disk, plus the human committee from "
                      "`metadata_300.json`",
        }),
        "## Per-arm quality",
        table,
        f"## Paired deltas vs `{summary.get('base')}`",
        "_Paired over the same papers — the only valid comparison at this sample size. "
        "The independent per-arm intervals above overlap even where a paired difference "
        "clearly does not._",
        paired,
        "## Arms not measured",
        "_An arm appears here when it is registered but has no parseable review on disk — "
        "usually a run that has not happened yet._",
        skipped_md,
        "## Caveats",
        "\n".join(f"- **{k}** — {v}" for k, v in M.OPERATIONALIZATION.items()),
        f"- **Statistical power** — {power_note(n_papers)}",
        "## Where the detail lives, and how to regenerate",
        bullets([
            "`run.json` beside this file — every measure for every (paper, arm), not just "
            "the aggregates.",
            "`python -m experiments.p02_e1_review_quality.run` — rebuild from the reviews on "
            "disk, **zero API calls**. Add `--arms <id> ...` to restrict.",
        ]),
    ])


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    corpus = corpus_from_args(args)
    if not len(corpus):
        print("No papers matched the corpus filters.", file=sys.stderr)
        return 1

    arm_ids = list(args.arms) if args.arms else [a.arm_id for a in all_arms() if a.available]
    if not arm_ids:
        print("No arms have reviews on disk yet.", file=sys.stderr)
        return 1

    result = measure(corpus, arm_ids, base=args.base, n_boot=args.bootstrap, seed=args.seed)

    run_id = args.run_id or E.new_run_id(EXPERIMENT, "all", {"arms": sorted(arm_ids)})
    run_path = E.run_dir(EXPERIMENT, run_id)
    env = E.RunEnvelope.create(EXPERIMENT, arm="+".join(sorted(arm_ids)),
                               corpus=corpus.describe(),
                               params={"arms": sorted(arm_ids), "base": args.base,
                                       "bootstrap": args.bootstrap, "seed": args.seed},
                               run_id=run_id)
    for stem in corpus.stems:
        env.papers[stem] = {a: result["by_arm"].get(a, {}).get(stem) for a in arm_ids}
    env.finish(result["summary"])
    E.write_text_atomic(run_path / "report.md",
                        render_report(result, arm_ids, run_id, len(corpus), env.config))

    print(f"\n[p02/2.1 review quality] run {run_id} — {len(corpus)} papers, "
          f"{len(result['by_arm'])} arms (0 API calls)")
    for arm_id in arm_ids:
        s = result["summary"]["arms"].get(arm_id)
        if s:
            print(f"  {arm_id:<26} informativeness {fmt_estimate(s['informativeness']):<26} "
                  f"conviction {fmt_estimate(s['conviction'])}")
    print(f"  → {run_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
