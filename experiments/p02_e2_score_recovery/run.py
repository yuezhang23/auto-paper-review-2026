"""Check every arm's scores against its own prose.

    python -m experiments.p02_e2_score_recovery.run --dry-run
    python -m experiments.p02_e2_score_recovery.run --arms v0 coreviewer4
    python -m experiments.p02_e2_score_recovery.run --report-only <run-id>   # 0 API calls

One LLM call per (paper, arm), cached at the experiment root — not inside a run directory —
so a re-run after a metric change, or under a new run id, costs nothing.

The human held-out reviewer is included: real reviewers are the reference for how well a
written review pins down its own rating, and it is entirely possible they do worse than the
models.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path
from typing import Sequence

from experiments.common import RESULTS_ROOT
from experiments.common import dimension_scores as DS
from experiments.common import envelope as E
from experiments.common.arms import loader_for
from experiments.common.corpus import DIMENSION_LABELS, DIMENSIONS, Corpus, add_corpus_args, \
    corpus_from_args
from experiments.common.mdfmt import (NOTATION_NOTE, bullets, fmt_estimate,
                                      generated_banner, join_sections, md_table, provenance)
from experiments.common.stats import power_note
from experiments.p02_e2_score_recovery import EXPERIMENT
from experiments.p02_e2_score_recovery import judge as J
from experiments.p02_e2_score_recovery import metrics as M
from experiments.registry import BASE_ARM, all_arms, arm_by_id


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_corpus_args(parser)
    parser.add_argument("--arms", nargs="+", default=None,
                        help="Arm ids (default: every arm with reviews on disk).")
    parser.add_argument("--base", default=BASE_ARM)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true", help="Re-judge cached papers.")
    parser.add_argument("--report-only", metavar="RUN_ID", default=None,
                        help="Recompute metrics and report from cached judgements.")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


#: Blind judgements are a property of (paper, arm), not of the invocation that paid for
#: them, so they live at the experiment root rather than inside a run directory — same
#: reasoning as the p01 gate cache. Keeping them per-run meant a new run id silently
#: re-spent every call, and made a run directory expensive to delete.
RECOVERED_DIR = RESULTS_ROOT / EXPERIMENT / "recovered"


def judgements_path(arm_id: str) -> Path:
    return RECOVERED_DIR / f"{arm_id}.json"


def judge_arm(corpus: Corpus, arm_id: str, vendor, *,
              workers: int, force: bool) -> dict[str, dict]:
    """Blind judgements for one arm, cached and resumable."""
    arm = arm_by_id(arm_id)
    loader = loader_for(arm) if arm else None
    if loader is None:
        return {}

    path = judgements_path(arm_id)
    cached: dict[str, dict] = {}
    if path.exists() and not force:
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cached = {}

    reviews = {}
    for paper in corpus:
        if paper.stem in cached:
            continue
        loaded = loader.load(paper)
        if loaded.ok and loaded.structured:
            reviews[paper.stem] = loaded.structured

    out = dict(cached)
    if reviews:
        def work(item):
            stem, review = item
            try:
                return stem, J.recover_scores(review, vendor, label=f"{arm_id}[{stem}]")
            except Exception as exc:  # noqa: BLE001
                print(f"    {arm_id}[{stem}] recovery failed: {type(exc).__name__}: {exc}")
                return stem, None

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for future in concurrent.futures.as_completed(
                    [pool.submit(work, item) for item in reviews.items()]):
                stem, recovered = future.result()
                if recovered:
                    out[stem] = recovered
                    E.write_json_atomic(path, out)
    return out


def measure(corpus: Corpus, arm_ids: Sequence[str], *,
            base: str, n_boot: int, seed: int) -> dict:
    """Consistency metrics from whatever judgements are on disk. Zero API calls."""
    by_arm: dict[str, dict[str, dict]] = {}
    for arm_id in arm_ids:
        recovered = {}
        path = judgements_path(arm_id)
        if path.exists():
            try:
                recovered = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                recovered = {}
        if not recovered:
            continue
        recorded_dims = (_human_dimensions(corpus) if arm_id == "human_holdout"
                         else DS.find(arm_id))
        arm = arm_by_id(arm_id)
        loader = loader_for(arm) if arm else None
        per_paper = {}
        for paper in corpus:
            if paper.stem not in recovered:
                continue
            rating = None
            if loader is not None:
                loaded = loader.load(paper)
                rating = loaded.rating if loaded.ok else None
            per_paper[paper.stem] = M.paper_entry(
                rating, recorded_dims.get(paper.stem), recovered[paper.stem])
        if per_paper:
            by_arm[arm_id] = per_paper

    return {
        "by_arm": by_arm,
        "summary": {
            "arms": {a: M.summarize_arm(p, n_boot=n_boot, seed=seed)
                     for a, p in by_arm.items()},
            "paired": (M.compare_arms(by_arm, base, n_boot=n_boot, seed=seed)
                       if base in by_arm else {}),
            "base": base if base in by_arm else None,
            "power": {"n_papers": len(corpus), "note": power_note(len(corpus))},
        },
    }


def _human_dimensions(corpus: Corpus) -> dict[str, dict[str, int]]:
    """The human committee's mapped dimension scores, for the ceiling arm."""
    out = {}
    for paper in corpus:
        flat = DS.flatten(paper.human_dims or {})
        if flat:
            out[paper.stem] = flat
    return out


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
            fmt_estimate(s["rating_consistency"]),
            fmt_estimate(s["rating_residual"], digits=2, signed=True),
            fmt_estimate(s["dimension_consistency"]),
            fmt_estimate(s["dimension_residual"], digits=2, signed=True),
            fmt_estimate(s["judge_confidence"], digits=1),
        ])
    table = md_table(
        ["arm", "n", "rating consistency", "rating residual", "dimension consistency",
         "dimension residual", "judge confidence"], rows,
        align=["l", "r", "r", "r", "r", "r", "r"])

    dim_rows = []
    for dim in DIMENSIONS:
        row = [DIMENSION_LABELS[dim]]
        for arm_id in arm_ids:
            s = summary["arms"].get(arm_id)
            row.append(fmt_estimate((s or {}).get("per_dimension", {}).get(dim)) if s else "—")
        dim_rows.append(row)
    measured = [a for a in arm_ids if a in summary["arms"]]
    dim_table = md_table(
        ["dimension"] + [(arm_by_id(a).label if arm_by_id(a) else a) for a in measured],
        [[r[0]] + [r[1 + arm_ids.index(a)] for a in measured] for r in dim_rows])

    worst_rows = []
    for arm_id in measured:
        for stem, entry in M.worst_papers(result["by_arm"][arm_id], limit=3):
            worst_rows.append([
                arm_id, stem,
                f"{entry['rating_recorded']:g}" if entry["rating_recorded"] is not None else "—",
                f"{entry['rating_recovered']:g}" if entry["rating_recovered"] is not None else "—",
                entry.get("severity") or "—",
                f"{entry['rating_consistency']:.2f}",
            ])
    worst = md_table(["arm", "paper", "recorded", "recovered from prose", "prose stance",
                      "consistency"], worst_rows) if worst_rows else "_(none)_"

    paired_rows = []
    for name, cmp in summary["paired"].items():
        for label, _ in M.PAIRED_METRICS:
            est = cmp.get(f"delta_{label}")
            if est and est.get("value") is not None:
                lo, hi = est.get("ci_low"), est.get("ci_high")
                clear = lo is not None and hi is not None and (lo > 0 or hi < 0)
                paired_rows.append([name, label, fmt_estimate(est, signed=True),
                                    "yes" if clear else "no"])
    paired = (md_table(["comparison", "metric", "paired Δ [95% CI]", "CI excludes 0"],
                       paired_rows) if paired_rows else "_(no paired comparison available)_")

    return join_sections([
        generated_banner("experiments.p02_e2_score_recovery.run"),
        f"# Score-critique consistency — run `{run_id}`",
        "**The question.** A review carries a rating and seven dimension scores. Does its own "
        "prose actually support those numbers, or were they decided independently of what "
        "the review says?",
        "**The method,** from prior work **p02** (Bharti, Dalal & Panchal, *Co-RevieweR*, "
        "Scientometrics 2026), used here as a use-case **2.2** score check. The paper reports "
        "\"score-critique consistency\" as a headline measure but never says how to compute "
        "it. This makes it operational the way the name implies.",
        "## How to read this report",
        "One LLM call per (paper, arm):",
        "1. **Blind the review.** Every standalone numeral is replaced by a typed placeholder "
        "— `[NUM]`, `[PCT]`, `[YEAR]`, `[REF]` — and the scorecard lines (`Rating:`, "
        "`Confidence:`) are dropped whole rather than masked, since a masked `Rating: [NUM]` "
        "still tells the judge where the answer was. Identifiers keep their digits "
        "(`Qwen2.5-VL`, `7B`, `F1`): a rating never hides inside a model name. A surviving "
        "bare quantity **raises** rather than silently degrading the measure.\n"
        "2. **Reconstruct.** A judge reads the blinded prose — and never the paper — and "
        "predicts the rating and all seven dimensions, writing its evidence before each "
        "score.\n"
        "3. **Compare** the reconstruction against what the arm actually recorded.",
        "Two numbers come out of that, and they answer different questions:",
        bullets([
            "**consistency** = `1 - |recorded - recovered| / 9` — how tightly the prose pins "
            "the number down. 1.0 means a reader recovers the exact score from the text "
            "alone. On the same 0-1 axis as the rest of the project.",
            "**residual** = `recovered - recorded` — the *direction* it misses. Negative "
            "means the review reads **harsher than it scores**: the prose names the problems "
            "and the number does not follow. That is the prose-level mechanism behind "
            "leniency, and it is the interesting half.",
        ]),
        "Blinding is what makes this a check rather than a paraphrase exercise. With the "
        "numerals left in, the judge copies them and recovery is trivially perfect.",
        "### Notation",
        NOTATION_NOTE,
        "### This run",
        provenance(config or {}, {
            "cost": f"1 LLM call per (paper, arm) = {n_papers} × {len(arm_ids)} calls",
            "judge sees": "the review only — never the paper, never the score",
            "cache": "`results/p02_e2_score_recovery/recovered/<arm>.json`, keyed by paper "
                     "so a new run id re-spends nothing",
        }),
        "## Consistency by arm",
        table,
        "## Consistency by dimension",
        "_Which dimensions the reviews actually argue for. A dimension the review never "
        "discusses is scored 5 by the judge and will show middling consistency by "
        "construction — read a low value here as 'the review does not make this case', not "
        "as 'the score is wrong'._",
        dim_table,
        "## Papers whose prose least supports their score",
        "_The three widest gaps per arm. **recorded** is the score the arm emitted; "
        "**recovered** is what a reader gets from the blinded prose; **prose stance** is the "
        "judge's own one-word read of the review's severity, chosen independently of any "
        "number. These are individually checkable — pull the review up and decide for "
        "yourself whether the text supports the score._",
        worst,
        f"## Paired deltas vs `{summary.get('base')}`",
        "_Paired over the same papers, which at this sample size is the only valid arm-to-arm "
        "read: two independent intervals in the table above overlap even where the paired "
        "difference clearly does not._",
        paired,
        "## Caveats",
        "- The judge sees the review and never the paper. This measures internal "
        "consistency only — a review can be perfectly self-consistent and entirely wrong.",
        "- **The human row's dimension residual is confounded and its rating residual is "
        "not.** The rating compared against is the held-out reviewer's own; the dimension "
        "scores are the *committee's* aligned scores, because no per-reviewer dimension "
        "scores exist. So part of that row's dimension gap is one reviewer differing from "
        "their colleagues rather than from themselves. Read the human dimension figure as a "
        "loose upper bound on disagreement, and the human rating figure as a real "
        "measurement.",
        "- Blinding replaces numerals with typed placeholders and drops scorecard lines; a "
        "surviving digit raises rather than silently degrading the measure.",
        "- Recovery is itself a model judgement, so the absolute level carries the judge's "
        "own calibration. Arm-to-arm differences use one judge on the same papers and are "
        "the interpretable quantity.",
        f"- **Statistical power** — {power_note(n_papers)}",
        "## Where the detail lives, and how to regenerate",
        bullets([
            "`results/p02_e2_score_recovery/recovered/<arm>.json` — every judgement: the "
            "reconstructed rating and dimensions, the evidence phrase behind each, and the "
            "judge's stated confidence. Keyed by paper, so it is reused across runs.",
            "`run.json` beside this file — per-paper consistency and residuals for every arm.",
            "`python -m experiments.p02_e2_score_recovery.run --report-only <run-id>` — "
            "rebuild this report from the cache, **zero API calls**.",
            "`python -m experiments.p02_e2_score_recovery.run --force` — re-judge everything.",
        ]),
    ])


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    corpus = corpus_from_args(args)
    if not len(corpus):
        print("No papers matched the corpus filters.", file=sys.stderr)
        return 1

    arm_ids = list(args.arms) if args.arms else [a.arm_id for a in all_arms() if a.available]

    if args.dry_run:
        print(f"[p02/2.2 score recovery] {len(corpus)} papers × {len(arm_ids)} arms "
              f"= {len(corpus) * len(arm_ids)} calls (1 per paper per arm)")
        for arm_id in arm_ids:
            print(f"  {arm_id}")
        return 0

    vendors: dict[str, str] = {}
    if args.report_only:
        run_path = E.resolve_run(EXPERIMENT, args.report_only)
        run_id = run_path.name
    else:
        run_id = args.run_id or E.new_run_id(EXPERIMENT, "all", {"arms": sorted(arm_ids)})
        run_path = E.run_dir(EXPERIMENT, run_id)

        from review_pipeline.infra.clients import PipelineClients
        vendor = PipelineClients.build().vendor("review")
        vendors = {"blind judge": vendor.describe()}
        print(f"\n[p02/2.2 score recovery] {len(corpus)} papers · {len(arm_ids)} arms · "
              f"{vendor.describe()}")
        for arm_id in arm_ids:
            judged = judge_arm(corpus, arm_id, vendor,
                               workers=args.workers, force=args.force)
            print(f"  {arm_id:<26} {len(judged)} judged")

    result = measure(corpus, arm_ids, base=args.base,
                     n_boot=args.bootstrap, seed=args.seed)

    env = E.RunEnvelope.create(EXPERIMENT, arm="+".join(sorted(arm_ids)),
                               corpus=corpus.describe(), vendors=vendors,
                               params={"arms": sorted(arm_ids), "base": args.base,
                                       "prompt_version": J.PROMPT_VERSION},
                               run_id=run_id)
    for stem in corpus.stems:
        env.papers[stem] = {a: result["by_arm"].get(a, {}).get(stem) for a in arm_ids}
    env.finish(result["summary"])
    E.write_text_atomic(run_path / "report.md",
                        render_report(result, arm_ids, run_id, len(corpus), env.config))

    for arm_id in arm_ids:
        s = result["summary"]["arms"].get(arm_id)
        if s:
            print(f"  {arm_id:<26} rating consistency "
                  f"{fmt_estimate(s['rating_consistency'])}  residual "
                  f"{fmt_estimate(s['rating_residual'], digits=2, signed=True)}")
    print(f"  → {run_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
