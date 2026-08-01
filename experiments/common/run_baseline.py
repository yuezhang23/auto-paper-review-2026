"""Generate Stage-9a reviews with the **unmodified** pipeline.

This is the reference arm: every ablation and every external baseline is scored against
what the current `review_pipeline` produces. It is also the driver smoke test — it swaps no
modules, so any difference from `python -m review_pipeline.main` would be a bug in
:mod:`experiments.common.driver` rather than an experimental effect.

    python -m experiments.common.run_baseline --limit 1        # one paper, ~1 LLM call
    python -m experiments.common.run_baseline --dry-run        # price it first
    python -m experiments.common.run_baseline                  # the whole corpus

Related work (Modules 3+4) is **off** by default: it costs roughly a dozen extra LLM calls
and ten Tavily searches per paper, and none of the prior-work comparisons use it. Pass
``--related-work`` to turn it on; the choice is recorded in the run manifest either way.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from experiments.common import driver as D
from experiments.common import envelope as E
from experiments.common.corpus import add_corpus_args, corpus_from_args

EXPERIMENT = "baseline"
ARM_NAME = "pipeline"


def baseline_arm(*, related_work: bool = False, venue: str = "ICLR") -> D.ArmSpec:
    return D.ArmSpec(
        experiment=EXPERIMENT,
        name=ARM_NAME,
        params={"related_work": related_work, "venue": venue, "stage": "9a"},
        module_overrides={},                      # the point: nothing is swapped
        private_stages=frozenset({"review"}),     # keep the review out of the shared layer
        venue=venue,
        skip_related=not related_work,
        skip_ocr_related=True,
        # Review mode with related work off is a single Stage-9a call per paper.
        calls_per_paper=13 if related_work else 1,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_corpus_args(parser)
    parser.add_argument("--workers", type=int, default=None,
                        help="Papers in parallel (default: config.PIPELINE_WORKERS).")
    parser.add_argument("--related-work", action="store_true",
                        help="Enable Modules 3+4 (~13 LLM calls + 10 Tavily searches per paper).")
    parser.add_argument("--venue", default="ICLR")
    parser.add_argument("--run-id", default=None,
                        help="Reuse an existing run id to resume into the same directory.")
    parser.add_argument("--force-rerun", action="store_true",
                        help="Ignore cached stages and regenerate every review.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the planned call count and exit without spending.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    corpus = corpus_from_args(args)
    if not len(corpus):
        print("No papers matched the corpus filters.", file=sys.stderr)
        return 1

    arm = baseline_arm(related_work=args.related_work, venue=args.venue)

    # Resume: an existing run directory with reviews already on disk.
    run_id = args.run_id or E.new_run_id(EXPERIMENT, ARM_NAME, arm.params)
    out_dir = E.run_dir(EXPERIMENT, run_id)
    reviews_dir = out_dir / "reviews"
    reviews_dir.mkdir(parents=True, exist_ok=True)
    done = set() if args.force_rerun else {p.stem for p in reviews_dir.glob("*.md")}

    if args.dry_run:
        D.print_cost_estimate(D.estimate_cost(corpus, [arm], skip=done))
        return 0

    print(f"\n[{EXPERIMENT}/{ARM_NAME}] run {run_id} — {len(corpus)} papers"
          + (f", {len(done)} already done" if done else ""))

    D.assert_pipeline_contract()
    clients = D.build_clients(arm)

    env = E.RunEnvelope.create(
        EXPERIMENT, arm=ARM_NAME, corpus=corpus.describe(), params=arm.describe(),
        vendors=D.describe_vendors(clients), run_id=run_id,
    )
    for stem in sorted(done):
        env.papers.setdefault(stem, {"ok": True, "resumed": True})

    def persist(outcome: D.PaperOutcome) -> None:
        record = outcome.summary()
        if outcome.ok and outcome.result:
            md = outcome.result.get("output_md", "")
            E.write_text_atomic(reviews_dir / f"{outcome.stem}.md", md)
            record["review_chars"] = len(md)
            # Keep the parsed rating alongside, so downstream metrics need no re-parse.
            from experiments.common.review_md import parse_review_markdown
            parsed = parse_review_markdown(md)
            record["rating"] = parsed.get("rating") if parsed else None
            record["parsed"] = parsed is not None
        env.set_paper(outcome.stem, record)

    outcomes = D.run_corpus(corpus, arm, clients=clients, workers=args.workers,
                            force_rerun=args.force_rerun, skip=done, on_result=persist)

    n_ok = sum(1 for o in outcomes.values() if o.ok) + len(done)
    n_failed = sum(1 for o in outcomes.values() if not o.ok)
    env.finish({
        "n_papers": len(corpus),
        "n_ok": n_ok,
        "n_failed": n_failed,
        "n_resumed": len(done),
        "reviews_dir": str(reviews_dir.relative_to(E.REPO_ROOT)),
        "failures": {s: o.error for s, o in outcomes.items() if not o.ok},
    })

    print(f"\n[{EXPERIMENT}/{ARM_NAME}] {n_ok} ok, {n_failed} failed → {reviews_dir}")
    if n_failed:
        for stem, outcome in sorted(outcomes.items()):
            if not outcome.ok:
                print(f"  {stem}: {outcome.error}", file=sys.stderr)
    return 0 if n_failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
