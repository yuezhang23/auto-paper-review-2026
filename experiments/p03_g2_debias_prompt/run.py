"""Generate reviews with the bias-controlled prompt.

    python -m experiments.p03_g2_debias_prompt.run --dry-run
    python -m experiments.p03_g2_debias_prompt.run

Turns the LLM-REVal audit into an intervention that the shared coverage protocol can judge
alongside every other arm.
"""
from __future__ import annotations

import argparse
import sys
from typing import Sequence

from experiments.common import driver as D
from experiments.common import envelope as E
from experiments.common.corpus import add_corpus_args, corpus_from_args
from experiments.p03_g2_debias_prompt import EXPERIMENT
from experiments.p03_g2_debias_prompt.module import make_arm


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_corpus_args(parser)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--run-id", default="debias-22")
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    corpus = corpus_from_args(args)
    arm = make_arm()
    if args.dry_run:
        D.print_cost_estimate(D.estimate_cost(corpus, [arm]))
        return 0

    run_path = E.run_dir(EXPERIMENT, args.run_id)
    reviews_dir = run_path / "reviews" / arm.name
    reviews_dir.mkdir(parents=True, exist_ok=True)
    done = set() if args.force_rerun else {p.stem for p in reviews_dir.glob("*.json")}

    D.assert_pipeline_contract()
    clients = D.build_clients(arm)
    env = E.RunEnvelope.create(EXPERIMENT, arm=arm.name, corpus=corpus.describe(),
                               params=arm.describe(), vendors=D.describe_vendors(clients),
                               run_id=args.run_id, filename="run_arm.json")

    def persist(outcome: D.PaperOutcome) -> None:
        if outcome.ok and outcome.result:
            E.write_json_atomic(reviews_dir / f"{outcome.stem}.json",
                                {"review": outcome.result.get("review")})
            E.write_text_atomic(reviews_dir / f"{outcome.stem}.md",
                                outcome.result.get("output_md", ""))
        env.set_paper(outcome.stem, outcome.summary())

    outcomes = D.run_corpus(corpus, arm, clients=clients, workers=args.workers,
                            force_rerun=args.force_rerun, skip=done, on_result=persist)
    n_failed = sum(1 for o in outcomes.values() if not o.ok)
    env.finish({"n_ok": len(outcomes) - n_failed + len(done), "n_failed": n_failed,
                "reviews_dir": str(reviews_dir)})
    print(f"\n[p03/debias_prompt] {len(outcomes) - n_failed + len(done)} ok, "
          f"{n_failed} failed → {reviews_dir}")
    return 0 if n_failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
