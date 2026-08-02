"""Import a notebook run, then adapt it into reviews the rest of the layer can consume.

    python -m experiments.p01_g1_deepreviewer_model.ingest --file ~/Downloads/<arm>.json
    python -m experiments.p01_g1_deepreviewer_model.adapt  --arm <arm> [--score-dimensions]

``ingest`` validates against ``contract.py`` and **refuses on a corpus mismatch**. That check
exists because "we ran a slightly different corpus" is both easy to do and nearly impossible
to detect later — it would just look like the baseline being mysteriously worse.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from experiments.common import RESULTS_ROOT
from experiments.common.corpus import add_corpus_args, corpus_from_args
from experiments.common.envelope import write_json_atomic
from experiments.p01_g1_deepreviewer_model import EXPERIMENT
from experiments.p01_g1_deepreviewer_model.adapter import adapt_paper
from experiments.p01_g1_deepreviewer_model.contract import compare_corpus, corpus_descriptor, validate

RAW_DIR = RESULTS_ROOT / EXPERIMENT / "raw"
PARSED_DIR = RESULTS_ROOT / EXPERIMENT / "parsed"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_corpus_args(parser)
    parser.add_argument("--file", type=Path, required=True, help="The JSON the notebook produced.")
    parser.add_argument("--arm", default=None, help="Override the arm name in the run config.")
    parser.add_argument("--allow-corpus-mismatch", action="store_true",
                        help="Import anyway when the notebook ran different paper text.")
    args = parser.parse_args(argv)

    envelope = json.loads(Path(args.file).read_text(encoding="utf-8"))

    problems = validate(envelope)
    if problems:
        print(f"{args.file} does not satisfy the run contract:", file=sys.stderr)
        for p in problems[:20]:
            print(f"  - {p}", file=sys.stderr)
        return 2

    corpus = corpus_from_args(args)
    mismatches = compare_corpus(corpus_descriptor(corpus),
                                envelope["config"].get("corpus", {}))
    if mismatches:
        stream = sys.stderr if not args.allow_corpus_mismatch else sys.stdout
        print("corpus mismatch between the run and the local corpus:", file=stream)
        for m in mismatches:
            print(f"  - {m}", file=stream)
        if not args.allow_corpus_mismatch:
            print("  refusing to import; pass --allow-corpus-mismatch to override",
                  file=sys.stderr)
            return 3

    arm = args.arm or envelope["config"]["arm"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    write_json_atomic(RAW_DIR / f"{arm}.json", envelope)

    summary = envelope.get("summary", {})
    print(f"[deepreviewer] imported '{arm}' — {summary.get('n_ok', 0)} ok / "
          f"{summary.get('n_papers', 0)} papers, "
          f"{summary.get('n_truncated', 0)} truncated")
    print(f"  model: {envelope['config'].get('model_id')} "
          f"({envelope['config'].get('mode')}, {envelope['config'].get('dtype')})")
    print(f"  → {RAW_DIR / f'{arm}.json'}")
    print(f"\nNext: python -m experiments.p01_g1_deepreviewer_model.adapt --arm {arm}")
    return 0


def adapt_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Adapt an imported DeepReviewer run into ILCRReview-shaped files.")
    add_corpus_args(parser)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--score-dimensions", action="store_true",
                        help="Also score each review on the 7 dimensions via the shared "
                             "aligner (1 LLM call per paper).")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)

    raw_path = RAW_DIR / f"{args.arm}.json"
    if not raw_path.exists():
        print(f"no imported run at {raw_path}; run ingest first", file=sys.stderr)
        return 1
    envelope = json.loads(raw_path.read_text(encoding="utf-8"))
    corpus = corpus_from_args(args)

    out_dir = PARSED_DIR / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)

    adapted, notes_count, truncated = {}, 0, 0
    for stem, paper in envelope.get("papers", {}).items():
        payload = adapt_paper(paper)
        adapted[stem] = payload
        notes_count += len(payload.get("mapping_notes") or [])
        truncated += int(bool(payload.get("input_truncated")))

    if args.score_dimensions:
        from experiments.p03_e2_style_bias_check.scores import score_arm_reviews
        from review_pipeline.infra.clients import PipelineClients

        reviews = {s: p["review"] for s, p in adapted.items() if p.get("review")}
        print(f"\n[deepreviewer] scoring {len(reviews)} reviews on 7 dimensions")
        scores = score_arm_reviews(
            corpus, reviews, PipelineClients.build().llm,
            cache_path=PARSED_DIR / f"{args.arm}_dimension_scores.json",
            workers=args.workers)
        for stem, payload in adapted.items():
            if stem in scores:
                payload["dimension_scores"] = {k: v for k, v in scores[stem].items()
                                               if k != "rating"}

    for stem, payload in adapted.items():
        write_json_atomic(out_dir / f"{stem}.json", payload)

    ok = sum(1 for p in adapted.values() if p.get("review"))
    print(f"\n[deepreviewer] adapted {ok}/{len(adapted)} papers · "
          f"{truncated} had truncated input · {notes_count} mapping notes recorded")
    print(f"  → {out_dir}")
    print(f"\nNext:\n"
          f"  python -m experiments.p01_e1_issue_coverage.coverage --arm {args.arm} "
          f"--arm-kind structured_json --reviews-dir {out_dir}\n"
          f"  python -m experiments.p01_g1_deepreviewer_model.compare --arms pipeline {args.arm} human_holdout")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
