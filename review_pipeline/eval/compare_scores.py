"""Tabulate one paper's dimension scores across vendors, against the human committee.

    python -m review_pipeline.eval.compare_scores 585 --dir out/scores585

Reads whatever ``<stem>.<vendor>.json`` files ``score_one`` wrote and joins them to the
human-aligned dimension scores for the same paper. The human column is the committee's real
reviews put through ``eval/review_scoring``'s aligner, which is what every other comparison
in this project uses as ground truth.

Lives in ``eval/`` rather than beside the scorer because it is analysis over finished
artifacts, not a stage: it reads JSON that a run already wrote, makes no API call, and reaches
into ``experiments.common.corpus`` for the human column — a direction ``review_pipeline``'s
pipeline packages deliberately do not import in.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from review_pipeline.infra.tools import DIMENSIONS

_SHORT = {
    "originality": "originality",
    "importance_of_research_question": "importance",
    "claims_well_supported": "claims supported",
    "soundness_of_experiments": "soundness",
    "clarity_of_writing": "clarity",
    "value_to_research_community": "community value",
    "contextualization_relative_to_prior_work": "prior-work context",
}


def human_dims(stem: str) -> dict[str, int] | None:
    import argparse as _a

    from experiments.common.corpus import add_corpus_args, corpus_from_args

    parser = _a.ArgumentParser()
    add_corpus_args(parser)
    record = next((r for r in corpus_from_args(parser.parse_args([])) if r.stem == stem), None)
    if record is None or not record.human_dims:
        return None
    return {k: v["score"] for k, v in record.human_dims.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stem")
    parser.add_argument("--dir", type=Path, default=Path("out/scores585"))
    args = parser.parse_args(argv)

    runs = {}
    for path in sorted(args.dir.glob(f"{args.stem}.*.json")):
        if path.name.endswith(".ledger.json"):
            continue
        payload = json.loads(path.read_text())
        runs[payload["vendor"]] = payload
    if not runs:
        print(f"no score files under {args.dir}")
        return 1

    human = human_dims(args.stem)
    vendors = list(runs)

    print(f"\n## Paper {args.stem} — dimension scores\n")
    head = ["dimension", *vendors] + (["human"] if human else [])
    print("| " + " | ".join(head) + " |")
    print("| " + " | ".join(["---"] + ["---:"] * (len(head) - 1)) + " |")
    for dim in DIMENSIONS:
        row = [_SHORT[dim]]
        for v in vendors:
            row.append(str(runs[v]["scores"][dim]["score"]))
        if human:
            row.append(str(human.get(dim, "—")))
        print("| " + " | ".join(row) + " |")

    mean_row = ["**mean**"]
    for v in vendors:
        mean_row.append(f"**{statistics.mean(runs[v]['scores'][d]['score'] for d in DIMENSIONS):.2f}**")
    if human:
        mean_row.append(f"**{statistics.mean(human[d] for d in DIMENSIONS if d in human):.2f}**")
    print("| " + " | ".join(mean_row) + " |")

    if human:
        print("\n### Distance from the human committee\n")
        print("| vendor | MAE | bias | dims within ±1 |")
        print("| --- | ---: | ---: | ---: |")
        for v in vendors:
            diffs = [runs[v]["scores"][d]["score"] - human[d] for d in DIMENSIONS if d in human]
            print(f"| {v} | {statistics.mean(abs(x) for x in diffs):.2f} | "
                  f"{statistics.mean(diffs):+.2f} | {sum(1 for x in diffs if abs(x) <= 1)}/{len(diffs)} |")

    print("\n### Evidence and cost\n")
    print("| vendor | model | ledger records | quotes verified | dims grounded | invented ids | context | seconds |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for v in vendors:
        r = runs[v]
        stats = r["ledger_stats"]
        grounded = sum(1 for j in r["judgments"].values() if j["grounded"])
        invented = sum(len(j["invented_ids"]) for j in r["judgments"].values())
        rate = stats.get("quote_verified_rate")
        print(f"| {v} | `{r['model']}` | {stats['n_records']} | "
              f"{f'{rate:.0%}' if rate is not None else '—'} | {grounded}/7 | {invented} | "
              f"{r['context_chars']:,} ch | {r['seconds']:.0f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
