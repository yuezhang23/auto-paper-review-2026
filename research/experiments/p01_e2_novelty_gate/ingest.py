"""Import a DeepReviewer notebook run and turn it into gate records this package can read.

    python -m experiments.p01_e2_novelty_gate.ingest --file ~/Downloads/<arm>.json
    python -m experiments.p01_e2_novelty_gate.run --check-only --gate-dir gate-<arm>

**The notebook generated; this adjudicates.** Every raw JSON object it brought back goes
through the same functions the API judge's answers did — ``setting.normalize``,
``gate.normalize_claims`` (which assigns the ``C01…`` ids), and above all
``gate.validate_verdicts``, which drops citations to candidates that do not exist and
downgrades any verdict the evidence gate does not license. Running that policy once, here,
is what makes the two judges' records comparable at all: the same repairs, counted the same
way, against the same candidate ids.

Two refusals, both because the failure they catch is invisible afterwards:

- **A corpus mismatch.** The notebook ran different paper text; every comparison downstream
  would be quietly wrong and would just look like the baseline being worse.
- **A pool version mismatch.** The candidate pool was rebuilt locally after the bundle was
  exported, so the ``P01…`` ids the model cited no longer mean what they meant on Colab.

Records land in ``results/p01_e2_novelty_gate/gate-<arm>/`` rather than in ``gate/``. The API
judge's records are not overwritten — the whole point is to have both.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from experiments.common import RESULTS_ROOT
from experiments.common.corpus import Corpus, add_corpus_args, corpus_from_args
from experiments.common.envelope import write_json_atomic
from experiments.p01_e2_novelty_gate import EXPERIMENT, PROMPT_VERSIONS
from experiments.p01_e2_novelty_gate import evidence as EV
from experiments.p01_e2_novelty_gate import gate as G
from experiments.p01_e2_novelty_gate import matrix as MX
from experiments.p01_e2_novelty_gate import setting as S
from experiments.p01_e2_novelty_gate.bundle import compare_corpus, corpus_descriptor, validate
from experiments.p01_e2_novelty_gate.schemas import VERDICTS

RAW_DIR = RESULTS_ROOT / EXPERIMENT / "raw"
API_GATE_DIR = RESULTS_ROOT / EXPERIMENT / "gate"


def gate_dir(arm: str) -> Path:
    return RESULTS_ROOT / EXPERIMENT / f"gate-{arm}"


def matrix_dir(arm: str) -> Path:
    return RESULTS_ROOT / EXPERIMENT / f"matrix-{arm}"


def _load_pool(stem: str) -> dict:
    path = EV.POOL_DIR / f"{stem}.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _cached_api_gate(stem: str) -> dict:
    path = API_GATE_DIR / f"{stem}.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def build_record(paper, entry: dict, pool: dict, *, claims_source: str,
                 judge: dict) -> dict | None:
    """One paper's gate record, from its three generations. ``None`` if unusable.

    The pool is narrowed to the candidates the model was actually shown, so
    :func:`gate.validate_verdicts` treats a citation to a candidate that was trimmed for
    context exactly as it treats an invented one — because from the model's side they are
    the same thing, and counting a citation the model could not have read would be worse
    than dropping it.
    """
    stages = entry.get("stages") or {}
    verdict_stage = stages.get("adjudicate") or {}
    if verdict_stage.get("status") != "ok":
        return None

    setting = S.normalize((stages.get("setting") or {}).get("parsed") or {})

    if claims_source == "api_judge_gate":
        claims = ((_cached_api_gate(paper.stem).get("claims")) or {})
        if not claims.get("claims"):
            return None
    else:
        claims_stage = stages.get("claims") or {}
        if claims_stage.get("status") != "ok":
            return None
        claims = G.normalize_claims(claims_stage.get("parsed") or {}, paper)

    shown = set(entry.get("candidate_ids_shown") or [])
    shown_pool = dict(pool, candidates=[c for c in (pool.get("candidates") or [])
                                        if c["candidate_id"] in shown])
    verdicts = G.validate_verdicts(verdict_stage.get("parsed") or {}, claims,
                                   shown_pool, paper.stem)
    summary = G.support(claims, verdicts)
    summary["n_candidates"] = len(shown_pool["candidates"])

    return {
        "stem": paper.stem,
        "title": paper.title,
        "setting": setting,
        "pool": {**{k: pool.get(k) for k in
                    ("n_total", "n_kept", "n_cited", "n_retrieved", "n_baselines",
                     "n_baselines_found", "n_baselines_sought", "n_excluded_later",
                     "n_undated", "cutoff", "venue", "truncated")},
                 # What this judge actually read, which is not what the pool holds.
                 "n_kept": len(shown_pool["candidates"]),
                 "n_withheld_for_context": pool.get("n_kept", 0) - len(shown_pool["candidates"])},
        "candidates": shown_pool["candidates"],
        "excluded_later": pool.get("excluded_later", []),
        "claims": claims,
        "verdicts": verdicts,
        "support": summary,
        "prompt_versions": dict(PROMPT_VERSIONS),
        # Everything that makes this record *not* the API judge's, in one place.
        "judge": judge,
    }


def compare_judges(records: dict[str, dict], claims_source: str) -> dict:
    """This judge's gate against the API judge's, on whatever the two share.

    Paper-level always: claim counts, tag distribution, novelty support. Claim-level **only**
    in ``--claims-from-gate`` mode, where both judges adjudicated the same ``C01…`` ids over
    the same pool and a per-claim agreement rate means something. In the default mode each
    judge extracted its own claims, so ``C01`` is not the same claim on both sides and a
    per-claim rate would be a number about nothing.
    """
    rows, agree, total, flips = [], 0, 0, []
    counts = {"model": dict.fromkeys(VERDICTS, 0), "api": dict.fromkeys(VERDICTS, 0)}

    for stem in sorted(records):
        mine, theirs = records[stem], _cached_api_gate(stem)
        mine_sup, their_sup = mine.get("support") or {}, theirs.get("support") or {}
        for tag in VERDICTS:
            counts["model"][tag] += (mine_sup.get("counts") or {}).get(tag, 0)
            counts["api"][tag] += (their_sup.get("counts") or {}).get(tag, 0)
        rows.append({
            "stem": stem,
            "model_n_claims": mine_sup.get("n_claims", 0),
            "api_n_claims": their_sup.get("n_claims"),
            "model_support": mine_sup.get("novelty_support"),
            "api_support": their_sup.get("novelty_support"),
            "model_counts": mine_sup.get("counts", {}),
            "api_counts": their_sup.get("counts", {}),
            "n_candidates_shown": mine_sup.get("n_candidates", 0),
            "n_candidates_api": (theirs.get("pool") or {}).get("n_kept"),
        })

        if claims_source != "api_judge_gate" or not theirs:
            continue
        their_tags = {v["claim_id"]: v["verdict"]
                      for v in (theirs.get("verdicts") or {}).get("verdicts", [])}
        for verdict in (mine.get("verdicts") or {}).get("verdicts", []):
            cid = verdict["claim_id"]
            if cid not in their_tags:
                continue
            total += 1
            if verdict["verdict"] == their_tags[cid]:
                agree += 1
            else:
                flips.append({"stem": stem, "claim_id": cid,
                              "api": their_tags[cid], "model": verdict["verdict"]})

    return {
        "claims_source": claims_source,
        "n_papers": len(rows),
        "per_paper": rows,
        "tag_totals": counts,
        "claim_level": ({"n_claims": total, "n_agree": agree,
                         "agreement": (agree / total) if total else None,
                         "disagreements": flips}
                        if claims_source == "api_judge_gate" else None),
        "note": ("Both judges adjudicated the same claim ids over the same candidate pool, so "
                 "the claim-level agreement rate is a paired comparison of the judgement step."
                 if claims_source == "api_judge_gate" else
                 "Each judge extracted its own claims, so only paper-level quantities are "
                 "comparable. Run the bundle with --claims-from-gate for a paired comparison."),
    }


def _print_comparison(comparison: dict) -> None:
    print(f"\n{'paper':>7} {'claims':>7} {'cand':>5} {'support':>8}   "
          f"{'api claims':>10} {'api cand':>8} {'api support':>11}")
    for row in comparison["per_paper"]:
        def fmt(value):
            return "n/a" if value is None else f"{value:.2f}"
        print(f"{row['stem']:>7} {row['model_n_claims']:>7} {row['n_candidates_shown']:>5} "
              f"{fmt(row['model_support']):>8}   "
              f"{str(row['api_n_claims'] if row['api_n_claims'] is not None else '—'):>10} "
              f"{str(row['n_candidates_api'] if row['n_candidates_api'] is not None else '—'):>8} "
              f"{fmt(row['api_support']):>11}")

    totals = comparison["tag_totals"]
    print(f"\n{'tag':>26} {'this judge':>11} {'api judge':>10}")
    for tag in VERDICTS:
        print(f"{tag:>26} {totals['model'][tag]:>11} {totals['api'][tag]:>10}")

    claim_level = comparison.get("claim_level")
    if claim_level and claim_level["n_claims"]:
        rate = claim_level["agreement"]
        print(f"\nclaim-level agreement (same claims, same pool): "
              f"{rate:.0%} ({claim_level['n_agree']}/{claim_level['n_claims']})")
        for flip in claim_level["disagreements"][:10]:
            print(f"    {flip['stem']:>6} {flip['claim_id']}  "
                  f"api={flip['api']} → model={flip['model']}")
    else:
        print(f"\n{comparison['note']}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_corpus_args(parser)
    parser.add_argument("--file", type=Path, required=True,
                        help="The JSON the notebook produced.")
    parser.add_argument("--arm", default=None, help="Override the arm name in the run config.")
    parser.add_argument("--allow-corpus-mismatch", action="store_true",
                        help="Import anyway when the notebook ran different paper text.")
    parser.add_argument("--allow-pool-mismatch", action="store_true",
                        help="Import anyway when the local pool was rebuilt since the bundle "
                             "was exported. The candidate ids may no longer line up.")
    args = parser.parse_args(argv)

    envelope = json.loads(args.file.read_text(encoding="utf-8"))
    problems = validate(envelope)
    if problems:
        print(f"{args.file} does not satisfy the run contract:", file=sys.stderr)
        for problem in problems[:20]:
            print(f"  - {problem}", file=sys.stderr)
        return 2

    config = envelope["config"]
    corpus: Corpus = corpus_from_args(args)
    mismatches = compare_corpus(corpus_descriptor(corpus), config.get("corpus", {}))
    if mismatches:
        stream = sys.stdout if args.allow_corpus_mismatch else sys.stderr
        print("corpus mismatch between the run and the local corpus:", file=stream)
        for mismatch in mismatches:
            print(f"  - {mismatch}", file=stream)
        if not args.allow_corpus_mismatch:
            print("  refusing to import; pass --allow-corpus-mismatch to override",
                  file=sys.stderr)
            return 3

    if config.get("pool_version") and config["pool_version"] != EV.POOL_VERSION:
        message = (f"the notebook ran pool {config['pool_version']!r} but this checkout builds "
                   f"{EV.POOL_VERSION!r} — the P01… ids it cited may not mean the same works")
        if not args.allow_pool_mismatch:
            print(f"{message}\n  refusing to import; pass --allow-pool-mismatch to override",
                  file=sys.stderr)
            return 4
        print(f"warning: {message}")

    arm = args.arm or config["arm"]
    claims_source = config.get("claims_source", "model")
    judge = {"arm": arm, "kind": "deepreviewer_notebook",
             "model_id": config.get("model_id"), "dtype": config.get("dtype"),
             "quantization": config.get("quantization"),
             "max_model_len": config.get("max_model_len"),
             "temperature": config.get("temperature"), "seed": config.get("seed"),
             "claims_source": claims_source,
             "max_candidates": config.get("max_candidates"),
             "pool_version": config.get("pool_version"),
             "run_finished_at": config.get("finished_at")}

    write_json_atomic(RAW_DIR / f"{arm}.json", envelope)

    records, skipped, no_pool = {}, [], []
    for paper in corpus:
        entry = (envelope.get("papers") or {}).get(paper.stem)
        if not entry:
            continue
        pool = _load_pool(paper.stem)
        if not pool:
            no_pool.append(paper.stem)
            continue
        record = build_record(paper, entry, pool, claims_source=claims_source, judge=judge)
        if record is None:
            skipped.append(paper.stem)
            continue
        records[paper.stem] = record
        write_json_atomic(gate_dir(arm) / f"{paper.stem}.json", record)

    if not records:
        print("nothing usable in the run — every paper is missing its adjudication stage",
              file=sys.stderr)
        return 1

    MX.write_all(records, out_dir=matrix_dir(arm))
    comparison = compare_judges(records, claims_source)
    write_json_atomic(RESULTS_ROOT / EXPERIMENT / f"judge_comparison.{arm}.json", comparison)

    repairs = sum((r["verdicts"].get("n_repairs") or 0) for r in records.values())
    withheld = sum(r["pool"].get("n_withheld_for_context", 0) for r in records.values())
    verified = [r["claims"].get("quote_verified_rate") for r in records.values()
                if r["claims"].get("quote_verified_rate") is not None]

    print(f"\n[novelty gate · {arm}] {len(records)} papers ingested from "
          f"{config.get('model_id')}")
    if skipped:
        print(f"  {len(skipped)} skipped — no parseable adjudication: {', '.join(skipped)}")
    if no_pool:
        print(f"  {len(no_pool)} skipped — no local candidate pool: {', '.join(no_pool)}")
    print(f"  judge repairs: {repairs} (all move away from `supported`)")
    print(f"  {withheld} candidates withheld from this judge for context, corpus-wide — "
          f"it saw a thinner pool than the API judge")
    if verified:
        print(f"  claim quotes found verbatim in the paper: "
              f"{sum(verified) / len(verified):.0%}")

    _print_comparison(comparison)

    print(f"\n  → {gate_dir(arm)}")
    print(f"  → {matrix_dir(arm)}")
    print(f"\nNext: python -m experiments.p01_e2_novelty_gate.run --check-only "
          f"--gate-dir gate-{arm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
