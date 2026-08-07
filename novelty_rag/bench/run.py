"""Build the oracle. ``python -m novelty_rag.bench.run build --dry-run`` costs nothing.

    python -m novelty_rag.bench.run build --dry-run                     # 0 calls, prints the plan
    python -m novelty_rag.bench.run build --papers-dir review_pipeline/data/samples
    python -m novelty_rag.bench.run build --ids 505 532 546 558 585
    python -m novelty_rag.bench.run report                              # 0 calls, re-renders

**One LLM call per paper**, for mining, cached by ``(stem, mine.v1)``. Everything after it —
labelling, the citation split, temporal gating, admissibility — is deterministic and free, so
re-running after a rule change costs nothing. Resolution issues Semantic Scholar requests, also
cached, and write-once: the oracle must not drift under the loop.

Mining does **not** require paper markdown, so all 300 papers are minable today. Admission does,
because a target cannot be shown to be absent from a paper we cannot read — so a paper mined
without markdown is stored, dropped with ``drop_reason: no_markdown``, and becomes admissible
the moment its ``.md`` lands, with no call re-spent.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import sys
from pathlib import Path

from novelty_rag import GOLDSET_DIR
from novelty_rag.bench import GOLD_VERSION, MINE_VERSION
from novelty_rag.bench import goldset as gs
from novelty_rag.bench import mine as mine_mod
from novelty_rag.bench import report as rep
from novelty_rag.bench import resolve as res_mod
from novelty_rag.core import envelope as E
from novelty_rag.core import llm
from novelty_rag.core.cache import STATS as CACHE_STATS
from novelty_rag.core.cache import load_cached, stage_path, versioned_call
from novelty_rag.core.corpus import Corpus, add_corpus_args, corpus_from_args

PREFIX = "gold"


def _mine_path(stem: str) -> Path:
    return stage_path("mine", stem, version=MINE_VERSION)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m novelty_rag.bench.run",
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="mine, resolve and assemble the gold set")
    add_corpus_args(build)
    build.add_argument("--vendor", default=None,
                       help="pin the mining vendor (default: v0's LLM_<STAGE>_* routing)")
    build.add_argument("--workers", type=int, default=4,
                       help="papers mined in parallel (default 4)")
    build.add_argument("--force", action="store_true", help="re-mine even when cached")
    build.add_argument("--run-id", default=None)
    build.add_argument("--dry-run", action="store_true",
                       help="print the plan and the exact call count; make no calls")

    report = sub.add_parser("report", help="re-render from the stored gold set (0 calls)")
    report.add_argument("--run-id", default=None)

    return parser.parse_args(argv)


def _mine_all(corpus: Corpus, vendor, *, workers: int, force: bool) -> dict[str, dict]:
    """Mine every paper, in parallel, through the version-checked cache."""
    out: dict[str, dict] = {}

    def one(paper):
        return paper.stem, versioned_call(
            _mine_path(paper.stem),
            lambda: mine_mod.mine_paper(paper, vendor),
            version=MINE_VERSION,
            version_key="mine_version",
            force=force,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(one, p) for p in corpus.papers]
        for future in concurrent.futures.as_completed(futures):
            try:
                stem, record = future.result()
            except Exception as exc:  # noqa: BLE001 - one bad paper must not lose the corpus
                print(f"  ! mining failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            out[stem] = record
    return out


def do_build(args) -> int:
    corpus = corpus_from_args(args)
    if not corpus.papers:
        print("no papers matched the corpus filters", file=sys.stderr)
        return 1

    cached = [p.stem for p in corpus.papers if load_cached(_mine_path(p.stem)) is not None]
    todo = [p.stem for p in corpus.papers if p.stem not in set(cached)]

    if args.dry_run:
        print(rep.dry_run_plan(len(corpus.papers), todo, cached))
        return 0

    manifest = E.RunManifest.create(
        PREFIX,
        corpus=corpus.describe(),
        params={"gold_version": GOLD_VERSION, "mine_version": MINE_VERSION,
                "workers": args.workers, "force": args.force},
        vendors={"mine": args.vendor or "$LLM_REVIEW_*"},
        run_id=args.run_id,
    )
    print(f"[{PREFIX}] run {manifest.run_id} → {manifest.path}")
    print(f"[{PREFIX}] {len(corpus.papers)} papers, {len(todo)} to mine "
          f"({len(cached)} cached)")

    vendor = llm.vendor_for("mine", vendor=args.vendor) if todo or args.force else None
    mined = _mine_all(corpus, vendor, workers=args.workers, force=args.force)

    resolver = res_mod.Resolver()
    records: dict[str, dict] = {}
    for paper in corpus.papers:
        record = mined.get(paper.stem)
        if record is None:
            continue
        records[paper.stem] = gs.build_record(paper, record, resolver)
        gs.write_record(records[paper.stem])
        manifest.set_paper(paper.stem, {
            "stratum": records[paper.stem]["stratum"],
            "admitted": records[paper.stem]["admissibility"]["admitted"],
            "n_scoop": records[paper.stem]["admissibility"]["n_scoop_targets"],
            "drop_reason": records[paper.stem]["admissibility"]["drop_reason"],
        }, flush=False)
    manifest.flush()

    summary = gs.summarize(records)
    all_resolutions = [t["resolution"] for r in records.values() for t in r["targets"]
                       if t["role"] == "retrieval_target"]
    summary["resolution"] = res_mod.summarize(all_resolutions)
    summary["resolver"] = resolver.stats()
    summary["calls"] = llm.LEDGER.to_dict()
    summary["cache"] = CACHE_STATS.to_dict()
    manifest.finish(summary)

    gs.write_public(records)
    gs.write_audit(records, {"resolution": summary["resolution"]})
    E.write_text_atomic(
        manifest.path / "report.md",
        rep.goldset_report(summary, records, manifest.config),
    )

    _print_summary(summary, manifest.path)
    return 0


def do_report(args) -> int:
    records = gs.load_records()
    if not records:
        print(f"no gold records under {GOLDSET_DIR}; run `build` first", file=sys.stderr)
        return 1
    summary = gs.summarize(records)
    path = E.resolve_run(args.run_id) if args.run_id or _has_runs() else None
    config = E.RunManifest.load(path).config if path else {"run_id": "(no run)"}
    text = rep.goldset_report(summary, records, config)
    if path:
        E.write_text_atomic(path / "report.md", text)
        print(f"wrote {path / 'report.md'}")
    else:
        print(text)
    return 0


def _has_runs() -> bool:
    from novelty_rag.core import RUNS_DIR

    return RUNS_DIR.is_dir() and any(d.is_dir() for d in RUNS_DIR.glob("*"))


def _print_summary(summary: dict, path: Path) -> None:
    res = summary["resolution"]
    print(f"\n  papers mined      {summary['n_papers']}")
    print(f"  admitted          {summary['n_admitted']}  "
          f"(dropped {summary['n_dropped']})")
    print(f"  retrieval targets {summary['n_retrieval_targets']}")
    print(f"  scoop targets     {summary['n_scoop_targets']}  ← the headline denominator")
    print(f"  names resolved    {res['n_resolved']}/{res['n_targets']}"
          + (f"  ({100 * res['resolution_rate']:.0f}%)" if res["resolution_rate"] else ""))
    if not summary["n_scoop_targets"]:
        print("\n  ! no scoop targets: the headline metric has an empty denominator.")
        print("    Check goldset/audit.json — most likely every name went unresolved "
              "(no SEMANTIC_SCHOLAR_API_KEY?) or no paper has markdown.")
    print(f"\n  report            {path / 'report.md'}")
    print(f"  audit             {gs.AUDIT_PATH}")


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "build":
        return do_build(args)
    if args.command == "report":
        return do_report(args)
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
