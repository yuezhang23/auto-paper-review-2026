"""The driver. Propose → apply → measure → keep or revert → log a row and a scorecard.

    python -m novelty_rag.loop.run --dry-run                    # 0 calls, prices the loop
    python -m novelty_rag.loop.run --iterations 3 --limit 5 --papers-dir <dir>
    python -m novelty_rag.loop.run --iterations 40 --proposer agent --max-calls 900

Iteration 1 always measures the **incumbent unchanged**, so every later paired delta has a
baseline that was produced by this same code on this same corpus. Comparing against a number
from another run is how a loop convinces itself it improved something it never measured.

The accept rule is one line and it is the whole design:

    keep iff bootstrap_paired_delta(candidate, incumbent).ci_low > 0

Not ``value > incumbent``. At n≈30 a positive point estimate is very often noise, and a loop that
accepts on point estimates hill-climbs the noise — forty iterations later it has a policy that is
worse than where it started and a ledger that says otherwise.

**The test split is never touched.** ``--split test`` exists for the single final measurement and
refuses to run more than one iteration.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from novelty_rag.bench import HEADLINE_METRIC
from novelty_rag.bench import FROZEN, firewall, goldset, metrics
from novelty_rag.core import envelope as E
from novelty_rag.core import llm
from novelty_rag.core import search as search_mod
from novelty_rag.core.corpus import add_corpus_args, load_corpus
from novelty_rag.loop import STAGNATION_PATIENCE
from novelty_rag.loop import ledger as ledger_mod
from novelty_rag.loop import propose as propose_mod
from novelty_rag.loop import scorecard as scorecard_mod
from novelty_rag.system import policy as policy_mod
from novelty_rag.system import run as system_run

PREFIX = "loop"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m novelty_rag.loop.run",
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_corpus_args(parser)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--proposer", choices=["sweep", "agent"], default="sweep",
                        help="sweep = a fixed deterministic edit list, free; agent = ask a model")
    parser.add_argument("--policy", type=Path, default=None)
    parser.add_argument("--vendor", default=None)
    parser.add_argument("--search-backend", choices=list(search_mod.BACKENDS), default="auto",
                        help="auto = Tavily when TAVILY_API_KEY is set, else Semantic Scholar. "
                             "Chosen once and held for the whole loop; it is part of the search "
                             "cache key, so switching does not read the other backend's pool")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--patience", type=int, default=STAGNATION_PATIENCE,
                        help="consecutive discards before the new-channel hatch opens")
    parser.add_argument("--no-hatch", action="store_true",
                        help="never write a new channel module, however long it stagnates")
    parser.add_argument("--max-calls", type=int, default=0,
                        help="stop before an iteration that would exceed this total (0 = no cap)")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _corpus(args, records: dict[str, dict]):
    admitted = goldset.admitted(records, split=args.split)
    stems = [s for s in admitted if not args.ids or s in set(args.ids)]
    if not stems:
        raise SystemExit(
            f"no admitted papers in the {args.split!r} split"
            + (f" matching --ids {args.ids}" if args.ids else "")
            + ". Run `python -m novelty_rag.bench.run build` first."
        )
    return load_corpus(metadata_path=args.metadata, papers_dir=args.papers_dir,
                       ids=stems, limit=args.limit, require_markdown=True), admitted


def measure(corpus, policy, records, *, vendor, workers, force,
            service=None) -> tuple[dict, dict, int, float]:
    """Run the system and score it. Returns ``(summary, runs, calls_spent, seconds)``.

    ``service`` is threaded in from the driver so the search backend is chosen **once per loop**,
    not once per iteration. Two iterations on different backends would make their paired delta a
    measurement of the search index rather than of the policy.
    """
    fw = firewall.Firewall(records)
    before = llm.LEDGER.calls
    started = time.monotonic()

    runs = system_run.run_corpus(
        corpus, policy, vendor=vendor, workers=workers, force=force, service=service,
        on_prompt=lambda stem, text, where: fw.inspect(stem, text, where=where),
    )
    results = system_run.results_for_metrics(runs)

    report = fw.report()
    # Two filters, and both are load-bearing.
    #
    # The corpus filter is not cosmetic: `records` holds every admitted paper, including the
    # test split. Scoring against all of them would put papers that were never run into the dev
    # denominator — deflating recall with guaranteed misses *and* quietly measuring the held-out
    # split on every iteration, which is the one thing the split exists to prevent.
    #
    # The firewall filter withholds a contaminated paper from every denominator rather than
    # scoring it. Refusing is the only safe response: a flagged-but-included result still ends up
    # quoted in a table.
    in_corpus = set(corpus.stems)
    scoreable = {s: r for s, r in records.items() if s in in_corpus and fw.clean(s)}
    summary = metrics.summarize(scoreable, results, firewall_report=report)
    return summary, runs, llm.LEDGER.calls - before, time.monotonic() - started


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.split == "test" and args.iterations > 1:
        raise SystemExit(
            "the test split is measured once, at the end. Hill-climbing on it would make every "
            "reported number an in-sample fit. Use --split dev, or --iterations 1."
        )

    records = goldset.load_records()
    if not records:
        raise SystemExit("no gold set on disk; run `python -m novelty_rag.bench.run build` first")
    if problems := FROZEN.verify():
        raise SystemExit("the frozen benchmark has changed:\n  " + "\n  ".join(problems))

    policy = policy_mod.load(args.policy)
    corpus, admitted = _corpus(args, records)

    if args.dry_run:
        per_paper = sum(system_run.estimate_calls(policy).values())
        n = len(corpus.papers)
        print(f"policy     {policy.policy_hash}  {[c.name for c in policy.enabled_channels]}")
        print(f"papers     {n} admitted in {args.split} "
              f"({sum(r['admissibility']['n_scoop_targets'] for r in admitted.values())} "
              f"scoop targets)")
        print(f"iterations {args.iterations}, proposer {args.proposer}")
        print(f"calls      ≤ {per_paper} × {n} × {args.iterations} = "
              f"{per_paper * n * args.iterations} worst case (cold cache every iteration)")
        print("           in practice far fewer: fusion-only edits re-spend nothing, and search "
              "is write-once per backend")
        print(f"search     {args.search_backend}")
        print(f"metric     {HEADLINE_METRIC}, kept iff the paired interval clears zero")
        return 0

    manifest = E.RunManifest.create(
        PREFIX, corpus=corpus.describe(), policy=policy.to_dict(),
        policy_hash=policy.policy_hash, policy_subhashes=policy.subhashes(),
        params={"iterations": args.iterations, "split": args.split,
                "proposer": args.proposer, "patience": args.patience,
                "search_backend": args.search_backend, "frozen": FROZEN.describe()},
        vendors={"system": args.vendor or "$LLM_*"}, run_id=args.run_id,
    )
    led = ledger_mod.Ledger(manifest.path / "ledger.tsv")
    shots_dir = manifest.path / "iterations"
    print(f"[{PREFIX}] run {manifest.run_id} → {manifest.path}")
    print(f"[{PREFIX}] {len(corpus.papers)} papers ({args.split}), "
          f"{args.iterations} iterations, proposer={args.proposer}")

    vendor = llm.vendor_for("claims", vendor=args.vendor)
    service = search_mod.SearchService(prefer=args.search_backend)
    print(f"[{PREFIX}] search backend {service.backend.name} ({service.reason})")
    incumbent = policy
    incumbent_summary: dict | None = None
    shots: list[Path] = []

    for i in range(1, args.iterations + 1):
        iteration = led.next_iteration()
        stagnation = led.stagnation()

        # ── choose what to try ────────────────────────────────────────────────────
        proposal: propose_mod.Proposal | None = None
        if iteration > 1:
            proposal = _choose(args, incumbent, led, incumbent_summary, vendor, stagnation)
            if proposal is None:
                print(f"  [{iteration}] no further proposal; stopping")
                break
            if proposal.kind == "channel":
                propose_mod.land_channel(proposal)
                print(f"  [{iteration}] stagnation hatch: wrote channel "
                      f"{proposal.channel_name!r}")
            candidate = policy_mod.mutate(incumbent, proposal.changes)
        else:
            candidate = incumbent

        change = proposal.label if proposal else "(baseline)"
        print(f"  [{iteration}] {change}")

        if args.max_calls and llm.LEDGER.calls >= args.max_calls:
            led.append(ledger_mod.Row(
                iteration=iteration, status="over_budget", policy_hash=candidate.policy_hash,
                parent_hash=incumbent.policy_hash, change=change, metric=HEADLINE_METRIC,
                calls=llm.LEDGER.calls, stagnation=stagnation,
                note=f"budget {args.max_calls} reached before this iteration",
            ))
            print(f"  [{iteration}] budget reached ({llm.LEDGER.calls} calls); stopping")
            break

        # ── measure it ────────────────────────────────────────────────────────────
        try:
            summary, runs, calls, seconds = measure(
                corpus, candidate, records, vendor=vendor, workers=args.workers,
                force=args.force, service=service,
            )
        except Exception as exc:  # noqa: BLE001 - a crashed iteration is a ledger row, not the end
            led.append(ledger_mod.Row(
                iteration=iteration, status="crash", policy_hash=candidate.policy_hash,
                parent_hash=incumbent.policy_hash, change=change, metric=HEADLINE_METRIC,
                stagnation=stagnation, note=f"{type(exc).__name__}: {exc}"[:200],
            ))
            print(f"  [{iteration}] crashed: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue

        value = metrics.headline(summary)
        delta = (metrics.paired_delta(summary, incumbent_summary)
                 if incumbent_summary is not None else None)
        # The accept rule. An interval, never a point.
        keep = (iteration == 1) or (delta is not None and (delta.get("ci_low") or 0) > 0)

        row = ledger_mod.Row(
            iteration=iteration, status="keep" if keep else "discard",
            policy_hash=candidate.policy_hash, parent_hash=incumbent.policy_hash,
            change=change, metric=HEADLINE_METRIC,
            value=value.get("value"), ci_low=value.get("ci_low"), ci_high=value.get("ci_high"),
            n=value.get("n", 0),
            delta=(delta or {}).get("value"), delta_ci_low=(delta or {}).get("ci_low"),
            delta_ci_high=(delta or {}).get("ci_high"),
            edge_precision=(summary.get("edge_precision") or {}).get("value"),
            argument_recall=(summary.get("argument_recall") or {}).get("value"),
            calls=calls, seconds=seconds, stagnation=stagnation,
            note=(proposal.rationale[:160] if proposal else "baseline measurement"),
        )
        led.append(row)

        shots.append(scorecard_mod.render(
            shots_dir / f"iter_{iteration:03d}.png",
            row=row.to_dict(),
            trace=led.trace(), summary=summary, policy_hash=candidate.policy_hash,
            incumbent=(incumbent_summary or {}).get(HEADLINE_METRIC, {}).get("value")
            if incumbent_summary else None,
            stagnation=stagnation, patience=args.patience,
            note=(proposal.rationale if proposal else ""),
        ))

        fw_hits = (summary.get("firewall") or {}).get("n_quarantined_papers", 0)
        print(f"      {HEADLINE_METRIC} {value.get('value')}  "
              f"{'KEEP' if keep else 'discard'}  {calls} calls  {seconds:.0f}s"
              + (f"  ⚠ {fw_hits} quarantined" if fw_hits else ""))

        if keep:
            incumbent, incumbent_summary = candidate, summary
            # Only write when something actually changed. The baseline iteration adopts the
            # policy already on disk, and rewriting it there would reformat a hand-edited file
            # for no reason.
            if proposal is not None:
                policy_mod.dump(candidate, args.policy)
            from novelty_rag.system import graph as graph_mod
            graph_mod.write_all(
                [r["graph"] for r in runs.values() if "graph" in r], manifest.path / "graphs"
            )
            E.write_json_atomic(manifest.path / "best_summary.json", summary)

    # ── wrap up ───────────────────────────────────────────────────────────────────
    rows = led.rows()
    summary = ledger_mod.summarize(rows)
    summary["calls"] = llm.LEDGER.to_dict()
    summary["search"] = service.describe()
    summary["incumbent_policy"] = incumbent.describe()
    manifest.finish(summary)
    if sheet := scorecard_mod.contact_sheet(shots, manifest.path / "iterations.png"):
        print(f"  contact sheet {sheet}")
    E.write_text_atomic(manifest.path / "ledger.md", ledger_mod.render(rows))

    print(f"\n  iterations {summary['n_iterations']}  kept {summary['n_kept']}")
    print(f"  {HEADLINE_METRIC}: {summary['first_value']} → {summary['best_value']}")
    print(f"  calls      {summary['calls']['calls']}")
    print(f"  ledger     {led.path}")
    print(f"  graphs     {manifest.path / 'graphs'}")
    return 0


def _choose(args, incumbent, led, incumbent_summary, vendor, stagnation):
    """Pick the next proposal, escalating to the new-channel hatch when the knobs stop paying."""
    tried = led.tried()
    if stagnation >= args.patience and not args.no_hatch and args.proposer == "agent":
        if hatched := propose_mod.propose_channel(
            incumbent, led.rows(), incumbent_summary, vendor
        ):
            return hatched
        # The hatch failing is not a reason to stop; fall through and keep turning knobs.
    if args.proposer == "agent":
        return propose_mod.propose_knob(incumbent, led.rows(), incumbent_summary, vendor,
                                        tried=tried)
    return propose_mod.sweep(incumbent, tried)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
