"""Run the system over a corpus: claims → retrieve → adjudicate → graph.

    python -m novelty_rag.system.run --dry-run                 # 0 calls, prices the run
    python -m novelty_rag.system.run --split dev --papers-dir review_pipeline/data/samples

**What the system is allowed to know** is exactly ``goldset/public.json`` — stem, title, whether
markdown exists, split — plus the paper's own markdown. It never opens a gold record, and the
harness passes an ``on_prompt`` hook that scans every prompt before it is sent. The system does
not construct that firewall and could not disable it if it tried: it only calls what it is given.

**Where the money goes**, per paper, with a cold cache:

===============  =======  ===================================================================
stage            calls    invalidated by
===============  =======  ===================================================================
claims             1      the claims prompt, ``judge.max_claims``, ``judge.require_quote``
queries            0–4    ``policy.query_subhash`` — enablement and query counts
paper search       0      never; write-once, because a drifting index makes the loop noise
adjudicate         1      the judge sub-hash, or any change to the pool actually shown
===============  =======  ===================================================================

Fusion weights, ``fusion.k`` and ``final_cap`` invalidate **nothing**. Retune those and the
iteration re-fuses cached channel output at zero cost — which is what makes 40 iterations
affordable instead of five.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path
from typing import Any, Callable

from novelty_rag import GOLDSET_DIR, PROMPT_VERSIONS
from novelty_rag.core import envelope as E
from novelty_rag.core import llm
from novelty_rag.core import s2 as s2mod
from novelty_rag.core import search as search_mod
from novelty_rag.core.cache import ImmutableStore, cached_call, stage_path
from novelty_rag.core.corpus import Corpus, Paper, add_corpus_args, load_corpus
from novelty_rag.core.envelope import short_hash
from novelty_rag.system import adjudicate as adj
from novelty_rag.system import claims as claims_mod
from novelty_rag.system import graph as graph_mod
from novelty_rag.system import policy as policy_mod
from novelty_rag.system import retrieve as retrieve_mod

PREFIX = "sys"


def public_papers(path: Path | None = None) -> list[dict]:
    """The projection the system may read. Absent file → empty, never a peek at the records."""
    target = path or (GOLDSET_DIR / "public.json")
    if not target.exists():
        return []
    payload = json.loads(target.read_text(encoding="utf-8"))
    return list(payload.get("papers") or [])


def run_paper(paper: Paper, policy, *, vendor, service=None,
              searches: ImmutableStore | None = None, ledger: llm.CallLedger | None = None,
              on_prompt: Callable[[str, str, str], Any] | None = None,
              force: bool = False) -> dict:
    """One paper, end to end. Returns the graph plus the artifacts behind it."""
    from review_pipeline.modules.literature import references as refs
    from review_pipeline.modules.sections import extract_sections
    from review_pipeline.modules.shared import cutoff as cutoff_mod

    paper_md = paper.markdown()
    structure = extract_sections(paper_md)
    cutoff = cutoff_mod.resolve_cutoff(
        reference_arxiv_ids=refs.extract_reference_arxiv_ids(structure),
        venue="ICLR",
    )

    judge = policy.judge
    claims_key = short_hash({"max_claims": judge.get("max_claims", 3),
                             "require_quote": judge.get("require_quote", True)}, length=8)
    claims = cached_call(
        stage_path("claims", paper.stem, version=PROMPT_VERSIONS.get("claims", "claims.v1"),
                   subhash=claims_key),
        lambda: claims_mod.extract(
            paper, vendor,
            max_claims=int(judge.get("max_claims", 3)),
            require_quote=bool(judge.get("require_quote", True)),
            ledger=ledger, on_prompt=on_prompt,
        ),
        force=force,
    )

    # Deliberately uncached: every external fact it reads is already write-once, so re-running it
    # costs no API calls — and keeping it live is what makes "retune fusion for free" a property
    # of the code rather than a claim in a docstring.
    retrieval = retrieve_mod.retrieve(
        paper, claims.get("claims") or [], policy,
        vendor=vendor, service=service, searches=searches, cutoff=cutoff,
        ledger=ledger, on_prompt=on_prompt, force=force,
    )

    pool_key = short_hash({
        "judge": policy.judge_subhash,
        "pool": [c["canonical_key"] for c in retrieval["ranked"]],
        "claims": [c["claim_id"] + c.get("core_mechanism", "") for c in claims.get("claims") or []],
    }, length=10)
    verdicts = cached_call(
        stage_path("verdicts", paper.stem, subhash=pool_key),
        lambda: adj.adjudicate(paper, claims, retrieval["ranked"], policy, vendor,
                               cutoff=cutoff, ledger=ledger, on_prompt=on_prompt),
        force=force,
    )

    graph = graph_mod.build(paper, claims, retrieval, verdicts, policy=policy)
    return {
        "stem": paper.stem,
        "graph": graph,
        "claims": claims,
        "retrieval": retrieval,
        "verdicts": verdicts,
        "result": graph_mod.result_for_metrics(graph, retrieval),
    }


def run_corpus(corpus: Corpus, policy, *, vendor, workers: int = 4,
               on_prompt=None, force: bool = False, service=None,
               ledger: llm.CallLedger | None = None) -> dict[str, dict]:
    """Every paper, in parallel. A paper that raises is recorded, never fatal.

    One ``SearchService`` for the whole corpus, deliberately: the backend is chosen once and held
    constant, so two papers in the same run cannot be scored against pools from different search
    indexes.
    """
    service = service or search_mod.SearchService()
    searches = ImmutableStore("search", shard=True)
    out: dict[str, dict] = {}

    def one(paper: Paper) -> tuple[str, dict]:
        try:
            return paper.stem, run_paper(
                paper, policy, vendor=vendor, service=service, searches=searches,
                ledger=ledger, on_prompt=on_prompt, force=force,
            )
        except Exception as exc:  # noqa: BLE001
            return paper.stem, {"stem": paper.stem, "error": f"{type(exc).__name__}: {exc}"}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for stem, payload in pool.map(one, corpus.papers):
            out[stem] = payload
            if "error" in payload:
                print(f"  ! {stem}: {payload['error']}", file=sys.stderr)
    return out


def results_for_metrics(runs: dict[str, dict]) -> dict[str, dict]:
    """Just the projection ``bench.metrics`` reads. Failed papers are absent, not empty.

    Absent rather than empty matters: an empty result would score as a paper that retrieved
    nothing, which is a real and much worse outcome than a paper that crashed.
    """
    return {stem: r["result"] for stem, r in runs.items() if "result" in r}


#: LLM calls each channel costs per paper. ``title`` and ``method_terms`` write their queries
#: deterministically and cost nothing; ``per_claim`` costs one call *per claim*, which is what
#: makes it the expensive channel and the reason its value has to be measured rather than assumed.
_CHANNEL_CALLS: dict[str, str] = {
    "title": "free", "method_terms": "free",
    "abstract": "one", "hyde": "one", "per_claim": "per_claim",
}


def estimate_calls(policy) -> dict[str, int]:
    """Exact per-paper call counts on a cold cache. ``--dry-run`` prices against these."""
    max_claims = int(policy.judge.get("max_claims", 3))
    per_channel = 0
    for channel in policy.enabled_channels:
        cost = _CHANNEL_CALLS.get(channel.name, "one")   # an unknown channel: assume one call
        if cost == "one":
            per_channel += 1
        elif cost == "per_claim":
            per_channel += max_claims
    return {"claims": 1, "queries": per_channel, "adjudicate": 1}


# ── CLI ───────────────────────────────────────────────────────────────────────────

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m novelty_rag.system.run",
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_corpus_args(parser)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev",
                        help="which half of the admitted papers to run (default dev)")
    parser.add_argument("--policy", type=Path, default=None)
    parser.add_argument("--vendor", default=None)
    parser.add_argument("--search-backend", choices=list(search_mod.BACKENDS), default="auto",
                        help="auto = Tavily when TAVILY_API_KEY is set, else Semantic Scholar")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate the policy, price the run, make no calls")
    return parser.parse_args(argv)


def select(args, policy) -> Corpus:
    """The corpus, restricted to admitted papers in the requested split."""
    allowed = public_papers()
    if allowed:
        wanted = [p["stem"] for p in allowed
                  if args.split == "all" or p.get("split") == args.split]
        if args.ids:
            wanted = [s for s in wanted if s in set(args.ids)]
    else:
        wanted = list(args.ids or [])
        if not wanted:
            raise SystemExit(
                "no goldset/public.json and no --ids: run `python -m novelty_rag.bench.run "
                "build` first, or name the papers explicitly"
            )
    return load_corpus(metadata_path=args.metadata, papers_dir=args.papers_dir,
                       ids=wanted, limit=args.limit, require_markdown=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    policy = policy_mod.load(args.policy)
    corpus = select(args, policy)

    if args.dry_run:
        n = len(corpus.papers)
        calls = estimate_calls(policy)
        print(f"policy   {policy.policy_hash}  {[c.name for c in policy.enabled_channels]}")
        print(f"papers   {n} ({args.split})")
        for stage, per_paper in sorted(calls.items()):
            print(f"  {stage:<14} {per_paper:>2} / paper   {per_paper * n:>4} total")
        print(f"calls    {sum(calls.values()) * n} on a cold cache")
        print("cached   S2 search is write-once; a warm cache issues 0 S2 requests, and "
              "retuning fusion or final_cap re-spends nothing at all")
        return 0

    vendor = llm.vendor_for("claims", vendor=args.vendor)
    manifest = E.RunManifest.create(
        PREFIX, corpus=corpus.describe(), policy=policy.to_dict(),
        policy_hash=policy.policy_hash, policy_subhashes=policy.subhashes(),
        params={"split": args.split}, vendors={"system": args.vendor or "$LLM_*"},
        run_id=args.run_id,
    )
    print(f"[{PREFIX}] run {manifest.run_id} → {manifest.path}")

    service = search_mod.SearchService(prefer=args.search_backend)
    print(f"[{PREFIX}] search backend {service.backend.name} ({service.reason})")
    runs = run_corpus(corpus, policy, vendor=vendor, workers=args.workers, force=args.force,
                      service=service)
    graphs = [r["graph"] for r in runs.values() if "graph" in r]
    graph_mod.write_all(graphs, manifest.path / "graphs")
    for stem, payload in runs.items():
        manifest.set_paper(stem, {
            "error": payload.get("error"),
            "n_claims": (payload.get("claims") or {}).get("n_claims"),
            "n_ranked": len((payload.get("retrieval") or {}).get("ranked") or []),
            "verdicts": (payload.get("graph") or {}).get("verdict_summary"),
        }, flush=False)
    manifest.finish({"n_papers": len(runs), "calls": llm.LEDGER.to_dict(),
                     "search": service.describe()})

    E.write_json_atomic(manifest.path / "results.json", results_for_metrics(runs))
    print(f"  graphs   {manifest.path / 'graphs'}")
    print(f"  results  {manifest.path / 'results.json'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
