"""Run the novelty gate, then check every arm's originality score against it.

    python -m experiments.p01_e2_novelty_gate.run --dry-run
    python -m experiments.p01_e2_novelty_gate.run --limit 2      # inspect before spending
    python -m experiments.p01_e2_novelty_gate.run
    python -m experiments.p01_e2_novelty_gate.run --check-only   # 0 API calls

The gate itself costs 2 LLM calls per paper and is **arm-independent**, so it is paid once
and every arm — including arms added later — is checked against it for free. Building the
candidate pool makes arXiv metadata requests but no LLM calls, and is cached on disk.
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
from experiments.common.corpus import Corpus, PaperRecord, add_corpus_args, corpus_from_args
from experiments.common.mdfmt import fmt_estimate, generated_banner, join_sections, md_table
from experiments.common.stats import power_note
from experiments.p01_e2_novelty_gate import EXPERIMENT, PROMPT_VERSIONS
from experiments.p01_e2_novelty_gate import check as C
from experiments.p01_e2_novelty_gate import evidence as EV
from experiments.p01_e2_novelty_gate import gate as G
from experiments.registry import all_arms, arm_by_id

GATE_DIR = RESULTS_ROOT / EXPERIMENT / "gate"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_corpus_args(parser)
    parser.add_argument("--arms", nargs="+", default=None,
                        help="Arm ids to check (default: every arm with dimension scores).")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--force", action="store_true", help="Re-run the gate for every paper.")
    parser.add_argument("--rebuild-pool", action="store_true",
                        help="Re-resolve candidate prior work (arXiv requests, no LLM calls).")
    parser.add_argument("--check-only", action="store_true",
                        help="Skip the gate; check arms against whatever is already cached.")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def gate_path(stem: str) -> Path:
    return GATE_DIR / f"{stem}.json"


def run_gate_for(paper: PaperRecord, vendor, *, force: bool, rebuild_pool: bool) -> dict:
    """Claims + adjudication for one paper, cached and prompt-version aware."""
    path = gate_path(paper.stem)
    if path.exists() and not force:
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            versions = cached.get("prompt_versions") or {}
            if versions == PROMPT_VERSIONS:
                return cached
            print(f"  [{paper.stem}] prompt version changed — recomputing")
        except (json.JSONDecodeError, OSError):
            pass

    pool = EV.load_or_build(paper, force=rebuild_pool)
    claims = G.extract_claims(paper, vendor)
    verdicts = G.adjudicate(paper, claims, pool, vendor)
    summary = G.support(claims, verdicts)
    summary["n_candidates"] = pool.get("n_kept", 0)

    payload = {
        "stem": paper.stem,
        "title": paper.title,
        "pool": {k: pool.get(k) for k in
                 ("n_total", "n_kept", "n_cited", "n_retrieved", "truncated")},
        "claims": claims,
        "verdicts": verdicts,
        "support": summary,
        "prompt_versions": dict(PROMPT_VERSIONS),
    }
    E.write_json_atomic(path, payload)
    return payload


def run_gate(corpus: Corpus, vendor, *, workers: int, force: bool,
             rebuild_pool: bool) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool_exec:
        futures = {pool_exec.submit(run_gate_for, p, vendor, force=force,
                                    rebuild_pool=rebuild_pool): p for p in corpus}
        for future in concurrent.futures.as_completed(futures):
            paper = futures[future]
            try:
                payload = future.result()
            except Exception as exc:  # noqa: BLE001
                print(f"  [{paper.stem}] gate failed: {type(exc).__name__}: {exc}")
                continue
            out[paper.stem] = payload
            sup = payload["support"]
            value = sup.get("novelty_support")
            print(f"  [{paper.stem}] {sup['n_claims']} claims, "
                  f"{payload['pool']['n_kept']} candidates → support "
                  f"{'n/a' if value is None else f'{value:.2f}'} "
                  f"({sup['counts'].get('anticipated', 0)} anticipated)")
    return out


def load_gate(corpus: Corpus) -> dict[str, dict]:
    out = {}
    for paper in corpus:
        path = gate_path(paper.stem)
        if not path.exists():
            continue
        try:
            out[paper.stem] = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
    return out


def support_by_stem(gate: dict[str, dict]) -> dict[str, float | None]:
    return {stem: (payload.get("support") or {}).get("novelty_support")
            for stem, payload in gate.items()}


def human_originality(corpus: Corpus) -> dict[str, dict[str, int]]:
    out = {}
    for paper in corpus:
        flat = DS.flatten(paper.human_dims or {})
        if flat:
            out[paper.stem] = flat
    return out


def render_report(gate: dict[str, dict], checks: dict[str, dict], gaps: dict[str, dict],
                  corpus: Corpus, run_id: str) -> str:
    supports = [v for v in support_by_stem(gate).values() if v is not None]
    n_anticipated = sum((p.get("support") or {}).get("counts", {}).get("anticipated", 0)
                        for p in gate.values())
    n_claims = sum((p.get("support") or {}).get("n_claims", 0) for p in gate.values())
    thin = [s for s, p in gate.items()
            if (p.get("verdicts") or {}).get("pool_adequacy") in ("thin", "unusable")]
    repairs = sum((p.get("verdicts") or {}).get("n_repairs", 0) for p in gate.values())
    verified = [r for r in ((p.get("claims") or {}).get("quote_verified_rate")
                            for p in gate.values()) if r is not None]
    verified_rate = (sum(verified) / len(verified)) if verified else None

    gate_rows = []
    for stem in sorted(gate, key=lambda s: (support_by_stem(gate).get(s) is None,
                                            support_by_stem(gate).get(s) or 0)):
        payload = gate[stem]
        sup = payload.get("support") or {}
        counts = sup.get("counts", {})
        value = sup.get("novelty_support")
        gate_rows.append([
            stem, sup.get("n_claims", 0), payload.get("pool", {}).get("n_kept", 0),
            counts.get("novel", 0), counts.get("narrowed", 0), counts.get("anticipated", 0),
            "n/a" if value is None else f"{value:.2f}",
            (payload.get("verdicts") or {}).get("pool_adequacy") or "—",
        ])
    gate_table = md_table(
        ["paper", "claims", "candidates", "novel", "narrowed", "anticipated",
         "support", "pool"], gate_rows,
        align=["l", "r", "r", "r", "r", "r", "r", "l"])

    check_rows = []
    for arm_id, result in checks.items():
        arm = arm_by_id(arm_id)
        check_rows.append([
            (arm.label if arm else arm_id), result["n"],
            fmt_estimate(result["mean_originality"], digits=2),
            fmt_estimate(result["correlation"]),
            fmt_estimate(result["overcredit_rate"], pct=True),
            fmt_estimate(result["undercredit_rate"], pct=True),
        ])
    check_table = md_table(
        ["scorer", "n", "mean originality", "r(originality, support)",
         "over-credit rate", "under-credit rate"], check_rows,
        align=["l", "r", "r", "r", "r", "r"])

    named_rows = []
    for arm_id, result in checks.items():
        for stem in result["overcredit_papers"]:
            named_rows.append([arm_id, stem, "over-credit",
                               f"{(support_by_stem(gate).get(stem) or 0):.2f}"])
        for stem in result["undercredit_papers"]:
            named_rows.append([arm_id, stem, "under-credit",
                               f"{(support_by_stem(gate).get(stem) or 0):.2f}"])
    named = (md_table(["scorer", "paper", "direction", "novelty support"], named_rows)
             if named_rows else "_(no paper crossed either threshold)_")

    gap_rows = []
    for arm_id, gap in gaps.items():
        if not gap:
            continue
        gap_rows.append([
            arm_id, gap["n"],
            fmt_estimate(gap["r_ai_evidence"]),
            fmt_estimate(gap["r_human_evidence"]),
            f"{gap['delta_r']:+.3f}",
            f"{gap['steiger'].get('p'):.3f}" if gap["steiger"].get("p") is not None else "—",
        ])
    gap_table = (md_table(["arm", "n", "r(arm, evidence)", "r(human, evidence)", "Δr",
                           "Steiger p"], gap_rows)
                 if gap_rows else "_(not computable — no human originality scores)_")

    mean_support = (sum(supports) / len(supports)) if supports else None
    n_unchallenged = sum(1 for v in supports if v >= 1.0)
    retrieved = sum((p.get("pool") or {}).get("n_retrieved", 0) for p in gate.values())
    # A check that assigns nearly every paper the same value cannot rank anything, however
    # sound each individual verdict is. Stated up front rather than left for a reader to
    # infer from a correlation near zero.
    discrimination = (
        f"**The check does not discriminate on this corpus.** "
        f"{n_unchallenged} of {len(supports)} papers scored the maximum support — not one "
        f"of their novelty claims was anticipated by anything in their pool — so there is "
        f"almost no variance for an originality score to track, and every correlation below "
        f"is near zero for that reason rather than because the scores are unrelated to "
        f"novelty. The cause is the pool: it drew "
        f"{retrieved} retrieved candidates across the whole corpus, so it is built almost "
        f"entirely from each paper's own citations, and a paper's citations are the prior "
        f"work its authors already positioned against. Running the corpus with Module 3 "
        f"retrieval enabled is the fix, and it needs no change here — `evidence.py` merges "
        f"cached `ranked_papers` automatically. Until then the individual `anticipated` "
        f"verdicts are the usable output and the rates are not."
    ) if supports and n_unchallenged / len(supports) > 0.5 else ""

    return join_sections([p for p in [
        generated_banner("experiments.p01_e2_novelty_gate.run"),
        f"# Novelty gate — run `{run_id}`",
        "Prior work **p01** (Weng et al., *DeepReviewer 2.0*, arXiv:2604.09590), use case "
        "**2.2**. Their matched-setting novelty gate, rebuilt as a check on our `originality` "
        "dimension: each novelty claim the paper makes about itself is put next to concrete "
        "prior work and labelled `novel`, `narrowed`, or `anticipated`. "
        "`novelty_support = (novel + ½·narrowed) / judged`.",
        "## What the gate found",
        f"- **{n_claims} novelty claims** across {len(gate)} papers; **{n_anticipated}** were "
        f"anticipated by work the paper itself cites.\n"
        f"- Mean novelty support: "
        f"**{'n/a' if mean_support is None else f'{mean_support:.2f}'}**.\n"
        f"- Judge repairs: **{repairs}** (hallucinated candidate ids, missing or duplicate "
        f"verdicts — all repaired in the paper's favour).\n"
        f"- Claim quotes found verbatim in the paper: "
        f"**{'n/a' if verified_rate is None else f'{verified_rate:.0%}'}** — protocol "
        f"health, not a result. A falling rate means the extractor is paraphrasing the "
        f"authors rather than transcribing them.\n"
        f"- Papers where the judge called the candidate pool thin or unusable: "
        f"**{len(thin)}**"
        + (f" ({', '.join(sorted(thin))})" if thin else "") + ".",
        discrimination,
        gate_table,
        "## Does the originality score track the evidence?",
        check_table,
        "_Over-credit: originality ≥ 8 on a paper whose claims mostly did not survive "
        f"(support ≤ {C.OVERCREDIT_SUPPORT}). Under-credit: originality ≤ 4 where they all "
        f"did (support ≥ {C.UNDERCREDIT_SUPPORT}). Note that while support stays this high, "
        "the over-credit column is empty **by construction** — no paper reaches the low-"
        "support side of the threshold — so a zero there is not evidence that no arm "
        "over-credits novelty. Only the under-credit column carries information right now._",
        "### Named failures",
        "_These are the deliverable. A correlation at n=22 cannot resolve much; a list of "
        "specific papers where a score and its evidence disagree can be read and adjudicated "
        "by a human._",
        named,
        "### Against the human control",
        "_Real reviewers scored the same papers on the same dimension. If their originality "
        "tracks the evidence and ours does not, the difference is about our scorer rather "
        "than about the gate._",
        gap_table,
        "## Caveats",
        "- **The candidate pool is built from the paper's own citations** (widened with "
        "Module 3's retrieved neighbours where a cached run exists — usually absent, since "
        "the corpus was generated with related work off). A paper does not cite the work "
        "that scoops it, so `anticipated` is a lower bound and `novel` means 'not "
        "anticipated by work this paper knows about'.",
        "- No 1-10 verified score is manufactured from the evidence. Mapping a support "
        "fraction onto the rubric's scale would make the mapping, not the evidence, do the "
        "work.",
        "- Claim extraction is a model reading the paper's own framing. Quotes are verified "
        "verbatim against the markdown; the rate is recorded per paper.",
        f"- **Statistical power** — {power_note(len(corpus))}",
    ] if p])


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    corpus = corpus_from_args(args)
    if not len(corpus):
        print("No papers matched the corpus filters.", file=sys.stderr)
        return 1

    if args.dry_run:
        cached = len(load_gate(corpus))
        todo = len(corpus) - (0 if args.force else cached)
        print(f"[p01/2.2 novelty gate] {len(corpus)} papers, {cached} already gated")
        print(f"  {todo} papers × 2 calls = {todo * 2} LLM calls "
              f"(claims + adjudication), arm-independent")
        print("  plus arXiv metadata requests for the candidate pool (no LLM cost)")
        return 0

    if args.check_only:
        gate = load_gate(corpus)
        if not gate:
            print("Nothing cached — run without --check-only first.", file=sys.stderr)
            return 1
    else:
        from review_pipeline.infra.clients import PipelineClients
        vendor = PipelineClients.build().vendor("review")
        print(f"\n[p01/2.2 novelty gate] {len(corpus)} papers · {vendor.describe()}")
        run_gate(corpus, vendor, workers=args.workers, force=args.force,
                 rebuild_pool=args.rebuild_pool)
        gate = load_gate(corpus)

    support = support_by_stem(gate)
    stems = sorted(gate)

    arm_ids = list(args.arms) if args.arms else [a.arm_id for a in all_arms() if a.available]
    human = human_originality(corpus)
    checks: dict[str, dict] = {}
    gaps: dict[str, dict] = {}
    for arm_id in arm_ids:
        scores = human if arm_id == "human_holdout" else DS.find(arm_id)
        if not scores:
            continue
        result = C.check_arm(arm_id, scores, support, stems,
                             n_boot=args.bootstrap, seed=args.seed)
        if result["n"] == 0:
            continue
        checks[arm_id] = result
        if arm_id != "human_holdout" and human:
            gaps[arm_id] = C.gap_vs_human(scores, human, support, stems)
    if human:
        checks["human_committee"] = C.check_arm("human_committee", human, support, stems,
                                                n_boot=args.bootstrap, seed=args.seed)

    run_id = args.run_id or E.new_run_id(EXPERIMENT, "gate", {"arms": sorted(arm_ids)})
    run_path = E.run_dir(EXPERIMENT, run_id)
    env = E.RunEnvelope.create(EXPERIMENT, arm="+".join(sorted(checks)),
                               corpus=corpus.describe(),
                               params={"arms": sorted(arm_ids),
                                       "prompt_versions": dict(PROMPT_VERSIONS),
                                       "overcredit": [C.OVERCREDIT_SCORE, C.OVERCREDIT_SUPPORT],
                                       "undercredit": [C.UNDERCREDIT_SCORE,
                                                       C.UNDERCREDIT_SUPPORT]},
                               run_id=run_id)
    for stem in corpus.stems:
        payload = gate.get(stem) or {}
        env.papers[stem] = {"support": payload.get("support"), "pool": payload.get("pool")}
    env.finish({"gate": {"n_papers": len(gate)}, "checks": checks, "gaps": gaps})
    E.write_text_atomic(run_path / "report.md",
                        render_report(gate, checks, gaps, corpus, run_id))

    print(f"\n[p01/2.2 novelty gate] {len(gate)} papers gated")
    for arm_id, result in checks.items():
        print(f"  {arm_id:<26} r(originality, support) {fmt_estimate(result['correlation'])}"
              f"  over-credit {len(result['overcredit_papers'])}")
    print(f"  → {run_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
