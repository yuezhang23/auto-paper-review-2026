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
from experiments.common.mdfmt import (NOTATION_NOTE, blockquote, bullets, fmt_estimate,
                                      generated_banner, join_sections, md_table,
                                      provenance)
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


#: Rows that are not registry arms. `human_committee` is the real reviewers' aligned
#: dimension scores — the control the whole check leans on — so it needs a label a reader
#: can interpret without looking anything up.
_EXTRA_LABELS = {"human_committee": "Human committee (real reviewers, aligned)"}


def _label(arm_id: str) -> str:
    arm = arm_by_id(arm_id)
    return arm.label if arm else _EXTRA_LABELS.get(arm_id, arm_id)


def worked_example(gate: dict[str, dict]) -> str:
    """One real paper's claims and verdicts, so the reader sees the actual unit of work.

    The tables above are aggregates of this. Without a concrete instance a reader cannot tell
    whether "3 anticipated" means the judge found genuine overlap or was pattern-matching on
    titles. Picks the paper with the most `anticipated` verdicts — the most informative one —
    breaking ties by stem so the choice is deterministic and the file does not churn.
    """
    scored = [(p, (p.get("support") or {}).get("counts", {}).get("anticipated", 0))
              for p in gate.values() if p.get("claims", {}).get("claims")]
    if not scored:
        return ""
    payload = max(scored, key=lambda kv: (kv[1], kv[0]["stem"]))[0]

    claims = {c["claim_id"]: c for c in payload["claims"]["claims"]}
    rows = []
    for verdict in payload.get("verdicts", {}).get("verdicts", []):
        claim = claims.get(verdict["claim_id"])
        if not claim:
            continue
        matched = ", ".join(verdict.get("matched_ids") or []) or "—"
        rows.append([
            verdict["claim_id"],
            f"{claim['claim'][:150]}{'…' if len(claim['claim']) > 150 else ''}",
            f"{claim.get('claim_type')}/{claim.get('strength')}",
            f"**{verdict['verdict']}**",
            verdict.get("setting_match") or "—",
            matched,
        ])
    table = md_table(["id", "claim (as the paper states it)", "type/strength", "verdict",
                      "setting", "matched"], rows, align=["l", "l", "l", "l", "l", "l"])

    # The reasoning behind one adverse verdict, verbatim — the thing a sceptical reader
    # actually wants to inspect before believing the aggregate.
    adverse = next((v for v in payload.get("verdicts", {}).get("verdicts", [])
                    if v["verdict"] in ("anticipated", "narrowed") and v.get("reasoning")), None)
    detail = ""
    if adverse:
        claim = claims.get(adverse["claim_id"], {})
        detail = (f"\nThe judge's reasoning for `{adverse['claim_id']}` "
                  f"(**{adverse['verdict']}**), verbatim:\n\n"
                  + blockquote(adverse["reasoning"]))

    sup = payload.get("support") or {}
    value = sup.get("novelty_support")
    return (f"Paper `{payload['stem']}` — *{payload.get('title') or 'untitled'}*, "
            f"{sup.get('n_claims', 0)} claims against "
            f"{payload.get('pool', {}).get('n_kept', 0)} candidate works.\n\n"
            + table
            + f"\n\nSupport = ({sup.get('counts', {}).get('novel', 0)} novel + "
              f"\u00bd\u00b7{sup.get('counts', {}).get('narrowed', 0)} narrowed) / "
              f"{sup.get('n_judged', 0)} judged = "
              f"**{'n/a' if value is None else f'{value:.2f}'}**.\n"
            + detail)


def render_report(gate: dict[str, dict], checks: dict[str, dict], gaps: dict[str, dict],
                  corpus: Corpus, run_id: str, config: dict | None = None) -> str:
    supports = [v for v in support_by_stem(gate).values() if v is not None]
    n_anticipated = sum((p.get("support") or {}).get("counts", {}).get("anticipated", 0)
                        for p in gate.values())
    n_narrowed = sum((p.get("support") or {}).get("counts", {}).get("narrowed", 0)
                     for p in gate.values())
    n_claims = sum((p.get("support") or {}).get("n_claims", 0) for p in gate.values())
    thin = [s for s, p in gate.items()
            if (p.get("verdicts") or {}).get("pool_adequacy") in ("thin", "unusable")]
    repairs = sum((p.get("verdicts") or {}).get("n_repairs", 0) for p in gate.values())
    verified = [r for r in ((p.get("claims") or {}).get("quote_verified_rate")
                            for p in gate.values()) if r is not None]
    verified_rate = (sum(verified) / len(verified)) if verified else None
    n_cited = sum((p.get("pool") or {}).get("n_cited", 0) for p in gate.values())
    retrieved = sum((p.get("pool") or {}).get("n_retrieved", 0) for p in gate.values())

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
        check_rows.append([
            _label(arm_id), result["n"],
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
        label = _label(arm_id)
        for stem in result["overcredit_papers"]:
            named_rows.append([label, stem, "over-credit",
                               f"{(support_by_stem(gate).get(stem) or 0):.2f}"])
        for stem in result["undercredit_papers"]:
            named_rows.append([label, stem, "under-credit",
                               f"{(support_by_stem(gate).get(stem) or 0):.2f}"])
    named = (md_table(["scorer", "paper", "direction", "novelty support"], named_rows)
             if named_rows else "_(no paper crossed either threshold)_")

    gap_rows = []
    for arm_id, gap in gaps.items():
        if not gap:
            continue
        gap_rows.append([
            _label(arm_id), gap["n"],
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
    # A check that assigns nearly every paper the same value cannot rank anything, however
    # sound each individual verdict is. Stated up front rather than left for a reader to
    # infer from a correlation near zero.
    discrimination = (
        f"> **The check does not discriminate on this corpus — read the per-paper verdicts, "
        f"not the rates.**\n>\n"
        f"> {n_unchallenged} of {len(supports)} papers scored the maximum support: not one "
        f"of their novelty claims was anticipated by anything in their pool. With almost no "
        f"variance in the evidence, there is nothing for an originality score to track, and "
        f"every correlation below is near zero for *that* reason rather than because the "
        f"scores are unrelated to novelty.\n>\n"
        f"> The cause is the candidate pool. It drew **{retrieved} retrieved candidates** "
        f"across the whole corpus against {n_cited} cited ones, because these reviews were "
        f"generated with Module 3 retrieval switched off — so the pool is built entirely "
        f"from each paper's own citations, and a paper's citations are the prior work its "
        f"authors already positioned against. Re-running the corpus with retrieval enabled "
        f"is the fix and needs no code change: `evidence.py` merges cached `ranked_papers` "
        f"automatically."
    ) if supports and n_unchallenged / len(supports) > 0.5 else ""

    # Arms lose a paper when their dimension scores do; say which and why rather than
    # leaving a reader to wonder at an n of 21 in a 22-paper run.
    short = {arm_id: r["n"] for arm_id, r in checks.items() if r["n"] < len(corpus)}
    why = {
        "human_committee": "`human_ds.json` does not cover stem `32` "
                           "(`eval/review_scoring.py` hardcodes `meta[200:]`)",
        "coreviewer4": "stem `14` was lost to an un-retried failure in the dimension aligner",
        "deepreviewer14b_standard": "the GPU run is still held; only the 2-paper fixture has "
                                    "been ingested",
    }
    short_note = ("_Why some rows cover fewer than "
                  f"{len(corpus)} papers — a paper is dropped from a row when that scorer has "
                  "no `originality` score for it:_\n\n"
                  + bullets(f"`{a}` (n={n}) — {why.get(a, 'no score recorded')}"
                            for a, n in sorted(short.items()))) if short else ""

    return join_sections([p for p in [
        generated_banner("experiments.p01_e2_novelty_gate.run"),
        f"# Novelty gate — run `{run_id}`",
        "**The question.** Our pipeline emits an `originality` score from 1 to 10 with a "
        "rationale and nothing else behind it. Is that score backed by anything?",
        "**The method,** taken from prior work **p01** (Weng et al., *DeepReviewer 2.0*, "
        "arXiv:2604.09590) and used here as a use-case **2.2** score check. DeepReviewer's "
        "novelty gate refuses to accept \"this is novel\" until each novelty claim has been "
        "put next to concrete prior work **in a matched setting** — same task, comparable "
        "data regime and model family — and survived.",
        "## How to read this report",
        "Three steps run per paper, none of which look at any review:",
        "1. **Extract claims.** One LLM call reads the paper's abstract and introduction and "
        "transcribes the novelty claims *the authors themselves make*, each with a verbatim "
        "quote and the setting it is claimed in. It is a transcriber, not a reviewer: it does "
        "not judge, and it does not invent claims the paper never made.\n"
        "2. **Build the candidate pool.** The paper's own References section is parsed and "
        "every entry with an inline arXiv id is resolved to a title and abstract. Where a "
        "cached Module 3 retrieval exists, those neighbours are merged in first. No LLM call.\n"
        "3. **Adjudicate.** One LLM call puts every claim next to the whole pool and returns "
        "a verdict per claim, with its reasoning written *before* the verdict.",
        "The three verdicts:",
        bullets([
            "**`novel`** — no work in the pool does this in a matched setting. Note what this "
            "does *not* say: it means \"not anticipated by work this paper knows about\".",
            "**`narrowed`** — a listed work does the general thing; the claim survives only "
            "under a restriction the paper does not foreground.",
            "**`anticipated`** — a listed work already does this, in a setting that matches. "
            "The judge must name the work; a verdict with nothing to point at is rejected.",
            "**`unjudged`** — the judge returned nothing for this claim. Excluded from the "
            "denominator rather than counted either way.",
        ]),
        "Per paper, **`novelty_support = (novel + ½·narrowed) / judged`** — the share of the "
        "paper's own novelty that survived contact with its prior work. A `narrowed` claim "
        "counts half: it survived, but only under a caveat the paper does not make.",
        "**No verified 1-10 score is manufactured from this.** Mapping a support fraction "
        "onto the rubric's scale would make the mapping, not the evidence, do the work. The "
        "evidence stays on its own scale and the check is a *relationship*: does a higher "
        "originality score correspond to claims that actually held up?",
        "### Notation",
        NOTATION_NOTE,
        "### This run",
        provenance(config or {}, {
            "gate cost": f"2 LLM calls × {len(gate)} papers = {2 * len(gate)} calls, "
                         "**arm-independent** (paid once; every arm is checked for free)",
            "prompt versions": ", ".join(
                f"`{k}`: `{v}`" for k, v in PROMPT_VERSIONS.items()),
            "thresholds": f"over-credit = originality ≥ {C.OVERCREDIT_SCORE} with support ≤ "
                          f"{C.OVERCREDIT_SUPPORT}; under-credit = originality ≤ "
                          f"{C.UNDERCREDIT_SCORE} with support ≥ {C.UNDERCREDIT_SUPPORT}",
        }),
        "## What the gate found",
        f"- **{n_claims} novelty claims** across {len(gate)} papers. "
        f"**{n_anticipated}** were anticipated by work the paper itself cites and "
        f"**{n_narrowed}** held only in a narrowed form.\n"
        f"- Mean novelty support: "
        f"**{'n/a' if mean_support is None else f'{mean_support:.2f}'}**.\n"
        f"- Candidate pool: {n_cited} cited works and {retrieved} retrieved ones, "
        f"corpus-wide.\n"
        f"- **Judge repairs: {repairs}.** Protocol health, not a result. Counts verdicts "
        f"naming a candidate that does not exist, missing verdicts, and duplicates — all "
        f"repaired in the paper's favour, so a hallucinating judge cannot manufacture an "
        f"`anticipated`.\n"
        f"- **Claim quotes found verbatim in the paper: "
        f"{'n/a' if verified_rate is None else f'{verified_rate:.0%}'}.** Also protocol "
        f"health. A falling rate means the extractor is paraphrasing the authors rather than "
        f"transcribing them.\n"
        f"- Papers where the judge itself called the pool thin or unusable: "
        f"**{len(thin)}**" + (f" ({', '.join(sorted(thin))})" if thin else "") + ".",
        discrimination,
        "### Per paper",
        "_Sorted by support, least-supported first. **claims** = novelty claims the paper "
        "makes; **candidates** = prior works it was judged against; **novel / narrowed / "
        "anticipated** = the verdicts; **pool** = the judge's own assessment of whether the "
        "candidate set was rich enough to decide anything._",
        gate_table,
        "### A worked example",
        "_What a single row above is made of._",
        worked_example(gate),
        "## Does the originality score track the evidence?",
        "_Each row is a scorer's `originality` dimension across the same papers, compared "
        "against the gate's `novelty_support`. `human` is the real committee's reviews put "
        "through the same dimension aligner._",
        check_table,
        short_note,
        "_**over-credit** = scored ≥ 8 on originality for a paper whose claims mostly did "
        f"not survive (support ≤ {C.OVERCREDIT_SUPPORT}). **under-credit** = scored ≤ "
        f"{C.UNDERCREDIT_SCORE} where they all did (support ≥ {C.UNDERCREDIT_SUPPORT}). "
        "While support stays as high as it is here, the over-credit column is empty **by "
        "construction** — no paper reaches the low-support side of the threshold — so a zero "
        "there is not evidence that no arm over-credits novelty. Only the under-credit "
        "column carries information in this run._",
        "### Named failures",
        "_These are the deliverable. A correlation at n=22 cannot resolve much; a list of "
        "specific papers where a score and its evidence disagree can be pulled up and "
        "adjudicated by a human. Per-paper detail is in "
        "`results/p01_e2_novelty_gate/gate/<paper>.json`._",
        named,
        "### Against the human control",
        "_Real reviewers scored the same papers on the same dimension, so they are the "
        "control: if their originality tracks the evidence and ours does not, the difference "
        "is about our scorer rather than about the gate. Δr is the arm's correlation minus "
        "the humans'; Steiger's test is the right one here because both correlations share "
        "the same evidence variable on the same papers._",
        gap_table,
        "## Caveats",
        "- **The candidate pool is built from the paper's own citations**, widened with "
        "Module 3's retrieved neighbours only where a cached run exists — usually absent, "
        "since this corpus was generated with related work off. A paper does not cite the "
        "work that scoops it, so `anticipated` is a **lower bound** and the gate is "
        "conservative in one specific, statable direction.",
        "- **Claim extraction is a model reading the paper's own framing.** It transcribes "
        "what the authors claim, not what is true. Quotes are verified verbatim against the "
        "markdown and the rate is reported above.",
        "- **The gate never reads a review.** It measures the paper against prior work; the "
        "arms are compared to it afterwards. A low correlation is therefore about the "
        "score, not about the review's prose.",
        f"- **Statistical power** — {power_note(len(corpus))}",
        "## Where the detail lives, and how to regenerate",
        bullets([
            "`results/p01_e2_novelty_gate/gate/<paper>.json` — every claim, quote, verdict "
            "and the judge's reasoning for one paper. This is the cache: it is what the two "
            "LLM calls per paper bought.",
            "`results/p01_e2_novelty_gate/pool/<paper>.json` — the candidate works, with "
            "titles and abstracts, exactly as the judge saw them.",
            "`run.json` beside this file — the full envelope: per-paper support, every "
            "check, and the provenance table above in machine-readable form.",
            "`python -m experiments.p01_e2_novelty_gate.run --check-only` — rebuild this "
            "report from the cache, **zero API calls**.",
            "`python -m experiments.p01_e2_novelty_gate.run --force` — re-run the gate "
            "itself (2 calls per paper).",
        ]),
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

    vendors: dict[str, str] = {}
    if args.check_only:
        gate = load_gate(corpus)
        if not gate:
            print("Nothing cached — run without --check-only first.", file=sys.stderr)
            return 1
    else:
        from review_pipeline.infra.clients import PipelineClients
        vendor = PipelineClients.build().vendor("review")
        vendors = {"claims + adjudication": vendor.describe()}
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
        # The holdout arm has no dimension scores of its own — no per-reviewer scores exist,
        # only the committee's. Scoring it here produced a row byte-identical to
        # `human_committee` under a label ("held-out reviewer") that claimed otherwise.
        if arm_id == "human_holdout":
            continue
        scores = DS.find(arm_id)
        if not scores:
            continue
        result = C.check_arm(arm_id, scores, support, stems,
                             n_boot=args.bootstrap, seed=args.seed)
        if result["n"] == 0:
            continue
        checks[arm_id] = result
        if human:
            gaps[arm_id] = C.gap_vs_human(scores, human, support, stems)
    if human:
        checks["human_committee"] = C.check_arm("human_committee", human, support, stems,
                                                n_boot=args.bootstrap, seed=args.seed)

    run_id = args.run_id or E.new_run_id(EXPERIMENT, "gate", {"arms": sorted(arm_ids)})
    run_path = E.run_dir(EXPERIMENT, run_id)
    env = E.RunEnvelope.create(EXPERIMENT, arm="+".join(sorted(checks)),
                               corpus=corpus.describe(), vendors=vendors,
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
                        render_report(gate, checks, gaps, corpus, run_id, env.config))

    print(f"\n[p01/2.2 novelty gate] {len(gate)} papers gated")
    for arm_id, result in checks.items():
        print(f"  {arm_id:<26} r(originality, support) {fmt_estimate(result['correlation'])}"
              f"  over-credit {len(result['overcredit_papers'])}")
    print(f"  → {run_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
