"""Run the novelty gate, then check every arm's originality score against it.

    python -m experiments.p01_e2_novelty_gate.run --dry-run
    python -m experiments.p01_e2_novelty_gate.run --limit 2      # inspect before spending
    python -m experiments.p01_e2_novelty_gate.run
    python -m experiments.p01_e2_novelty_gate.run --check-only   # 0 API calls

The gate itself costs 3 LLM calls per paper and is **arm-independent**, so it is paid once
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
from experiments.p01_e2_novelty_gate import matrix as MX
from experiments.p01_e2_novelty_gate import setting as S
from experiments.registry import scoring_arm_by_id, scoring_arms

GATE_DIR = RESULTS_ROOT / EXPERIMENT / "gate"

#: Where this run's per-paper matrices are written, and the link to them from the report.
#: Both move with :func:`use_gate_dir` — a second judge's matrices must not overwrite the
#: first's, and the report's links have to keep resolving to the ones it was built from.
MATRIX_DIR = MX.MATRIX_DIR
MATRIX_LINK = "../matrix"


def use_gate_dir(name: str) -> None:
    """Read a different judge's gate records — ``gate-<arm>``, written by ``ingest.py``.

    A module global rather than a threaded parameter because three functions here read
    ``GATE_DIR`` and the alternative is plumbing it through the whole report renderer for a
    read-only flag. Rebuilding the report over an imported DeepReviewer run is the only use:
    ``main`` refuses to combine this with a live gate, which would mix two judges' verdicts
    into one directory.
    """
    global GATE_DIR, MATRIX_DIR, MATRIX_LINK
    GATE_DIR = RESULTS_ROOT / EXPERIMENT / name
    arm = name[len("gate-"):] if name.startswith("gate-") else name
    suffix = "matrix" if arm == "gate" else f"matrix-{arm}"
    MATRIX_DIR = RESULTS_ROOT / EXPERIMENT / suffix
    MATRIX_LINK = f"../{suffix}"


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
    parser.add_argument("--stability", action="store_true",
                        help="Adjudicate every paper a second time and report how often the "
                             "verdict changes (1 extra call per paper).")
    parser.add_argument("--check-only", action="store_true",
                        help="Skip the gate; check arms against whatever is already cached.")
    parser.add_argument("--gate-dir", default=None, metavar="NAME",
                        help="Read gate records from results/<experiment>/<NAME> instead of "
                             "'gate' — e.g. gate-deepreviewer14b_novelty, written by "
                             "`ingest`. Requires --check-only.")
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

    # The setting comes first: it decides which cited works are baselines (and so lead the
    # pool), and it is the half of the comparability gate the judge compares candidates to.
    setting = S.extract_setting(paper, vendor)
    pool = EV.load_or_build(paper, baseline_keys=S.baseline_keys(setting),
                            force=rebuild_pool)
    claims = G.extract_claims(paper, vendor)
    verdicts = G.adjudicate(paper, claims, pool, setting, vendor)
    summary = G.support(claims, verdicts)
    summary["n_candidates"] = pool.get("n_kept", 0)

    payload = {
        "stem": paper.stem,
        "title": paper.title,
        "setting": setting,
        "pool": {k: pool.get(k) for k in
                 ("n_total", "n_kept", "n_cited", "n_retrieved", "n_baselines",
                  "n_baselines_found", "n_baselines_sought", "n_excluded_later",
                  "n_undated", "cutoff", "venue", "truncated")},
        # Kept in full: the matrix needs each candidate's title and date to render the
        # evidence side of a verdict without re-reading the pool file.
        "candidates": pool.get("candidates", []),
        "excluded_later": pool.get("excluded_later", []),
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
            pool = payload["pool"]
            print(f"  [{paper.stem}] {sup['n_claims']} claims · "
                  f"{pool['n_kept']} candidates ({pool.get('n_baselines', 0)} baselines) → "
                  f"support {'n/a (all unclear)' if value is None else f'{value:.2f}'}"
                  f"  [{sup['counts'].get('substantially_overlapped', 0)} overlapped, "
                  f"{sup['counts'].get('unclear', 0)} unclear]")
    return out


def measure_stability(corpus: Corpus, gate: dict[str, dict], vendor, *,
                      workers: int) -> dict:
    """Adjudicate a second time and report how often the verdict changes.

    The judge is not deterministic — v0's chat wrapper exposes no temperature — and on the
    trial papers the same inputs produced all-`supported` on one run and all-`unclear` on the
    next. That is not a detail: every rate in this report is built on these verdicts, and a
    measure that moves under re-sampling cannot support a correlation.

    Costs one extra call per paper. Claims and pool are reused from cache, so only the
    adjudication step repeats — which is the step that varies.
    """
    from experiments.p01_e2_novelty_gate import gate as G

    by_stem = {p.stem: p for p in corpus}
    todo = [s for s in sorted(gate) if gate[s].get("claims", {}).get("claims")]

    def work(stem: str):
        payload = gate[stem]
        pool = {"candidates": payload.get("candidates", []),
                "cutoff": payload.get("pool", {}).get("cutoff", "")}
        try:
            second = G.adjudicate(by_stem[stem], payload["claims"], pool,
                                  payload.get("setting") or {}, vendor)
        except Exception as exc:  # noqa: BLE001
            print(f"    [{stem}] stability re-run failed: {type(exc).__name__}: {exc}")
            return stem, None
        return stem, second

    first_by_stem, agree, total, flips = {}, 0, 0, []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool_exec:
        for future in concurrent.futures.as_completed(
                [pool_exec.submit(work, s) for s in todo]):
            stem, second = future.result()
            if second is None:
                continue
            first = {v["claim_id"]: v["verdict"]
                     for v in gate[stem].get("verdicts", {}).get("verdicts", [])}
            again = {v["claim_id"]: v["verdict"] for v in second.get("verdicts", [])}
            first_by_stem[stem] = {"first": first, "second": again}
            for cid, tag in first.items():
                total += 1
                if again.get(cid) == tag:
                    agree += 1
                else:
                    flips.append({"stem": stem, "claim_id": cid,
                                  "first": tag, "second": again.get(cid)})

    return {
        "n_papers": len(first_by_stem),
        "n_claims": total,
        "n_agree": agree,
        "agreement": (agree / total) if total else None,
        "flips": flips,
        "per_paper": first_by_stem,
        "note": "Two independent adjudications of identical inputs. Disagreement is judge "
                "sampling noise, not a property of the papers.",
    }


def load_gate(corpus: Corpus, *, strict: bool = True) -> dict[str, dict]:
    """Cached gate records for this corpus, skipping any written by an older prompt version.

    The staleness check is not cosmetic. When a re-gate fails for one paper the previous
    record stays on disk, and without this it is loaded back and silently mixed into the
    aggregates — which is how a record from the three-tag era ended up in a four-tag run and
    broke the summary. A skipped paper is reported rather than absorbed.
    """
    out, stale = {}, []
    for paper in corpus:
        path = gate_path(paper.stem)
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            stale.append(paper.stem)
            continue
        if strict and (payload.get("prompt_versions") or {}) != PROMPT_VERSIONS:
            stale.append(paper.stem)
            continue
        out[paper.stem] = payload
    if stale:
        print(f"  skipping {len(stale)} paper(s) gated by an older prompt version: "
              f"{', '.join(sorted(stale))} — re-run with --force to refresh")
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
    arm = scoring_arm_by_id(arm_id)
    return arm.label if arm else _EXTRA_LABELS.get(arm_id, arm_id)


def worked_example(gate: dict[str, dict]) -> str:
    """One real paper's claims and verdicts, so the reader sees the actual unit of work.

    The tables above are aggregates of this. Without a concrete instance a reader cannot tell
    whether "3 overlapped" means the judge found genuine overlap or was pattern-matching on
    titles. Picks the paper with the most adverse verdicts — the most informative one —
    breaking ties by stem so the choice is deterministic and the file does not churn.
    """
    def _adverse(payload: dict) -> int:
        counts = (payload.get("support") or {}).get("counts", {})
        return (counts.get("substantially_overlapped", 0)
                + counts.get("partially_overlapping", 0))

    scored = [(p, _adverse(p))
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
        matched = ", ".join(verdict.get("evidence_ids") or []) or "—"
        rows.append([
            verdict["claim_id"],
            f"{claim['claim'][:150]}{'…' if len(claim['claim']) > 150 else ''}",
            f"{claim.get('claim_type')}/{claim.get('strength')}",
            f"**{verdict['verdict']}**",
            verdict.get("gate_basis") or "—",
            matched,
        ])
    table = md_table(["id", "claim (as the paper states it)", "type/strength", "verdict",
                      "gate basis", "evidence"], rows, align=["l", "l", "l", "l", "l", "l"])

    # The reasoning behind one adverse verdict, verbatim — the thing a sceptical reader
    # actually wants to inspect before believing the aggregate.
    adverse = next((v for v in payload.get("verdicts", {}).get("verdicts", [])
                    if v["verdict"] in ("substantially_overlapped", "partially_overlapping")
                    and v.get("reasoning")), None)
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
            + f"\n\nSupport = ({sup.get('counts', {}).get('supported', 0)} supported + "
              f"\u00bd\u00b7{sup.get('counts', {}).get('partially_overlapping', 0)} partial) / "
              f"{sup.get('n_decided', 0)} decided = "
              f"**{'n/a (nothing decidable)' if value is None else f'{value:.2f}'}**"
              f"  ·  {sup.get('counts', {}).get('unclear', 0)} unclear, excluded from both "
              f"sides.\n"
            + detail)


def stability_block() -> str:
    """How often two independent adjudications of identical inputs agree.

    Reported next to the results rather than buried in caveats, because it bounds what any
    of them can mean: the judge exposes no temperature setting, and on the trial papers the
    same inputs produced all-`supported` on one run and all-`unclear` on the next.
    """
    import json as _json
    path = GATE_DIR.parent / "stability.json"
    if not path.exists():
        return ""
    try:
        data = _json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return ""
    rate = data.get("agreement")
    if rate is None:
        return ""
    flips = data.get("flips") or []
    body = [f"### Verdict stability\n",
            f"Every paper was adjudicated **twice on identical inputs**. The two runs agreed "
            f"on **{rate:.0%}** of claims ({data['n_agree']}/{data['n_claims']}).",
            "_This bounds everything above._ The judge is sampled, not deterministic — v0's "
            "chat wrapper exposes no temperature — so a rate computed from one pass carries "
            "this much churn underneath it. Treat differences smaller than the disagreement "
            "rate as noise."]
    if flips:
        body.append(md_table(["paper", "claim", "first run", "second run"],
                             [[f["stem"], f["claim_id"], f["first"], f.get("second") or "—"]
                              for f in flips[:20]]))
        if len(flips) > 20:
            body.append(f"_({len(flips) - 20} further disagreements in `stability.json`.)_")
    return "\n\n".join(body)


def render_report(gate: dict[str, dict], checks: dict[str, dict], gaps: dict[str, dict],
                  corpus: Corpus, run_id: str, config: dict | None = None) -> str:
    supports = [v for v in support_by_stem(gate).values() if v is not None]
    def _count(tag: str) -> int:
        return sum((p.get("support") or {}).get("counts", {}).get(tag, 0)
                   for p in gate.values())

    n_overlapped = _count("substantially_overlapped")
    n_partial = _count("partially_overlapping")
    n_supported = _count("supported")
    n_unclear = _count("unclear")
    n_baselines = sum((p.get("pool") or {}).get("n_baselines", 0) for p in gate.values())
    n_baselines_sought = sum((p.get("pool") or {}).get("n_baselines_sought", 0)
                             for p in gate.values())
    n_later = sum((p.get("pool") or {}).get("n_excluded_later", 0) for p in gate.values())
    full_basis = sum(1 for p in gate.values()
                     for v in p.get("verdicts", {}).get("verdicts", [])
                     if v.get("gate_basis") == "full")
    decided = sum((p.get("support") or {}).get("n_decided", 0) for p in gate.values())
    unassessable = [s for s, p in gate.items()
                    if not (p.get("support") or {}).get("assessable")]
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
        pool = payload.get("pool") or {}
        gate_rows.append([
            f"[{stem}]({MATRIX_LINK}/{stem}.md)",
            sup.get("n_claims", 0),
            f"{pool.get('n_kept', 0)} ({pool.get('n_baselines', 0)}b)",
            counts.get("supported", 0), counts.get("partially_overlapping", 0),
            counts.get("substantially_overlapped", 0), counts.get("unclear", 0),
            "n/a" if value is None else f"{value:.2f}",
            (payload.get("verdicts") or {}).get("pool_adequacy") or "—",
        ])
    gate_table = md_table(
        ["paper", "claims", "candidates", "supported", "partial", "overlapped", "unclear",
         "support", "pool"], gate_rows,
        align=["l", "r", "r", "r", "r", "r", "r", "r", "l"])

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
    # A check whose evidence is mostly `unclear` cannot support a corpus-level rate, however
    # sound each individual verdict is. Stated up front rather than left for a reader to
    # infer from a correlation near zero.
    unclear_share = (n_unclear / n_claims) if n_claims else 0.0
    discrimination = (
        f"> **The evidence does not support a corpus-level rate. Read the per-paper "
        f"verdicts.**\n>\n"
        f"> **{unclear_share:.0%} of claims came back `unclear`**, and only "
        f"{len(supports)} of {len(gate)} papers had any claim that could be decided at all. "
        f"Of the {decided} decided, **{full_basis} rest on a fully confirmed comparability "
        f"gate** — the rest matched on task alone, with dataset and metric unknown from the "
        f"candidate's abstract. The assessable papers then all landed at the same value, so "
        f"there is no variance for an originality score to track and every correlation below "
        f"is near zero for *that* reason.\n>\n"
        f"> This is the conservative rule working as specified, not a failure: `unclear` is "
        f"mandatory when the evidence is insufficient, and on this pool it usually is. The "
        f"cause is the pool. It drew **{retrieved} retrieved candidates** corpus-wide "
        f"against {n_cited} cited ones, because these reviews were generated with retrieval "
        f"retrieval switched off — so it is built from each paper's own citations, which are "
        f"the prior work its authors already positioned against, and abstracts rarely state "
        f"the benchmark the gate needs. Two fixes, neither needing a code change here: "
        f"re-run the corpus with retrieval enabled (`evidence.py` merges cached "
        f"`ranked_papers` automatically), and give the judge candidate full text rather than "
        f"abstracts."
    ) if n_claims and (unclear_share > 0.4 or len(supports) < len(gate) / 2) else ""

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

    # An imported run carries who judged it. Stated at the top rather than left in the JSON:
    # a report over DeepReviewer's verdicts that looks like a report over DeepSeek's is the
    # one confusion this whole path exists to make impossible.
    judges = sorted({(p["judge"].get("model_id") or "?", p["judge"].get("claims_source") or "?")
                     for p in gate.values() if p.get("judge")})
    judge_note = ""
    if judges:
        judge_note = (
            "> **These verdicts are not the API judge's.** They come from an imported "
            "DeepReviewer notebook run — "
            + "; ".join(f"`{model}` (claims from {source})" for model, source in judges)
            + f" — adjudicated locally through the same repair policy. The gate records are "
              f"in `{GATE_DIR.name}/`. That judge reads a **thinner candidate pool** than the "
              f"API one: the pool is trimmed to fit a 16k context, per-paper counts are in "
              f"each record's `pool.n_withheld_for_context`.")

    return join_sections([p for p in [
        generated_banner("experiments.p01_e2_novelty_gate.run"),
        f"# Novelty gate — run `{run_id}`",
        judge_note,
        "**The question.** Our pipeline emits an `originality` score from 1 to 10 with a "
        "rationale and nothing else behind it. Is that score backed by anything?",
        "**The method,** taken from prior work **p01** (Weng et al., *DeepReviewer 2.0*, "
        "arXiv:2604.09590) and used here as a use-case **2.2** score check. DeepReviewer's "
        "novelty gate refuses to accept \"this is novel\" until each novelty claim has been "
        "put next to concrete prior work **in a matched setting** — same task, comparable "
        "data regime and model family — and survived.",
        "## How to read this report",
        "Four steps run per paper, none of which look at any review:",
        "1. **Extract the setting.** One LLM call records the paper's own task, datasets, "
        "primary metric and the baselines it runs against. The comparability gate compares "
        "*two* settings, so it cannot be applied without this half of it.\n"
        "2. **Build the candidate pool.** The References section is parsed and every entry "
        "with an inline arXiv id is resolved to title, abstract and publication date. Works "
        "named as baselines lead the pool — their setting is matched by construction. Works "
        "published after the target's submission are excluded: they cannot have anticipated "
        "it. No LLM call.\n"
        "3. **Extract claims.** One LLM call transcribes at most three novelty claims *the "
        "authors themselves make*, from Title/Abstract/Introduction/Conclusion, each with a "
        "verbatim quote and the **core mechanism** another paper would have to also do. "
        "Performance-only claims are excluded: \"we score 4 points higher\" is a result, not "
        "a novelty.\n"
        "4. **Adjudicate.** One LLM call weighs every claim against the pool candidate by "
        "candidate, setting three comparability criteria per candidate before naming a tag.",
        "**The comparability gate.** A candidate counts as overlap evidence only if it "
        "shares the target's task, dataset and primary metric. We show the judge abstracts, "
        "which usually do not name a benchmark, so each criterion is `yes`/`no`/`unknown`: "
        "the task must positively match, and neither other criterion may positively "
        "*mismatch*. Each verdict records whether its evidence was **fully** confirmed (all "
        "three `yes`) or **partly** (task confirmed, the rest unknown). A candidate that "
        "fails the gate is recorded as background context, never as evidence.",
        "**The four verdicts**, DeepReviewer's conservative tags:",
        bullets([
            "**`supported`** — directly comparable work was examined and does not cover the "
            "claim's core mechanism. A positive finding, not a default.",
            "**`partially_overlapping`** — comparable work overlaps AND a named residual "
            "novelty axis remains.",
            "**`substantially_overlapped`** — comparable work already covers the core "
            "mechanism. The judge must name the work.",
            "**`unclear`** — mandatory when the evidence is insufficient or contradictory. "
            "This is a statement about our candidate pool, not about the paper.",
        ]),
        "**The rule that governs all four**, quoted from the authors' released prompt: *if "
        "the evidence gate is not met, do not output `supported`; downgrade to `unclear` or "
        "overlap tags.* Every repair this code makes moves away from `supported`, never "
        "toward it, and each is counted below. The first version of this package inverted "
        "that rule — it repaired unsupported verdicts toward `novel` \"in the paper's "
        "favour\" — which turned thin pools into novel papers and drove 14 of 22 papers to "
        "maximum support.",
        "Per paper, **`novelty_support = (supported + ½·partially_overlapping) / decided`**. "
        "`unclear` is excluded from **both** numerator and denominator, so a paper nothing "
        "could be decided about has *no* support value rather than a perfect one.",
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
        f"- **{n_claims} novelty claims** across {len(gate)} papers → "
        f"**{n_supported} supported**, **{n_partial} partially overlapping**, "
        f"**{n_overlapped} substantially overlapped**, **{n_unclear} unclear**.\n"
        f"- **{decided} claims were decidable** at all; {len(unassessable)} papers had none "
        f"and carry no support value"
        + (f" ({', '.join(sorted(unassessable))})" if unassessable else "") + ".\n"
        f"- Mean novelty support over assessable papers: "
        f"**{'n/a' if mean_support is None else f'{mean_support:.2f}'}**.\n"
        f"- **{full_basis} of {decided}** decided verdicts rest on a **fully confirmed** "
        f"gate (task, dataset and metric all positively matched); the rest matched on task "
        f"with the other criteria unknown from the candidate's abstract.\n"
        f"- Candidate pool: {n_cited} cited works and {retrieved} retrieved ones, "
        f"corpus-wide. **{n_baselines} of {n_baselines_sought}** baselines the papers "
        f"actually run against were located and promoted to the front of their pool.\n"
        f"- **{n_later} candidates excluded as published after the target's submission** — "
        f"they could not have anticipated it.\n"
        f"- **Judge repairs: {repairs}.** Protocol health, not a result. Verdicts naming a "
        f"candidate that does not exist, missing or duplicate verdicts, an overlap claim "
        f"with nothing comparable to point at, and `supported` without examined comparable "
        f"work. Every repair moves **away from `supported`**, never toward it — so neither a "
        f"hallucinating judge nor an empty pool can manufacture a novelty finding.\n"
        f"- **Claim quotes found verbatim in the paper: "
        f"{'n/a' if verified_rate is None else f'{verified_rate:.0%}'}.** Also protocol "
        f"health. A falling rate means the extractor is paraphrasing the authors rather than "
        f"transcribing them.\n"
        f"- Papers where the judge itself called the pool thin or unusable: "
        f"**{len(thin)}**" + (f" ({', '.join(sorted(thin))})" if thin else "") + ".",
        discrimination,
        "### Per paper",
        "_Sorted by support, least-supported first. Each paper links to its full "
        "**Novelty Verification & Related-Work Matrix**, where both sides of every verdict "
        "are quoted. **candidates** shows the pool size with the number of the paper's own "
        "baselines in it; **pool** is the judge's own assessment of whether the candidate "
        "set was rich enough to decide anything._",
        gate_table,
        "### A worked example",
        "_What a single row above is made of. Full detail for every paper is under "
        "`results/p01_e2_novelty_gate/matrix/`._",
        worked_example(gate),
        stability_block(),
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
        "the retrieved neighbours only where a cached run exists — usually absent, "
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

    if args.gate_dir:
        if not args.check_only:
            print("--gate-dir reads another judge's records; combine it with --check-only "
                  "(running the gate would write this judge's verdicts into that directory).",
                  file=sys.stderr)
            return 1
        use_gate_dir(args.gate_dir)
        print(f"[p01/2.2 novelty gate] reading gate records from {GATE_DIR}")

    if args.dry_run:
        cached = len(load_gate(corpus))
        todo = len(corpus) - (0 if args.force else cached)
        print(f"[p01/2.2 novelty gate] {len(corpus)} papers, {cached} already gated")
        print(f"  {todo} papers × 3 calls = {todo * 3} LLM calls "
              f"(setting + claims + adjudication), arm-independent")
        print("  plus arXiv metadata requests for the candidate pool (no LLM cost)")
        return 0

    vendors: dict[str, str] = {}
    if args.check_only:
        gate = load_gate(corpus)
        if not gate:
            print("Nothing cached — run without --check-only first.", file=sys.stderr)
            return 1
    else:
        from paperlib.clients import PipelineClients
        vendor = PipelineClients.build().vendor("review")
        vendors = {"claims + adjudication": vendor.describe()}
        print(f"\n[p01/2.2 novelty gate] {len(corpus)} papers · {vendor.describe()}")
        run_gate(corpus, vendor, workers=args.workers, force=args.force,
                 rebuild_pool=args.rebuild_pool)
        gate = load_gate(corpus)
        if args.stability:
            print("\n[p01/2.2 novelty gate] re-adjudicating for stability")
            stability = measure_stability(corpus, gate, vendor, workers=args.workers)
            E.write_json_atomic(GATE_DIR.parent / "stability.json", stability)
            rate = stability.get("agreement")
            print(f"  verdict agreement across two runs: "
                  f"{'n/a' if rate is None else f'{rate:.0%}'} "
                  f"({stability['n_agree']}/{stability['n_claims']} claims)")

    support = support_by_stem(gate)
    stems = sorted(gate)

    # Every scoring arm; the loop below drops the ones with no scores on disk, so an arm
    # that has not been run costs a glob rather than an error.
    arm_ids = list(args.arms) if args.arms else [a.arm_id for a in scoring_arms()]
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
    # One matrix per paper: the aggregate table above is only auditable if the underlying
    # claim-vs-candidate confrontations are written out in full somewhere.
    written = MX.write_all(gate, out_dir=MATRIX_DIR)

    print(f"\n[p01/2.2 novelty gate] {len(gate)} papers gated, "
          f"{len(written)} matrices written")
    for arm_id, result in checks.items():
        print(f"  {arm_id:<26} r(originality, support) {fmt_estimate(result['correlation'])}"
              f"  over-credit {len(result['overcredit_papers'])}")
    print(f"  → {run_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
