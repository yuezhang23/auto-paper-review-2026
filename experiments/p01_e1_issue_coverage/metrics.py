"""Coverage metrics — DeepReviewer 2.0 eqs. 10–14, plus the reverse direction.

Makes no LLM calls: everything is computed from the cached judgements, so iterating on the
statistics is free.

Three reporting rules, all forced by n=22:

- **Rates bootstrap over papers.** Issues within a paper are correlated; resampling issues
  would roughly halve the interval and overstate confidence.
- **Arm comparison is paired.** Independent per-arm CIs overlap even when the paired
  difference is clearly non-zero, so ``paired`` deltas — same papers, same issue lists —
  are the number to read for "did the ablation help".
- **Thin cells are suppressed.** Per-category coverage has categories with 2 issues in the
  whole corpus. Those render as ``n/a (n=2)`` rather than as a percentage.

    python -m experiments.p01_e1_issue_coverage.metrics --arms pipeline human_holdout
"""
from __future__ import annotations

import argparse
import json
from typing import Sequence

from experiments.p01_e1_issue_coverage import EXPERIMENT, store
from experiments.p01_e1_issue_coverage.schemas import ISSUE_CATEGORIES
from experiments.common import stats as S
from experiments.common.corpus import Corpus, add_corpus_args, corpus_from_args
from experiments.common.envelope import RunEnvelope, utc_now

#: Below this many issues a per-category rate is noise; the report says so instead of lying.
CATEGORY_FLOOR = 10


def _per_paper_counts(corpus: Corpus, coverage: dict[str, dict],
                      *, severity: str | None = None,
                      category: str | None = None,
                      issues_by_stem: dict[str, dict] | None = None) -> list[tuple[int, int]]:
    """``[(covered, total)]`` per paper, filtered to a severity and/or category."""
    out = []
    for paper in corpus:
        payload = coverage.get(paper.stem)
        if payload is None:
            continue
        issues = {i["issue_id"]: i for i in
                  (issues_by_stem or {}).get(paper.stem, {}).get("issues", [])}
        covered = total = 0
        for j in payload.get("judgements", []):
            issue = issues.get(j["issue_id"], {})
            if severity and issue.get("severity") != severity:
                continue
            if category and issue.get("category") != category:
                continue
            total += 1
            covered += int(j.get("label") == 1)
        if total:
            out.append((covered, total))
    return out


def arm_summary(corpus: Corpus, coverage: dict[str, dict], issues_by_stem: dict[str, dict],
                *, n_boot: int = 1000, seed: int = 42) -> dict:
    overall = _per_paper_counts(corpus, coverage, issues_by_stem=issues_by_stem)
    major = _per_paper_counts(corpus, coverage, severity="major", issues_by_stem=issues_by_stem)
    minor = _per_paper_counts(corpus, coverage, severity="minor", issues_by_stem=issues_by_stem)

    major_est = S.bootstrap_rate(major, n_boot=n_boot, seed=seed)
    critical_miss = dict(major_est)
    if critical_miss["value"] is not None:
        lo, hi = critical_miss["ci_low"], critical_miss["ci_high"]
        critical_miss.update(value=1 - major_est["value"],
                             ci_low=None if hi is None else 1 - hi,
                             ci_high=None if lo is None else 1 - lo)

    by_category = {}
    for category in ISSUE_CATEGORIES:
        counts = _per_paper_counts(corpus, coverage, category=category,
                                   issues_by_stem=issues_by_stem)
        n_items = sum(t for _, t in counts)
        est = S.bootstrap_rate(counts, n_boot=n_boot, seed=seed)
        est["underpowered"] = n_items < CATEGORY_FLOOR
        by_category[category] = est

    # Reverse direction and protocol health.
    extra_counts, ai_items, extra_kinds = [], 0, {}
    verified_num = verified_den = repairs = 0
    ratings_pred, ratings_true = [], []
    for paper in corpus:
        payload = coverage.get(paper.stem)
        if payload is None:
            continue
        rev = payload.get("reverse", {}).get("stats", {})
        n_ai, n_extra = rev.get("n_ai_items", 0), rev.get("n_extra", 0)
        ai_items += n_ai
        if n_ai:
            extra_counts.append((n_extra, n_ai))
        for kind, count in (rev.get("extra_kinds") or {}).items():
            extra_kinds[kind] = extra_kinds.get(kind, 0) + count
        st = payload.get("stats", {})
        repairs += st.get("judge_repairs", 0)
        n_pos = sum(1 for j in payload.get("judgements", []) if j.get("label") == 1)
        verified_num += st.get("n_evidence_verified", 0)
        verified_den += n_pos
        if payload.get("rating") is not None and paper.average_rating is not None:
            ratings_pred.append(float(payload["rating"]))
            ratings_true.append(float(paper.average_rating))

    n_issues_total = sum(t for _, t in overall)
    return {
        "n_papers": len(overall),
        "n_issues": n_issues_total,
        "n_major": sum(t for _, t in major),
        "n_minor": sum(t for _, t in minor),
        "overall_coverage": S.bootstrap_rate(overall, n_boot=n_boot, seed=seed),
        "major_coverage": major_est,
        "minor_coverage": S.bootstrap_rate(minor, n_boot=n_boot, seed=seed),
        "critical_miss_rate": critical_miss,
        "by_category": by_category,
        "extra_rate": S.bootstrap_rate(extra_counts, n_boot=n_boot, seed=seed),
        "n_ai_items": ai_items,
        "extra_kinds": extra_kinds,
        "rating": S.rating_agreement(ratings_pred, ratings_true),
        "protocol_health": {
            "evidence_verified_rate": (verified_num / verified_den) if verified_den else None,
            "n_positive_labels": verified_den,
            "judge_repairs": repairs,
            "arms_missing": sum(1 for p in corpus
                                if coverage.get(p.stem, {}).get("status") not in (None, "ok")),
        },
    }


def paired_comparison(corpus: Corpus, cov_a: dict, cov_b: dict, issues_by_stem: dict,
                      *, n_boot: int = 1000, seed: int = 42) -> dict:
    """Paired arm-vs-arm deltas over the same papers and the same issue lists."""
    shared = [p for p in corpus if p.stem in cov_a and p.stem in cov_b]
    sub = Corpus(corpus.name, corpus.samples_dir, corpus.metadata_path,
                 corpus.human_ds_path, tuple(shared))
    out = {"n_papers": len(shared)}
    for key, severity in (("delta_overall", None), ("delta_major", "major"),
                          ("delta_minor", "minor")):
        a = _per_paper_counts(sub, cov_a, severity=severity, issues_by_stem=issues_by_stem)
        b = _per_paper_counts(sub, cov_b, severity=severity, issues_by_stem=issues_by_stem)
        out[key] = S.bootstrap_paired_rate_delta(a, b, n_boot=n_boot, seed=seed)
    return out


def load_coverage(arm: str, corpus: Corpus) -> dict[str, dict]:
    out = {}
    for paper in corpus:
        payload = store.load(store.coverage_path(arm, paper.stem))
        if payload is not None:
            out[paper.stem] = payload
    return out


def load_issues(corpus: Corpus) -> dict[str, dict]:
    out = {}
    for paper in corpus:
        payload = store.load(store.issues_path(paper.stem))
        if payload is not None:
            out[paper.stem] = payload
    return out


def build(corpus: Corpus, arms: Sequence[str], *, n_boot: int = 1000, seed: int = 42) -> dict:
    issues_by_stem = load_issues(corpus)
    cov_by_arm = {arm: load_coverage(arm, corpus) for arm in arms}

    papers: dict[str, dict] = {}
    for paper in corpus:
        issues = issues_by_stem.get(paper.stem, {})
        entry = {
            "title": paper.title,
            "decision": paper.decision,
            "accepted": paper.accepted,
            "human_average_rating": paper.average_rating,
            "n_reviewers": len(paper.human_reviews),
            "n_issues": issues.get("stats", {}).get("n_issues"),
            "n_major": issues.get("stats", {}).get("n_major"),
            "arms": {},
        }
        for arm in arms:
            payload = cov_by_arm[arm].get(paper.stem)
            if payload is None:
                entry["arms"][arm] = {"status": "missing"}
                continue
            st = payload.get("stats", {})
            entry["arms"][arm] = {
                "status": payload.get("status", "ok"),
                "rating": payload.get("rating"),
                "n_covered": st.get("n_covered"),
                "n_issues": st.get("n_issues"),
                "coverage": (st["n_covered"] / st["n_issues"]) if st.get("n_issues") else None,
                "n_extra": payload.get("reverse", {}).get("stats", {}).get("n_extra"),
                "judge_repairs": st.get("judge_repairs"),
                "evidence_verified_rate": st.get("evidence_verified_rate"),
            }
        papers[paper.stem] = entry

    summary = {
        "arms": {arm: arm_summary(corpus, cov_by_arm[arm], issues_by_stem,
                                  n_boot=n_boot, seed=seed) for arm in arms},
        "paired": {},
        "power": {
            "n_papers": len(corpus),
            "note": S.power_note(len(corpus)),
            "category_floor": CATEGORY_FLOOR,
            "guidance": (
                "Overall and major coverage pool hundreds of issues and are the reliable "
                "numbers here. Arm-vs-arm claims must use the paired deltas below, not "
                "overlapping per-arm intervals. Per-category rates and rating correlations "
                "are exploratory at this n."
            ),
        },
    }
    base = arms[0] if arms else None
    for arm in arms[1:]:
        summary["paired"][f"{arm}_vs_{base}"] = paired_comparison(
            corpus, cov_by_arm[arm], cov_by_arm[base], issues_by_stem, n_boot=n_boot, seed=seed)

    return {"papers": papers, "summary": summary,
            "config_extra": {"arms": list(arms),
                             "bootstrap": {"n_resamples": n_boot, "unit": "paper", "seed": seed},
                             "policy": {"strict_binary": True,
                                        "missing_output_counts_as_uncovered": True,
                                        "category_floor": CATEGORY_FLOOR}}}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_corpus_args(parser)
    parser.add_argument("--arms", nargs="+", required=True,
                        help="Arm names; the FIRST is the reference for paired deltas.")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)

    corpus = corpus_from_args(args)
    result = build(corpus, args.arms, n_boot=args.bootstrap, seed=args.seed)

    env = RunEnvelope.create(
        # The package's own name, not a literal: this said "alignment" from before the
        # package was filed by use case, so re-running it wrote a second results tree
        # beside the real one.
        EXPERIMENT, arm="+".join(args.arms), corpus=corpus.describe(),
        params=result["config_extra"], run_id=args.run_id or None,
    )
    env.papers.update(result["papers"])
    path = env.finish(result["summary"])

    # Also drop a stable copy next to the other alignment artifacts.
    store.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (store.METRICS_DIR / "alignment_metrics.json").write_text(
        json.dumps(env.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\n[alignment/metrics] {len(corpus)} papers · arms {', '.join(args.arms)}")
    for arm in args.arms:
        s = result["summary"]["arms"][arm]
        from experiments.common.mdfmt import fmt_estimate
        print(f"  {arm:<16} overall {fmt_estimate(s['overall_coverage'], pct=True):<28} "
              f"major {fmt_estimate(s['major_coverage'], pct=True)}")
        thin = [c for c, e in s["by_category"].items() if e.get("underpowered")]
        if thin:
            print(f"  {'':<16} (categories suppressed as too thin: {', '.join(thin)})")
    for name, cmp in result["summary"]["paired"].items():
        from experiments.common.mdfmt import fmt_estimate
        print(f"  paired {name}: Δoverall {fmt_estimate(cmp['delta_overall'], pct=True, signed=True)}")
    print(f"  → {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
