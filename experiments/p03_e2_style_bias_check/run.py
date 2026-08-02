"""Run the LLM-REVal bias audit and the de-biasing comparison.

    # audit an existing set of reviews (features are free; scoring is 1 call/paper)
    python -m experiments.p03_e2_style_bias_check.run --reviews-dir experiments/results/baseline/<run>/reviews

    # add the de-biased-by-residualization arm and compare classifiers (0 extra calls)
    python -m experiments.p03_e2_style_bias_check.run --reviews-dir ... --debias

    # remove the unknown-model confound in human_ds.json (22 extra calls)
    python -m experiments.p03_e2_style_bias_check.run --reviews-dir ... --recompute-human-dims
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from experiments.p03_e2_style_bias_check import EXPERIMENT, audit as A, residualize as DB, scores as SC
from experiments.p03_e2_style_bias_check.classifier import evaluate_arms, rating_threshold_auc
from experiments.p03_e2_style_bias_check.features import FEATURE_LABELS, FEATURES, extract_corpus_features
from experiments.common import envelope as E
from experiments.common.corpus import DIMENSIONS, add_corpus_args, corpus_from_args
from experiments.common.mdfmt import fmt_estimate, fmt_num, generated_banner, join_sections, md_table


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_corpus_args(parser)
    parser.add_argument("--reviews-dir", type=Path, required=True,
                        help="Directory of the arm's reviews (<stem>.json or <stem>.md).")
    parser.add_argument("--arm", default="pipeline", help="Name for this arm in the results.")
    parser.add_argument("--score-source", default="align", choices=["align", "json"],
                        help="'align' reuses the same aligner that produced human_ds.json.")
    parser.add_argument("--scores-json", type=Path, default=None,
                        help="With --score-source json: a {stem: DimensionScores} file.")
    parser.add_argument("--recompute-human-dims", action="store_true",
                        help="Rescore the human reviews with the current vendor (22 calls).")
    parser.add_argument("--debias", action="store_true",
                        help="Add the residualization arm and compare classifiers (0 API calls).")
    parser.add_argument("--target", default="mean_dimension",
                        help="Score target for the gap test and the keyword probe.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    corpus = corpus_from_args(args)
    if not len(corpus):
        print("No papers matched the corpus filters.", file=sys.stderr)
        return 1

    if args.dry_run:
        n = len(corpus)
        print(f"Dry run — {n} papers\n"
              f"  linguistic features           0 calls (deterministic, cached)\n"
              f"  dimension scores for '{args.arm}'  {n} calls\n"
              f"  recompute human dimensions    {n if args.recompute_human_dims else 0} calls\n"
              f"  residualization + classifier  0 calls")
        return 0

    run_id = args.run_id or E.new_run_id(EXPERIMENT, args.arm, {"target": args.target})
    run_path = E.run_dir(EXPERIMENT, run_id)

    # ── features (free) ───────────────────────────────────────────────────────────
    print(f"\n[bias_audit] linguistic features · {len(corpus)} papers")
    features = extract_corpus_features(corpus, cache_path=run_path / "features.json",
                                       force=args.force)

    # ── scores ────────────────────────────────────────────────────────────────────
    reviews = SC.load_arm_reviews(args.reviews_dir, corpus)
    if not reviews:
        print(f"No reviews found under {args.reviews_dir}", file=sys.stderr)
        return 1
    print(f"\n[bias_audit] dimension scores for '{args.arm}' · {len(reviews)} reviews")

    human_overlay = None
    if args.score_source == "json" and args.scores_json:
        import json
        raw = json.loads(Path(args.scores_json).read_text(encoding="utf-8"))
        ai_scores = {k: v for k, v in ((s, SC._flatten(p)) for s, p in raw.items()) if v}
    else:
        from review_pipeline.infra.clients import PipelineClients
        client = PipelineClients.build().llm
        ai_scores = SC.score_arm_reviews(
            corpus, reviews, client, cache_path=run_path / f"scores_{args.arm}.json",
            workers=args.workers, force=args.force)
        if args.recompute_human_dims:
            print("\n[bias_audit] recomputing human dimension scores with the current vendor")
            human_overlay = SC.score_human_reviews(
                corpus, client, cache_path=run_path / "human_dims_recomputed.json",
                workers=args.workers, force=args.force)

    human_scores = SC.human_scores_from_corpus(corpus, human_overlay)
    print(f"  ai: {len(ai_scores)} papers · human: {len(human_scores)} papers")

    # ── audit (free) ──────────────────────────────────────────────────────────────
    result, frame = A.audit(corpus, features, ai_scores, human_scores, target=args.target)

    # ── de-biasing + classifier (free) ────────────────────────────────────────────
    classifier = None
    if args.debias:
        classifier = _run_classifier(frame, ai_scores, features)
        result["classifier"] = classifier

    env = E.RunEnvelope.create(
        EXPERIMENT, arm=args.arm, corpus=corpus.describe(),
        params={"target": args.target, "reviews_dir": str(args.reviews_dir),
                "score_source": args.score_source,
                "recomputed_human_dims": bool(human_overlay),
                "debias": args.debias,
                "preregistered_features": list(DB.PREREGISTERED_FEATURES)},
        run_id=run_id,
    )
    for stem in frame["stems"]:
        env.papers[stem] = {"features": features.get(stem), "ai": ai_scores.get(stem),
                            "human": human_scores.get(stem)}
    env.finish(result)
    E.write_text_atomic(run_path / "report.md", render_report(result, args, run_id))

    _print_headline(result)
    print(f"  → {run_path}")
    return 0


def _run_classifier(frame, ai_scores, features) -> dict:
    """Biased vs residualized scores on identical folds."""
    from sklearn.pipeline import Pipeline

    stems = [s for s in frame["stems"] if s in ai_scores]
    X_full, kept = DB.build_matrix(stems, ai_scores, DIMENSIONS, features)
    if len(kept) < 10:
        return {"skipped": f"only {len(kept)} papers with complete scores and features"}
    idx = {s: i for i, s in enumerate(frame["stems"])}
    y = np.asarray([frame["accepted"][idx[s]] for s in kept])

    n_scores = len(DIMENSIONS)
    X_biased = X_full[:, :n_scores]

    def residual_pipeline(model_factory):
        return Pipeline([("residualize", DB.LinguisticResidualizer(n_scores=n_scores)),
                         ("model", model_factory())])

    out = evaluate_arms(
        {"biased": (X_biased, None), "debias_residual": (X_full, residual_pipeline)},
        y, base="biased")
    out["bias_reduction"] = DB.residual_feature_correlation(
        X_full, n_scores, DB.LinguisticResidualizer(n_scores=n_scores))
    out["rating_threshold"] = rating_threshold_auc(
        [ai_scores[s].get("rating") for s in kept], y)
    return out


def _print_headline(result: dict) -> None:
    gap = result["ai_vs_human_gap"]
    print(f"\n[bias_audit] n={result['n_papers']} · target={result['target']}")
    print("  feature                        r(AI)      r(human)   Δ      Steiger q")
    for row in sorted(gap["features"],
                      key=lambda r: -(abs(r["steiger"].get("delta") or 0))):
        d = row["steiger"].get("delta")
        q = row["steiger"].get("q")
        print(f"  {FEATURE_LABELS[row['feature']]:<30} "
              f"{fmt_num(row['r_ai']['value']):>8}  {fmt_num(row['r_human']['value']):>9}  "
              f"{fmt_num(d, 2, signed=True):>6}  {fmt_num(q, 3):>8}")
    cs = result["critical_statement"]
    print(f"  critical-topic keywords vs AI score:    {fmt_estimate(cs['keyword_vs_ai'])}")
    print(f"  critical-topic keywords vs human score: {fmt_estimate(cs['keyword_vs_human'])}")


#: Below this |Δr| a feature moves our score and the human score about equally, so it is
#: carrying real signal rather than a style artifact.
SIGNAL_GAP_THRESHOLD = 0.15


def _residualization_note(result: dict) -> str:
    """Explain the residual arm's outcome using the gap test that motivated it.

    A feature the humans respond to as strongly as we do is not a bias — projecting it out
    removes signal. This says which of the pre-registered features fall in that category,
    so a bad outcome is diagnosed rather than merely reported.
    """
    gaps = {r["feature"]: (r["steiger"].get("delta"), r["r_ai"]["value"], r["r_human"]["value"])
            for r in result["ai_vs_human_gap"]["features"]}
    signal, biased = [], []
    for feature in DB.PREREGISTERED_FEATURES:
        delta, r_ai, r_hu = gaps.get(feature, (None, None, None))
        if delta is None:
            continue
        line = (f"`{feature}` (r_AI {fmt_num(r_ai)}, r_human {fmt_num(r_hu)}, "
                f"Δ {fmt_num(delta, 3, signed=True)})")
        (signal if abs(delta) < SIGNAL_GAP_THRESHOLD else biased).append(line)

    parts = [
        "The residualized features were **pre-registered** from LLM-REVal's Table 7 rather "
        "than selected from our own correlations — with ~17 training rows, picking features "
        "that happen to correlate here would fit noise. The gap test above is what tells us "
        "whether that pre-registration was right for *this* pipeline:"
    ]
    if signal:
        parts.append("- Moves our score and the human score about equally, so it is **signal, "
                     "not bias** — residualizing it removes information: " + "; ".join(signal))
    if biased:
        parts.append("- Moves our score materially more than the human score, so it is a "
                     "**candidate bias** worth removing: " + "; ".join(biased))
    if signal:
        parts.append("That is the most likely explanation for any drop in classifier accuracy "
                     "below: the transform is projecting out a legitimate quality signal along "
                     "with the style. The principled next step is to residualize only features "
                     "whose AI-vs-human gap is materially non-zero — which needs the full "
                     "corpus, since at n=22 no gap is distinguishable from zero after "
                     "correction.")
    return "\n".join(parts)


def render_report(result: dict, args, run_id: str) -> str:
    gap = result["ai_vs_human_gap"]
    gap_rows = [
        [FEATURE_LABELS[r["feature"]],
         fmt_estimate(r["r_ai"]), fmt_estimate(r["r_human"]),
         fmt_num(r["steiger"].get("delta"), 3, signed=True),
         fmt_num(r["steiger"].get("q"), 3)]
        for r in sorted(gap["features"], key=lambda r: -(abs(r["steiger"].get("delta") or 0)))
    ]

    cs = result["critical_statement"]
    bin_rows = [[label, b["n"], fmt_estimate(b["ai"], digits=2),
                 fmt_estimate(b["human"], digits=2), fmt_estimate(b["sentiment"], digits=3)]
                for label, b in cs["bins"].items()]

    parts = [
        generated_banner("experiments.p03_e2_style_bias_check.run"),
        f"# LLM-REVal bias audit — run `{run_id}`",
        "Prior work: *LLM-REVal: Can We Trust LLM Reviewers Yet?* (ICLR 2026 submission). "
        "Tests whether our reviewer's scores track writing style rather than merit, and "
        "whether it penalizes papers that foreground risk, bias or limitations.",
        "## The test",
        "A raw correlation between a style feature and our score is not evidence of bias — "
        "clearer papers really are better. What makes it bias is moving **our** score more "
        "than it moves the **human** score on the same papers. Both are measured; the "
        "reported quantity is the gap, tested with Steiger's method for dependent "
        "correlations (the two share the feature variable).",
        f"## Linguistic-feature gap (target: `{gap['target']}`)",
        md_table(["feature", "r (AI)", "r (human)", "Δ", "Steiger q"], gap_rows,
                 align=["l", "r", "r", "r", "r"]),
        f"AI and human scores themselves correlate at {fmt_estimate(gap['r_ai_human'])}.",
        "## Critical-statement probe",
        cs["note"],
        md_table(["negative keywords in abstract", "n", "AI score", "human score",
                  "abstract sentiment"], bin_rows, align=["l", "r", "r", "r", "r"]),
        "\n".join([
            f"- keywords vs AI score: {fmt_estimate(cs['keyword_vs_ai'])}",
            f"- keywords vs human score: {fmt_estimate(cs['keyword_vs_human'])}",
            f"- keywords vs abstract sentiment: {fmt_estimate(cs['keyword_vs_sentiment'])}",
            f"- keywords vs AI score, controlling for sentiment: "
            f"{fmt_estimate(cs['keyword_vs_ai_controlling_sentiment'])}",
        ]),
    ]

    clf = result.get("classifier")
    if clf and "skipped" not in clf:
        ref = clf["_reference"]
        rows = []
        for arm in ("biased", "debias_residual"):
            entry = clf.get(arm)
            if not entry:
                continue
            perm = entry.get("permutation") or {}
            for model in ("logreg", "rforest"):
                paired = (entry.get("paired_vs_base") or {}).get(model)
                rows.append([arm, model,
                             fmt_estimate(entry[model]["accuracy"], digits=3),
                             fmt_estimate(entry[model]["macro_f1"], digits=3),
                             fmt_num(perm.get("p"), 3) if model == perm.get("model") else "—",
                             fmt_estimate(paired, digits=3, signed=True) if paired else "—"])
        br = clf["bias_reduction"]
        parts += [
            "## De-biasing and the acceptance classifier",
            "Residualization is fitted **inside** each CV fold. Fitting it on all papers and "
            "then cross-validating leaks the test folds' score-style relationship into "
            "training and manufactures an improvement that would not survive on new data.",
            _residualization_note(result),
            md_table(["arm", "model", "accuracy", "macro F1", "perm. p", "paired Δ vs biased"],
                     rows, align=["l", "l", "r", "r", "r", "r"]),
            f"- majority baseline: **{ref['majority_baseline']:.3f}** "
            f"({ref['n_accept']} accept / {ref['n_reject']} reject)",
            f"- single-feature AI-rating AUC: "
            f"**{fmt_num((clf.get('rating_threshold') or {}).get('auc'), 3)}**",
            f"- mean |r| between style features and scores: "
            f"{fmt_num(br['mean_abs_r_before'], 3)} → {fmt_num(br['mean_abs_r_after'], 3)} "
            f"(reduction {fmt_num(br['reduction'], 3)})",
            f"- {ref['caveat']}",
        ]

    parts += ["## Statistical power",
              f"{result['power']['note']} {result['power']['guidance']}"]
    return join_sections(parts)


if __name__ == "__main__":
    raise SystemExit(main())
