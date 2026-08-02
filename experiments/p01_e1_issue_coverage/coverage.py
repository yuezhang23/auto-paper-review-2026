"""Step 2 — the strict binary coverage judge.

For each canonical human issue: does this candidate review raise the same concern? Label 1
only on concrete semantic overlap. Missing candidate output counts as uncovered while
staying in the denominator, per DeepReviewer 2.0's strict policy — a system that declines to
answer must not score better than one that answers badly.

The post-validation is what makes the output trustworthy enough to render as highlighting:

- **Id-set repair.** The returned ids must equal the ids we sent. Missing ones are injected
  as ``label=0`` (strict policy: ∅ → uncovered), duplicates keep the first verdict, and both
  are counted as ``judge_repairs`` so a degrading judge is visible rather than silent.
- **Verbatim verification.** A ``label=1`` must come with a quote that actually occurs in
  the candidate review. Exact match first, then a fuzzy fallback for whitespace and
  punctuation drift. If the quote cannot be located the *label stands* — the protocol judges
  semantics, not quoting — but nothing gets highlighted, and ``evidence_verified_rate`` is
  reported. Below roughly 0.85 the judge prompt needs work, not the results.

    python -m experiments.p01_e1_issue_coverage.coverage --arm pipeline --reviews-dir <dir> --limit 2
"""
from __future__ import annotations

import argparse
import concurrent.futures
import sys
from pathlib import Path
from typing import Any, Sequence

from experiments.p01_e1_issue_coverage import store, textmatch
from experiments.p01_e1_issue_coverage.schemas import COVERAGE_TOOL, EXTRA_ISSUE_TOOL, PROMPT_VERSIONS
from experiments.common.arms import ArmLoader, ArmReview, HumanHoldoutArm, PipelineReviewArm, StructuredJsonArm
from experiments.common.corpus import Corpus, PaperRecord, add_corpus_args, corpus_from_args
from experiments.common.llm import call_tool_json
from experiments.common.review_md import ai_concern_items, review_text_for_judge

#: Issues per judge call. Papers here dedupe to ~10-18 issues, so this rarely splits.
MAX_ISSUES_PER_CALL = 20
#: Minimum fraction of a quote that must be found verbatim in the candidate review.
QUOTE_MATCH_RATIO = 0.90

COVERAGE_SYSTEM = """\
You are auditing whether a candidate peer review covers the concerns a human review
committee raised about the same paper.

Apply a strict binary policy. Label 1 only when the candidate clearly raises the SAME
concern with concrete semantic overlap — the same missing baseline, the same unsupported
claim, the same unclear definition. Label 0 when the concern is absent, when the candidate
only gestures at the general topic, or when it makes a related but different point.
"Discusses experiments" does not cover "no n-gram overlap baseline". A generic request for
"more experiments" does not cover a specific missing ablation.

Judge only from the issue description and the candidate review text in front of you. Do not
use outside knowledge about the paper. Do not reward the candidate for being well written,
thorough, or confident — only for covering these specific concerns.

When you label 1 you must quote the candidate review verbatim. Copy the span
character-for-character; do not paraphrase it, do not clean it up, and do not stitch
together text from two different places."""

COVERAGE_USER = """\
Paper: {title}

=== CANONICAL ISSUES RAISED BY THE HUMAN COMMITTEE ===
{issues}

=== CANDIDATE REVIEW TO AUDIT ===
{candidate}

For every issue id listed above, decide coverage using the submit_issue_coverage tool.
Return each issue id exactly once, in the order given."""

REVERSE_SYSTEM = """\
You are checking which concerns in a candidate peer review are NOT in the human committee's
concern list.

For each candidate concern, find the canonical issue it corresponds to, using the same
strict standard: only a concrete semantic match counts, not a shared topic. If nothing
matches, the concern is "extra" — the candidate raised something the humans did not — and
you must classify what kind of extra it is.

Being extra is not automatically bad. A specific, checkable concern the humans missed is
valuable; an unsupported assertion or a comment that could be pasted into any review is not.
Distinguish them honestly."""

REVERSE_USER = """\
Paper: {title}

=== CANONICAL HUMAN ISSUES ===
{issues}

=== CONCERNS RAISED BY THE CANDIDATE REVIEW ===
{ai_items}

Map every candidate concern with the submit_extra_issue_mapping tool. Return each
ai_item_id exactly once."""


def locate_span(span: str, haystack: str) -> tuple[bool, int | None, int | None]:
    """Find ``span`` in the candidate review; ``(verified, start, end)`` in original offsets.

    Delegates to the shared matcher so the coverage judge and the issue extractor apply the
    same standard for "quoted verbatim".
    """
    return textmatch.locate(span, haystack, ratio=QUOTE_MATCH_RATIO)


def format_issues_for_judge(issues: Sequence[dict]) -> str:
    lines = []
    for issue in issues:
        lines.append(f"[{issue['issue_id']}] ({issue['severity']}, {issue['category']}) "
                     f"{issue['statement']}\n    {issue['detail']}")
    return "\n".join(lines)


def _chunks(items: Sequence[Any], size: int) -> list[Sequence[Any]]:
    return [items[i:i + size] for i in range(0, len(items), size)] or [[]]


def judge_coverage(
    paper: PaperRecord,
    issues: Sequence[dict],
    arm_review: ArmReview,
    vendor,
    *,
    max_tokens: int = 8000,
) -> dict:
    """Forward direction: human issue → covered by the candidate?"""
    candidate_text = review_text_for_judge(arm_review.structured or {})
    raw_judgements: list[dict] = []
    assessments: list[str] = []

    for chunk in _chunks(list(issues), MAX_ISSUES_PER_CALL):
        if not chunk:
            continue
        payload = call_tool_json(
            vendor, COVERAGE_TOOL, COVERAGE_SYSTEM,
            COVERAGE_USER.format(title=paper.title or paper.stem,
                                 issues=format_issues_for_judge(chunk),
                                 candidate=candidate_text),
            max_tokens=max_tokens, label=f"coverage[{paper.stem}/{arm_review.arm}]",
        )
        raw_judgements.extend(payload.get("judgements") or [])
        if payload.get("overall_assessment"):
            assessments.append(payload["overall_assessment"].strip())

    return _repair_and_verify(issues, raw_judgements, candidate_text,
                              overall_assessment=" ".join(assessments))


def _repair_and_verify(issues, raw_judgements, candidate_text, *, overall_assessment) -> dict:
    by_id: dict[str, dict] = {}
    duplicates = 0
    for item in raw_judgements:
        issue_id = str(item.get("issue_id", "")).strip()
        if issue_id in by_id:
            duplicates += 1          # first verdict wins
            continue
        by_id[issue_id] = item

    judgements, injected, verified_count, covered = [], 0, 0, 0
    for issue in issues:
        issue_id = issue["issue_id"]
        item = by_id.get(issue_id)
        if item is None:
            injected += 1
            judgements.append({
                "issue_id": issue_id, "label": 0,
                "reason": "judge omitted this issue; strict policy counts it as uncovered",
                "evidence_span": "", "evidence_verified": False,
                "span_start": None, "span_end": None, "repaired": True,
            })
            continue
        label = 1 if item.get("label") in (1, "1", True) else 0
        span = (item.get("evidence_span") or "").strip() if label == 1 else ""
        verified, start, end = locate_span(span, candidate_text) if span else (False, None, None)
        verified_count += int(verified)
        covered += label
        judgements.append({
            "issue_id": issue_id, "label": label,
            "reason": (item.get("reason") or "").strip(),
            "evidence_span": span, "evidence_verified": verified,
            "span_start": start, "span_end": end, "repaired": False,
        })

    n_labelled_1 = sum(1 for j in judgements if j["label"] == 1)
    return {
        "judgements": judgements,
        "overall_assessment": overall_assessment,
        "stats": {
            "n_issues": len(issues),
            "n_covered": covered,
            "judge_repairs": injected + duplicates,
            "n_injected": injected,
            "n_duplicates": duplicates,
            "n_evidence_verified": verified_count,
            "evidence_verified_rate": (verified_count / n_labelled_1) if n_labelled_1 else None,
        },
    }


def judge_extra(
    paper: PaperRecord,
    issues: Sequence[dict],
    arm_review: ArmReview,
    vendor,
    *,
    max_tokens: int = 6000,
) -> dict:
    """Reverse direction: candidate concern → matched to a human issue, or extra?"""
    items = ai_concern_items(arm_review.structured or {})
    if not items:
        return {"mappings": [], "stats": {"n_ai_items": 0, "n_extra": 0, "extra_kinds": {}}}

    listing = "\n".join(f"[{label}] {text}" for label, text in items)
    payload = call_tool_json(
        vendor, EXTRA_ISSUE_TOOL, REVERSE_SYSTEM,
        REVERSE_USER.format(title=paper.title or paper.stem,
                            issues=format_issues_for_judge(issues), ai_items=listing),
        max_tokens=max_tokens, label=f"reverse[{paper.stem}/{arm_review.arm}]",
    )

    valid_ids = {i["issue_id"] for i in issues}
    by_item = {str(m.get("ai_item_id", "")).strip(): m for m in (payload.get("mappings") or [])}

    mappings, extra_kinds, n_extra = [], {}, 0
    for label, text in items:
        m = by_item.get(label, {})
        matched = str(m.get("matched_issue_id") or "").strip()
        if matched not in valid_ids:
            matched = ""
        kind = m.get("extra_kind") or ("not_extra" if matched else "plausible_new_concern")
        if matched:
            kind = "not_extra"
        else:
            n_extra += 1
            extra_kinds[kind] = extra_kinds.get(kind, 0) + 1
        mappings.append({
            "ai_item_id": label, "text": text,
            "reason": (m.get("reason") or "").strip(),
            "matched_issue_id": matched, "extra_kind": kind,
            "repaired": label not in by_item,
        })

    return {"mappings": mappings,
            "stats": {"n_ai_items": len(items), "n_extra": n_extra, "extra_kinds": extra_kinds}}


def run_paper_arm(
    paper: PaperRecord,
    issue_payload: dict,
    arm_review: ArmReview,
    vendor,
    *,
    reverse: bool = True,
    force: bool = False,
) -> dict:
    """Cached coverage for one (paper, arm). Missing candidate output → all-zero, in-denominator."""
    issues = issue_payload.get("issues") or []
    meta = store.make_meta(
        kind="coverage", prompt_version=PROMPT_VERSIONS["coverage"],
        inputs={"issues": [i["issue_id"] + i["statement"] for i in issues],
                "candidate": arm_review.review_md, "reverse": reverse},
        arm=arm_review.arm, reverse=reverse,
    )
    path = store.coverage_path(arm_review.arm, paper.stem)
    if not force:
        cached = store.load_if_fresh(path, meta)
        if cached:
            return cached

    if not arm_review.ok:
        payload = {
            "stem": paper.stem, "arm": arm_review.arm, "status": arm_review.status,
            "judgements": [
                {"issue_id": i["issue_id"], "label": 0,
                 "reason": f"candidate review {arm_review.status}; strict policy counts as uncovered",
                 "evidence_span": "", "evidence_verified": False,
                 "span_start": None, "span_end": None, "repaired": True}
                for i in issues
            ],
            "overall_assessment": "",
            "stats": {"n_issues": len(issues), "n_covered": 0, "judge_repairs": 0,
                      "n_injected": 0, "n_duplicates": 0, "n_evidence_verified": 0,
                      "evidence_verified_rate": None},
            "reverse": {"mappings": [], "stats": {"n_ai_items": 0, "n_extra": 0, "extra_kinds": {}}},
            "rating": None,
        }
        return store.save(path, payload, meta)

    forward = judge_coverage(paper, issues, arm_review, vendor)
    reverse_payload = (judge_extra(paper, issues, arm_review, vendor) if reverse
                       else {"mappings": [], "stats": {"n_ai_items": 0, "n_extra": 0,
                                                       "extra_kinds": {}, "skipped": True}})
    payload = {
        "stem": paper.stem, "arm": arm_review.arm, "status": arm_review.status,
        **forward,
        "reverse": reverse_payload,
        "rating": arm_review.rating,
        "confidence": arm_review.confidence,
    }
    return store.save(path, payload, meta)


#: Namespace for the held-out-reviewer reference lists.
HOLDOUT_VARIANT = "_holdout"


def issue_payload_for(paper: PaperRecord, loader: ArmLoader, vendor, *, force: bool = False) -> dict:
    """The reference issue list this arm should be judged against.

    Ordinary arms use the shared list built from the whole committee. The human-holdout arm
    gets its own list built from the *remaining* reviewers — judging a held-out reviewer
    against a reference that contains their own text would be circular and would report a
    ceiling of ~100%.
    """
    if isinstance(loader, HumanHoldoutArm):
        from experiments.p01_e1_issue_coverage import issues as issues_mod
        held_out = loader.held_out_label(paper)
        if held_out is None:
            raise ValueError(f"paper {paper.stem} has too few reviewers for a holdout arm")
        return issues_mod.load_or_build(paper, vendor, exclude_reviewers=(held_out,),
                                        variant=HOLDOUT_VARIANT, force=force)

    payload = store.load(store.issues_path(paper.stem))
    if payload is None:
        raise FileNotFoundError(
            f"no issue list for paper {paper.stem}; run "
            f"`python -m experiments.p01_e1_issue_coverage.issues` first")
    return payload


def run_arm(
    corpus: Corpus,
    loader: ArmLoader,
    vendor,
    *,
    reverse: bool = True,
    workers: int = 6,
    force: bool = False,
) -> dict[str, dict]:
    """Judge every paper for one arm. Requires the issue lists to exist already."""
    results: dict[str, dict] = {}

    def work(paper: PaperRecord):
        issue_payload = issue_payload_for(paper, loader, vendor, force=force)
        return paper.stem, run_paper_arm(paper, issue_payload, loader.load(paper), vendor,
                                         reverse=reverse, force=force)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(work, p) for p in corpus]
        for future in concurrent.futures.as_completed(futures):
            try:
                stem, payload = future.result()
            except Exception as exc:  # noqa: BLE001
                print(f"  coverage failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            results[stem] = payload
            s = payload["stats"]
            print(f"  [{stem}] {s['n_covered']}/{s['n_issues']} covered, "
                  f"{payload['reverse']['stats']['n_extra']} extra, "
                  f"repairs={s['judge_repairs']}")
    return results


def build_loader(args) -> ArmLoader:
    if args.arm_kind == "human_holdout":
        return HumanHoldoutArm(name=args.arm, which=args.holdout_reviewer)
    if args.arm_kind == "structured_json":
        return StructuredJsonArm(name=args.arm, reviews_dir=args.reviews_dir)
    return PipelineReviewArm(name=args.arm, reviews_dir=args.reviews_dir,
                             scores_json=args.scores_json)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_corpus_args(parser)
    parser.add_argument("--arm", required=True, help="Arm name (becomes the results subdirectory).")
    parser.add_argument("--arm-kind", default="pipeline_review_md",
                        choices=["pipeline_review_md", "structured_json", "human_holdout"])
    parser.add_argument("--reviews-dir", type=Path, default=None,
                        help="Directory of <stem>.md (or <stem>.json) candidate reviews.")
    parser.add_argument("--scores-json", type=Path, default=None,
                        help="Optional {stem: DimensionScores} for the dimension table.")
    parser.add_argument("--holdout-reviewer", default="last",
                        choices=["last", "lowest_confidence"])
    parser.add_argument("--no-reverse", action="store_true",
                        help="Skip the reverse pass (halves the cost, loses the extra-rate metric).")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.arm_kind != "human_holdout" and args.reviews_dir is None:
        parser.error("--reviews-dir is required unless --arm-kind human_holdout")

    corpus = corpus_from_args(args)
    calls = len(corpus) * (1 if args.no_reverse else 2)
    if args.dry_run:
        print(f"Would judge {len(corpus)} papers for arm '{args.arm}' — ~{calls} LLM calls.")
        return 0

    from review_pipeline.infra.clients import PipelineClients
    vendor = PipelineClients.build().vendor("review")

    print(f"\n[alignment/coverage] arm={args.arm} · {len(corpus)} papers · {vendor.describe()}")
    results = run_arm(corpus, build_loader(args), vendor,
                      reverse=not args.no_reverse, workers=args.workers, force=args.force)

    total = sum(r["stats"]["n_issues"] for r in results.values())
    covered = sum(r["stats"]["n_covered"] for r in results.values())
    repairs = sum(r["stats"]["judge_repairs"] for r in results.values())
    rates = [r["stats"]["evidence_verified_rate"] for r in results.values()
             if r["stats"]["evidence_verified_rate"] is not None]
    verified = f" · evidence verified {sum(rates) / len(rates):.1%}" if rates else ""
    pooled = f"{covered / total:.1%}" if total else "n/a"
    print(f"\n[alignment/coverage] {len(results)}/{len(corpus)} papers · "
          f"pooled coverage {pooled} ({covered}/{total}) · "
          f"repairs {repairs}{verified}")
    print(f"  → {store.COVERAGE_DIR / args.arm}")
    return 0 if len(results) == len(corpus) else 2


if __name__ == "__main__":
    raise SystemExit(main())
