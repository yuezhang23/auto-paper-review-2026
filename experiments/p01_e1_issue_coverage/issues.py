"""Step 1 — the canonical issue list, extracted once per paper from the human reviews.

This is the reference the coverage judge scores every arm against. It is deliberately
*arm-independent*: adding a fourth candidate system later costs zero extra extraction calls.

Two things the code does that the model is not trusted with:

- **Issue ids.** Assigned here as ``I01…In`` in returned order. Asking a model for stable
  unique ids invites duplicates and drift; echoing ours back is checkable.
- **Quote verification.** Every quote is checked against the reviewer's actual text. A quote
  that cannot be found is kept but flagged, and the rate is reported as protocol health —
  a model that starts paraphrasing shows up as a number rather than as quietly wrong output.

    python -m experiments.p01_e1_issue_coverage.issues --limit 2      # inspect before spending on all 22
    python -m experiments.p01_e1_issue_coverage.issues
"""
from __future__ import annotations

import argparse
import concurrent.futures
import sys
from typing import Sequence

from experiments.p01_e1_issue_coverage import store
from experiments.p01_e1_issue_coverage.schemas import ISSUE_CATEGORIES, ISSUE_LIST_TOOL, PROMPT_VERSIONS
from experiments.p01_e1_issue_coverage.textmatch import contains as quote_found
from experiments.common.corpus import Corpus, PaperRecord, add_corpus_args, corpus_from_args
from experiments.common.llm import call_tool_json

SYSTEM = """\
You are compiling the official concern list for one paper from its peer reviews.

You are a transcriber, not a reviewer. Your output must be traceable to what the reviewers
actually wrote. Do not add concerns of your own, do not soften or strengthen a concern, and
do not judge whether a concern is fair.

Method:
1. Read every reviewer's weaknesses and questions.
2. Group concerns that are the same underlying issue even when worded differently — "no
   n-gram baseline", "the trivial overlap detector is missing" and "the comparison set is
   incomplete" are ONE issue raised by three reviewers.
3. Keep genuinely different concerns separate, even within one reviewer's text. A reviewer
   listing five weaknesses usually raises five issues.
4. For each issue write a statement specific enough to be checked against another review:
   name the section, table, baseline, dataset, metric, claim or assumption involved.
5. Mark severity from how the reviewer treats it. A concern that drives their rating or that
   they call blocking is major; a typo, a wording nit, a missing citation, or a
   nice-to-have extra experiment is minor. When a reviewer's own framing is ambiguous, use
   their rating and confidence as a tie-breaker: low ratings usually indicate major concerns.
6. Also collect the strengths the reviewers credited, as short praise statements.

Every quote must be copied verbatim from the reviewer text you were given."""

USER_TEMPLATE = """\
Paper: {title}

{reviews}

Compile the canonical issue list and the praise list for this paper using the
submit_canonical_issues tool. Merge duplicate concerns across reviewers and record every
reviewer who raised each one."""


def format_reviews_for_extraction(paper: PaperRecord, *, exclude: Sequence[str] = ()) -> str:
    """Render the committee, one labelled block per reviewer.

    ``exclude`` drops reviewers from the reference set — used by the human-holdout arm, so
    the held-out reviewer's own text is not part of the list they are scored against.
    """
    blocks = []
    for review in paper.human_reviews:
        if review.label in exclude:
            continue
        header = f"=== Reviewer {review.label} ==="
        meta = []
        for name, value in (("rating", review.rating), ("confidence", review.confidence),
                            ("soundness", review.soundness), ("presentation", review.presentation),
                            ("contribution", review.contribution)):
            if value is not None:
                meta.append(f"{name}={value:g}")
        if meta:
            header += "\n(" + ", ".join(meta) + ")"
        body = review.text() or "(no text)"
        blocks.append(f"{header}\n{body}")
    return "\n\n".join(blocks)


def verify_quote(quote: str, haystack: str) -> bool:
    """Is this quote really in the reviewer's text?

    Tolerant of presentational drift (stripped markdown, straightened quotes, a flattened
    bullet list) but not of paraphrase — see :mod:`experiments.p01_e1_issue_coverage.textmatch`.
    """
    return quote_found(quote, haystack)


def build_issue_list(
    paper: PaperRecord,
    vendor,
    *,
    exclude_reviewers: Sequence[str] = (),
    max_tokens: int = 16000,
) -> dict:
    """One LLM call → the canonical issue list for this paper.

    ``max_tokens`` is generous: a 5-reviewer paper yields ~15 issues each carrying several
    verbatim quotes, and a truncated response is the single most common failure here.
    """
    reviews_blob = format_reviews_for_extraction(paper, exclude=exclude_reviewers)
    raw = call_tool_json(
        vendor, ISSUE_LIST_TOOL,
        SYSTEM,
        USER_TEMPLATE.format(title=paper.title or f"paper {paper.stem}", reviews=reviews_blob),
        max_tokens=max_tokens,
        label=f"issues[{paper.stem}]",
    )
    return _postprocess(raw, paper, exclude_reviewers=exclude_reviewers)


def _postprocess(raw: dict, paper: PaperRecord, *, exclude_reviewers: Sequence[str]) -> dict:
    """Assign ids, validate reviewer labels and categories, verify quotes."""
    valid_labels = {r.label for r in paper.human_reviews if r.label not in set(exclude_reviewers)}
    text_by_label = {r.label: r.text() for r in paper.human_reviews}

    issues, quote_total, quote_ok = [], 0, 0
    for i, item in enumerate(raw.get("issues") or [], 1):
        raised_by = [lbl for lbl in (item.get("raised_by") or []) if lbl in valid_labels]
        if not raised_by:
            # The model attributed the concern to nobody we know; keep it but attribute it
            # to the whole committee rather than dropping a real concern.
            raised_by = sorted(valid_labels)
        category = item.get("category")
        quotes = []
        for q in item.get("quotes") or []:
            reviewer = q.get("reviewer", "")
            text = (q.get("text") or "").strip()
            if not text:
                continue
            quote_total += 1
            verified = verify_quote(text, text_by_label.get(reviewer, ""))
            if not verified:
                # Reviewer attribution can slip even when the quote is real; check the rest.
                for lbl in valid_labels:
                    if verify_quote(text, text_by_label.get(lbl, "")):
                        reviewer, verified = lbl, True
                        break
            quote_ok += int(verified)
            quotes.append({"reviewer": reviewer, "text": text, "verified": verified})

        issues.append({
            "issue_id": f"I{i:02d}",
            "statement": (item.get("statement") or "").strip(),
            "detail": (item.get("detail") or "").strip(),
            "severity": "major" if item.get("severity") == "major" else "minor",
            "category": category if category in ISSUE_CATEGORIES else "other",
            "raised_by": raised_by,
            "quotes": quotes,
        })

    praise = []
    for j, item in enumerate(raw.get("praise") or [], 1):
        raised_by = [lbl for lbl in (item.get("raised_by") or []) if lbl in valid_labels]
        praise.append({
            "praise_id": f"P{j:02d}",
            "statement": (item.get("statement") or "").strip(),
            "category": item.get("category") if item.get("category") in ISSUE_CATEGORIES else "other",
            "raised_by": raised_by or sorted(valid_labels),
        })

    n_major = sum(1 for i in issues if i["severity"] == "major")
    return {
        "stem": paper.stem,
        "title": paper.title,
        "decision": paper.decision,
        "average_rating": paper.average_rating,
        "reviewers": sorted(valid_labels),
        "excluded_reviewers": list(exclude_reviewers),
        "issues": issues,
        "praise": praise,
        "stats": {
            "n_issues": len(issues),
            "n_major": n_major,
            "n_minor": len(issues) - n_major,
            "n_praise": len(praise),
            "quote_verified_rate": (quote_ok / quote_total) if quote_total else None,
            "n_quotes": quote_total,
        },
    }


def reverify(paper: PaperRecord, payload: dict) -> dict:
    """Recompute the quote ``verified`` flags in place — **no LLM call**.

    Verification is pure post-processing, so improving the matcher must not cost a rerun of
    the extraction. Returns the updated payload with refreshed ``stats``.
    """
    text_by_label = {r.label: r.text() for r in paper.human_reviews}
    valid = set(text_by_label) - set(payload.get("excluded_reviewers") or ())
    total = ok = 0
    for issue in payload.get("issues") or []:
        for quote in issue.get("quotes") or []:
            total += 1
            text = quote.get("text", "")
            verified = verify_quote(text, text_by_label.get(quote.get("reviewer", ""), ""))
            if not verified:
                for label in valid:
                    if verify_quote(text, text_by_label.get(label, "")):
                        quote["reviewer"], verified = label, True
                        break
            quote["verified"] = verified
            ok += int(verified)
    payload.setdefault("stats", {})
    payload["stats"]["quote_verified_rate"] = (ok / total) if total else None
    payload["stats"]["n_quotes"] = total
    return payload


def load_or_build(
    paper: PaperRecord,
    vendor,
    *,
    exclude_reviewers: Sequence[str] = (),
    variant: str = "",
    force: bool = False,
) -> dict:
    """Cached issue list. Recomputes only when the reviews or the prompt version change.

    ``variant`` namespaces the artifact — used for the held-out-reviewer reference set.
    """
    reviews_blob = format_reviews_for_extraction(paper, exclude=exclude_reviewers)
    meta = store.make_meta(kind="issues", prompt_version=PROMPT_VERSIONS["issues"],
                           inputs={"reviews": reviews_blob, "title": paper.title},
                           excluded_reviewers=list(exclude_reviewers))
    path = store.issues_path(paper.stem, variant)
    if not force:
        cached = store.load_if_fresh(path, meta)
        if cached:
            return cached
    return store.save(path, build_issue_list(paper, vendor, exclude_reviewers=exclude_reviewers), meta)


def build_all(
    corpus: Corpus,
    vendor,
    *,
    workers: int = 6,
    force: bool = False,
    exclude_by_stem: dict[str, Sequence[str]] | None = None,
) -> dict[str, dict]:
    exclude_by_stem = exclude_by_stem or {}
    out: dict[str, dict] = {}

    def work(paper: PaperRecord):
        return paper.stem, load_or_build(
            paper, vendor, exclude_reviewers=exclude_by_stem.get(paper.stem, ()), force=force)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for future in concurrent.futures.as_completed([pool.submit(work, p) for p in corpus]):
            try:
                stem, payload = future.result()
            except Exception as exc:  # noqa: BLE001
                print(f"  issue extraction failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            out[stem] = payload
            s = payload["stats"]
            rate = s["quote_verified_rate"]
            verified = f", quotes verified {rate:.0%}" if rate is not None else ""
            print(f"  [{stem}] {s['n_issues']} issues "
                  f"({s['n_major']} major / {s['n_minor']} minor), "
                  f"{s['n_praise']} praise{verified}")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_corpus_args(parser)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true", help="Recompute even when cached.")
    parser.add_argument("--reverify-only", action="store_true",
                        help="Re-check quote verification against cached issue lists. No LLM calls.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    corpus = corpus_from_args(args)

    if args.reverify_only:
        rates = []
        for paper in corpus:
            path = store.issues_path(paper.stem)
            payload = store.load(path)
            if payload is None:
                print(f"  [{paper.stem}] no cached issue list; skipping", file=sys.stderr)
                continue
            before = payload["stats"].get("quote_verified_rate")
            payload = reverify(paper, payload)
            after = payload["stats"]["quote_verified_rate"]
            store.save(path, {k: v for k, v in payload.items() if k != "_meta"},
                       payload.get("_meta", {}))
            rates.append(after)
            arrow = "" if before is None or after is None else f"  ({before:.0%} → {after:.0%})"
            print(f"  [{paper.stem}] quotes verified {after:.0%}{arrow}"
                  if after is not None else f"  [{paper.stem}] no quotes")
        if rates:
            print(f"\n[alignment/issues] re-verified {len(rates)} papers · "
                  f"mean {sum(rates) / len(rates):.1%} (0 LLM calls)")
        return 0

    if args.dry_run:
        print(f"Would extract issue lists for {len(corpus)} papers — 1 LLM call each, "
              f"cached and shared by every arm.")
        return 0

    from review_pipeline.infra.clients import PipelineClients
    vendor = PipelineClients.build().vendor("review")

    print(f"\n[alignment/issues] {len(corpus)} papers · {vendor.describe()}")
    results = build_all(corpus, vendor, workers=args.workers, force=args.force)

    total = sum(r["stats"]["n_issues"] for r in results.values())
    major = sum(r["stats"]["n_major"] for r in results.values())
    rates = [r["stats"]["quote_verified_rate"] for r in results.values()
             if r["stats"]["quote_verified_rate"] is not None]
    verified = f" · mean quote-verified {sum(rates) / len(rates):.1%}" if rates else ""
    print(f"\n[alignment/issues] {len(results)}/{len(corpus)} papers · "
          f"{total} issues ({major} major){verified}")
    print(f"  → {store.ISSUES_DIR}")
    return 0 if len(results) == len(corpus) else 2


if __name__ == "__main__":
    raise SystemExit(main())
