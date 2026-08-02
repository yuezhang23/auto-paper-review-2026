"""Render the human ‖ AI parallel view, one markdown file per paper.

**Layout, and why it is not one wide table.** The obvious reading of "show them in
parallel" is an N-column table, but that fails on this data: reviews here run 2–8k
characters, GFM cells cannot contain blank lines or lists, four or five columns squeeze to
unreadable slivers, and each cell collapses to a single enormous source line so every
re-render produces a whole-cell diff. So:

- Tables are used only where cells are genuinely short — the scorecard, the per-issue
  coverage matrix, the dimension deltas, the index.
- Long prose is stacked in blocks with an identical sub-heading skeleton in a fixed order,
  so scanning one heading down the file compares the same field across reviewers and arms,
  and every bullet stays its own diffable line.
- **The truly parallel view is the issue-by-issue section**, where a human concern and each
  arm's matching quote sit adjacent. That is the comparison the user asked for, and no
  table of prose can show it.

Highlighting is an ASCII badge plus the verified quote by default, since ``<mark>`` renders
in some markdown viewers and not others; ``--html-mark`` additionally emits an annotated
copy of the AI review with verified spans wrapped.

Makes no LLM calls — pure function of the cached judgements, so layout iteration is free.

    python -m experiments.p01_e1_issue_coverage.render --arms pipeline human_holdout
"""
from __future__ import annotations

import argparse
from typing import Sequence

from experiments.p01_e1_issue_coverage import store
from experiments.p01_e1_issue_coverage.metrics import load_coverage, load_issues
from experiments.common.corpus import DIMENSION_LABELS, DIMENSIONS, Corpus, PaperRecord
from experiments.common.corpus import add_corpus_args, corpus_from_args
from experiments.common.mdfmt import (
    COVERED, EXTRA, MISSED, UNVERIFIED, annotate_spans, blockquote, bullets, details,
    esc_cell, fmt_num, generated_banner, join_sections, md_table, numbered,
)

MODULE = "experiments.p01_e1_issue_coverage.render"


def _pct(covered, total) -> str:
    return "—" if not total else f"{covered / total * 100:.0f}% ({covered}/{total})"


def _scorecard(paper: PaperRecord, issues: dict, cov: dict[str, dict], arms: Sequence[str]) -> str:
    by_id = {i["issue_id"]: i for i in issues.get("issues", [])}
    rows = []
    for arm in arms:
        payload = cov.get(arm, {}).get(paper.stem)
        if payload is None:
            rows.append([arm, "—", "—", "not run", "—", "—", "—", "—"])
            continue
        cov_major = cov_minor = tot_major = tot_minor = 0
        for j in payload.get("judgements", []):
            sev = by_id.get(j["issue_id"], {}).get("severity")
            if sev == "major":
                tot_major += 1
                cov_major += int(j["label"] == 1)
            else:
                tot_minor += 1
                cov_minor += int(j["label"] == 1)
        st = payload.get("stats", {})
        rating = payload.get("rating")
        delta = (rating - paper.average_rating
                 if rating is not None and paper.average_rating is not None else None)
        rev = payload.get("reverse", {}).get("stats", {})
        rows.append([
            f"`{arm}`",
            fmt_num(rating, 0) if rating is not None else "—",
            fmt_num(delta, 2, signed=True),
            _pct(st.get("n_covered", 0), st.get("n_issues", 0)),
            _pct(cov_major, tot_major),
            _pct(cov_minor, tot_minor),
            f"{1 - cov_major / tot_major:.0%}" if tot_major else "—",
            f"{rev.get('n_extra', 0)}/{rev.get('n_ai_items', 0)}",
        ])
    return md_table(
        ["arm", "rating", "Δ vs human", "overall", "major", "minor", "critical miss", "extra"],
        rows, align=["l", "r", "r", "r", "r", "r", "r", "r"])


def _human_blocks(paper: PaperRecord) -> str:
    out = []
    for r in paper.human_reviews:
        meta = [f"rating {fmt_num(r.rating, 0)}/10"]
        if r.confidence is not None:
            meta.append(f"confidence {fmt_num(r.confidence, 0)}")
        for name, value in (("soundness", r.soundness), ("presentation", r.presentation),
                            ("contribution", r.contribution)):
            if value is not None:
                meta.append(f"{name} {fmt_num(value, 0)}")
        body = [f"### Human · {r.label} — {' · '.join(meta)}"]
        body.append("#### Summary\n" + (r.summary.strip() or "_(none)_"))
        body.append("#### Strengths\n" + (r.strengths.strip() or "_(none)_"))
        body.append("#### Weaknesses\n" + (r.weaknesses.strip() or "_(none)_"))
        body.append("#### Questions\n" + (r.questions.strip() or "_(none)_"))
        out.append("\n\n".join(body))
    return "\n\n".join(out)


def _arm_blocks(paper: PaperRecord, cov: dict[str, dict], arms: Sequence[str],
                *, html_mark: bool) -> str:
    """Each arm's review, with covered items badged by the issue they matched."""
    out = []
    for arm in arms:
        payload = cov.get(arm, {}).get(paper.stem)
        if payload is None:
            continue
        review = payload.get("_structured")
        if review is None:
            continue

        # issue id -> verified quote, so a bullet can be badged with what it matched.
        matched: list[tuple[str, str]] = [
            (j["issue_id"], j["evidence_span"])
            for j in payload.get("judgements", [])
            if j["label"] == 1 and j.get("evidence_verified") and j.get("evidence_span")
        ]
        extras = {m["ai_item_id"]: m for m in payload.get("reverse", {}).get("mappings", [])
                  if m.get("extra_kind") not in (None, "not_extra")}

        meta = [f"rating {fmt_num(payload.get('rating'), 0)}/10"]
        if payload.get("confidence") is not None:
            meta.append(f"confidence {fmt_num(payload['confidence'], 0)}")
        head = f"### AI · `{arm}` — {' · '.join(meta)}"

        body = [head, "#### Summary\n" + (review.get("summary", "").strip() or "_(none)_")]
        body.append("#### Strengths\n" + bullets(review.get("strengths") or []))
        body.append("#### Weaknesses\n" + _badged_bullets(
            review.get("weaknesses") or [], matched, extras, offset=0))
        n_weak = len(review.get("weaknesses") or [])
        body.append("#### Questions\n" + _badged_bullets(
            review.get("questions") or [], matched, extras, offset=n_weak, numbered_items=True))

        if html_mark:
            body.append(details("annotated review text (verified matches highlighted)",
                                _annotated(review, matched)))
        out.append("\n\n".join(body))
    return "\n\n".join(out)


def _badged_bullets(items, matched, extras, *, offset: int, numbered_items: bool = False) -> str:
    """Prefix each item with the issue it covered, or mark it as an extra concern."""
    from experiments.p01_e1_issue_coverage.textmatch import contains

    lines = []
    for idx, text in enumerate(items):
        label = f"A{offset + idx + 1}"
        badges = [f"{COVERED}`{iid}`" for iid, span in matched if contains(span, text)]
        if label in extras:
            badges.append(f"{EXTRA}`{label}` _(extra · {extras[label]['extra_kind']})_")
        prefix = " ".join(badges)
        marker = f"{len(lines) + 1}." if numbered_items else "-"
        lines.append(f"{marker} {prefix + ' ' if prefix else ''}{text}")
    return "\n".join(lines) if lines else "_(none)_"


def _annotated(review: dict, matched: Sequence[tuple[str, str]]) -> str:
    from experiments.p01_e1_issue_coverage.textmatch import locate
    from experiments.common.review_md import review_text_for_judge

    text = review_text_for_judge(review)
    spans = []
    for issue_id, quote in matched:
        ok, start, end = locate(quote, text)
        if ok:
            spans.append((start, end, f"<mark title='{issue_id}'>", "</mark>"))
    return annotate_spans(text, spans)


def _issue_sections(paper: PaperRecord, issues: dict, cov: dict[str, dict],
                    arms: Sequence[str]) -> str:
    out = []
    for issue in issues.get("issues", []):
        iid = issue["issue_id"]
        header = (f"### {iid} · **{issue['severity']}** · {issue['category']} — raised by "
                  + ", ".join(issue["raised_by"]))
        block = [header, blockquote(issue["statement"])]
        if issue.get("detail"):
            block.append(f"_{issue['detail']}_")

        rows, evidence, any_covered = [], [], False
        for arm in arms:
            payload = cov.get(arm, {}).get(paper.stem)
            if payload is None:
                rows.append([f"`{arm}`", "—", "not run"])
                continue
            j = next((x for x in payload.get("judgements", []) if x["issue_id"] == iid), None)
            if j is None:
                rows.append([f"`{arm}`", "—", "not judged"])
                continue
            if j["label"] == 1:
                any_covered = True
                mark = COVERED if j.get("evidence_verified") else f"{COVERED}{UNVERIFIED}"
                if j.get("evidence_span"):
                    note = ("" if j.get("evidence_verified")
                            else "  \n_(quote could not be located verbatim — shown, not highlighted)_")
                    evidence.append(f"**`{arm}`** {mark}\n"
                                    + blockquote(f'"{j["evidence_span"]}"') + note)
            else:
                mark = MISSED
            rows.append([f"`{arm}`", mark, j.get("reason", "")])
        block.append(md_table(["arm", "covered", "judge's reasoning"], rows,
                              align=["l", "c", "l"]))
        block.extend(evidence)
        if not any_covered and issue["severity"] == "major":
            block.append("**MISS — no arm covered this major issue.**")

        quotes = [q for q in issue.get("quotes", []) if q.get("text")]
        if quotes:
            body = "\n".join(
                f"- **{q['reviewer']}** — \"{q['text']}\""
                + ("" if q.get("verified") else f" {UNVERIFIED} _(not located verbatim)_")
                for q in quotes)
            block.append(details(f"human quotes ({len(quotes)})", body))
        out.append("\n\n".join(block))
    return "\n\n".join(out)


def _extras_table(paper: PaperRecord, cov: dict[str, dict], arms: Sequence[str]) -> str:
    rows = []
    for arm in arms:
        payload = cov.get(arm, {}).get(paper.stem)
        for m in (payload or {}).get("reverse", {}).get("mappings", []):
            if m.get("extra_kind") in (None, "not_extra"):
                continue
            rows.append([f"`{arm}`", m["ai_item_id"], m["text"], m["extra_kind"]])
    if not rows:
        return "_No arm raised a concern outside the human list._"
    return md_table(["arm", "#", "concern", "kind"], rows)


def _dimension_table(paper: PaperRecord, cov: dict[str, dict], arms: Sequence[str]) -> str:
    human = paper.human_dimension_scores()
    arm_scores = {arm: (cov.get(arm, {}).get(paper.stem) or {}).get("_dimension_scores")
                  for arm in arms}
    if human is None and not any(arm_scores.values()):
        return ""
    headers = ["dimension", "human"]
    for arm in arms:
        if arm_scores.get(arm):
            headers += [arm, "Δ"]
    rows = []
    for dim in DIMENSIONS:
        h = human.get(dim) if human else None
        row = [DIMENSION_LABELS[dim], h if h is not None else "—"]
        for arm in arms:
            scores = arm_scores.get(arm)
            if not scores:
                continue
            v = scores.get(dim)
            row += [v if v is not None else "—",
                    fmt_num(v - h, 0, signed=True) if (v is not None and h is not None) else "—"]
        rows.append(row)
    return md_table(headers, rows, align=["l"] + ["r"] * (len(headers) - 1))


def render_paper(paper: PaperRecord, issues: dict, cov: dict[str, dict],
                 arms: Sequence[str], *, html_mark: bool = False) -> str:
    stats = issues.get("stats", {})
    ratings = " · ".join(f"{r.label} {fmt_num(r.rating, 0)}" for r in paper.human_reviews)
    header_rows = [
        ["decision", f"**{paper.decision}**"],
        ["human average rating", f"**{fmt_num(paper.average_rating, 2)}** ({ratings})"],
        ["human reviewers", len(paper.human_reviews)],
        ["canonical issues",
         f"{stats.get('n_issues', 0)} ({stats.get('n_major', 0)} major / "
         f"{stats.get('n_minor', 0)} minor)"],
        ["arms", " · ".join(f"`{a}`" for a in arms)],
    ]

    parts = [
        generated_banner(MODULE),
        f"# {paper.stem} · {paper.title}",
        md_table(["", ""], header_rows),
        "## Coverage scorecard",
        _scorecard(paper, issues, cov, arms),
        "## Reviews",
        "_Every block uses the same sub-headings in the same order — scan one heading down "
        "the file to compare the same field across reviewers and arms._",
        _human_blocks(paper),
        _arm_blocks(paper, cov, arms, html_mark=html_mark),
        "## Issue-by-issue alignment",
        _issue_sections(paper, issues, cov, arms),
        "## Concerns raised by an arm that no human raised",
        _extras_table(paper, cov, arms),
    ]
    dims = _dimension_table(paper, cov, arms)
    if dims:
        parts += ["## Dimension scores",
                  "_human ← `human_ds.json` (reviews mapped onto the 7 dimensions)._", dims]

    meta = issues.get("_meta", {})
    parts.append(f"<sub>issues prompt v{meta.get('prompt_version', '?')} · "
                 f"strict binary coverage · quotes verified against the source text</sub>")
    return join_sections(parts)


def render_index(corpus: Corpus, issues_by_stem: dict, cov: dict[str, dict],
                 arms: Sequence[str]) -> str:
    headers = ["paper", "decision", "human", "issues"]
    for arm in arms:
        headers += [f"{arm} overall", f"{arm} major"]
    headers.append("")

    rows = []
    totals = {arm: [0, 0, 0, 0] for arm in arms}   # covered, total, covered_major, total_major
    for paper in corpus:
        issues = issues_by_stem.get(paper.stem, {})
        by_id = {i["issue_id"]: i for i in issues.get("issues", [])}
        row = [paper.stem, paper.decision, fmt_num(paper.average_rating, 2),
               issues.get("stats", {}).get("n_issues", 0)]
        for arm in arms:
            payload = cov.get(arm, {}).get(paper.stem)
            if payload is None:
                row += ["—", "—"]
                continue
            c = t = cm = tm = 0
            for j in payload.get("judgements", []):
                t += 1
                c += int(j["label"] == 1)
                if by_id.get(j["issue_id"], {}).get("severity") == "major":
                    tm += 1
                    cm += int(j["label"] == 1)
            totals[arm] = [totals[arm][0] + c, totals[arm][1] + t,
                           totals[arm][2] + cm, totals[arm][3] + tm]
            row += [_pct(c, t), _pct(cm, tm)]
        row.append(f"[→]({paper.stem}.md)")
        rows.append(row)

    total_issues = sum(issues_by_stem.get(p.stem, {}).get("stats", {}).get("n_issues", 0)
                       for p in corpus)
    n_accept = sum(1 for p in corpus if p.accepted)
    footer = [f"**all {len(corpus)}**", f"{n_accept}A/{len(corpus) - n_accept}R", "",
              f"**{total_issues}**"]
    for arm in arms:
        c, t, cm, tm = totals[arm]
        footer += [f"**{_pct(c, t)}**", f"**{_pct(cm, tm)}**"]
    footer.append("")
    rows.append(footer)

    return join_sections([
        generated_banner(MODULE),
        f"# Human ↔ AI review alignment — {len(corpus)} papers",
        "Strict binary issue coverage (DeepReviewer 2.0 protocol): each concern the human "
        "committee raised is marked covered only when an arm raises the same concern with "
        "concrete semantic overlap. Missing arm output counts as uncovered.",
        md_table(headers, rows),
        "_Per-arm percentages here are descriptive. For arm-vs-arm claims use the **paired** "
        "deltas in `../metrics/alignment_metrics.json` — independent intervals at this sample "
        "size overlap even when the paired difference does not._",
    ])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_corpus_args(parser)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--reviews-dir", nargs="*", default=None, metavar="ARM=DIR",
                        help="Where each arm's reviews live, e.g. "
                             "pipeline=experiments/results/baseline/<run>/reviews. "
                             "Not needed for a human_holdout arm.")
    parser.add_argument("--html-mark", action="store_true",
                        help="Also emit an annotated review with <mark> around verified spans.")
    args = parser.parse_args(argv)

    corpus = corpus_from_args(args)
    issues_by_stem = load_issues(corpus)
    cov = {arm: load_coverage(arm, corpus) for arm in args.arms}

    # Coverage artifacts hold judgements, not review text; re-read the reviews to render them.
    _attach_reviews(corpus, cov, args.arms, parse_reviews_dirs(args.arms, args.reviews_dir))

    store.SIDEBYSIDE_DIR.mkdir(parents=True, exist_ok=True)
    written = 0
    for paper in corpus:
        issues = issues_by_stem.get(paper.stem)
        if issues is None:
            print(f"  [{paper.stem}] no issue list; skipping")
            continue
        text = render_paper(paper, issues, cov, args.arms, html_mark=args.html_mark)
        (store.SIDEBYSIDE_DIR / f"{paper.stem}.md").write_text(text, encoding="utf-8", newline="\n")
        written += 1

    (store.SIDEBYSIDE_DIR / "README.md").write_text(
        render_index(corpus, issues_by_stem, cov, args.arms), encoding="utf-8", newline="\n")
    print(f"\n[alignment/render] {written} papers + index → {store.SIDEBYSIDE_DIR}")
    return 0


def _attach_reviews(corpus: Corpus, cov: dict[str, dict], arms: Sequence[str],
                    reviews_dirs: dict[str, "Path"]) -> None:
    """Load each arm's structured review into the coverage payloads, in memory only.

    The coverage artifacts store judgements, not the review text, so the renderer re-reads
    the reviews from the arm's own directory. An arm with no directory (the human holdout,
    which reconstructs its candidate from the corpus) is handled by its loader.
    """
    from experiments.common.arms import HumanHoldoutArm, PipelineReviewArm, StructuredJsonArm

    for arm in arms:
        directory = reviews_dirs.get(arm)
        if directory is None:
            loader = HumanHoldoutArm(name=arm)
        elif any(directory.glob("*.json")):
            loader = StructuredJsonArm(name=arm, reviews_dir=directory)
        else:
            loader = PipelineReviewArm(name=arm, reviews_dir=directory)
        for paper in corpus:
            payload = cov.get(arm, {}).get(paper.stem)
            if payload is None:
                continue
            try:
                loaded = loader.load(paper)
            except Exception:
                continue
            payload["_structured"] = loaded.structured
            payload["_dimension_scores"] = loaded.dimension_scores


def parse_reviews_dirs(arms: Sequence[str], specs: Sequence[str] | None) -> dict[str, "Path"]:
    """``["pipeline=path/to/reviews", ...]`` → ``{arm: Path}``.

    Arms whose name starts with ``human_holdout`` need no directory: that candidate is
    reconstructed from the corpus itself.
    """
    from pathlib import Path

    out: dict[str, Path] = {}
    for spec in specs or ():
        if "=" not in spec:
            raise SystemExit(f"--reviews-dir expects arm=path, got {spec!r}")
        arm, _, path = spec.partition("=")
        out[arm] = Path(path)
    missing = [a for a in arms if a not in out and not a.startswith("human_holdout")]
    if missing:
        raise SystemExit(
            f"no --reviews-dir given for {missing}; pass e.g. "
            f"--reviews-dir {missing[0]}=experiments/results/baseline/<run>/reviews")
    return out


if __name__ == "__main__":
    raise SystemExit(main())
