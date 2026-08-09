"""The per-paper Novelty Verification & Related-Work Matrix.

DeepReviewer 2.0's appendix shows the artifact this reproduces: a table whose columns are
*Claim ID | Author Contribution Claim | Key Evidence Papers | Novelty Verdict Tag | Why |
Confidence | Required Repositioning*, preceded by the extracted claims with their verbatim
author text, source hint, core mechanism and claimed gain.

The point of rendering it in full, rather than the aggregate counts the run report shows, is
that **a novelty verdict is only checkable if both sides are quoted.** "C01: anticipated by
P14" is an assertion. "C01 claims X, quoting the paper; P14's abstract says Y, quoted; the
task/dataset/metric booleans are true/true/false; therefore Y covers X under a partially
matched setting" is an argument a reader can reject. Everything here is read from the stored
gate JSON — no API calls, and nothing is recomputed, so the file always shows exactly what
the judge was given and what it returned.

One file per paper under ``results/p01_e2_novelty_gate/matrix/``.
"""
from __future__ import annotations

from pathlib import Path

from experiments.common import RESULTS_ROOT
from experiments.common.mdfmt import (blockquote, bullets, generated_banner, join_sections,
                                      md_table)

MATRIX_DIR = RESULTS_ROOT / "p01_e2_novelty_gate" / "matrix"

#: Human-facing names for the four tags. The raw values stay in the JSON.
TAG_LABEL = {
    "supported": "✅ supported",
    "partially_overlapping": "◐ partially overlapping",
    "substantially_overlapped": "⛔ substantially overlapped",
    "unclear": "◻ unclear",
}

TAG_MEANING = {
    "supported": "no directly comparable prior work in the pool covers this claim's core "
                 "mechanism under a matched setting",
    "partially_overlapping": "comparable work overlaps, but a residual novelty axis remains",
    "substantially_overlapped": "comparable prior work already covers the core mechanism "
                                "under a matched setting",
    "unclear": "the evidence was insufficient or contradictory — a statement about the "
               "candidate pool, not about the paper",
}


def _gate_marks(comparison: dict) -> str:
    def mark(key: str) -> str:
        return "✓" if comparison.get(key) else "✗"
    return (f"task {mark('task_match')} · data {mark('dataset_match')} · "
            f"metric {mark('metric_match')}")


def render_paper(payload: dict) -> str:
    """One paper's full matrix, from its stored gate record."""
    stem = payload.get("stem", "?")
    claims = {c["claim_id"]: c for c in payload.get("claims", {}).get("claims", [])}
    verdicts = payload.get("verdicts", {}).get("verdicts", [])
    by_candidate = {c["candidate_id"]: c for c in payload.get("candidates", [])}
    setting = payload.get("setting") or {}
    pool = payload.get("pool") or {}
    support = payload.get("support") or {}

    # ── the target's own setting: the left half of every comparability decision ──
    setting_block = md_table(["", ""], [
        ["task", setting.get("task") or "_(not extracted)_"],
        ["datasets / benchmarks", ", ".join(setting.get("datasets") or []) or "—"],
        ["primary metric", setting.get("primary_metric") or "—"],
        ["baselines it runs against",
         ", ".join(setting.get("compared_against") or []) or "—"],
    ], align=["l", "l"])

    # ── the summary matrix, DeepReviewer's appendix columns ──
    rows = []
    for verdict in verdicts:
        claim = claims.get(verdict["claim_id"], {})
        evidence = ", ".join(f"`{cid}`" for cid in verdict.get("evidence_ids") or []) or "—"
        rows.append([
            verdict["claim_id"],
            claim.get("claim", "")[:120] + ("…" if len(claim.get("claim", "")) > 120 else ""),
            evidence,
            TAG_LABEL.get(verdict["verdict"], verdict["verdict"]),
            verdict.get("confidence") or "—",
            (verdict.get("required_repositioning") or "—")[:100]
            + ("…" if len(verdict.get("required_repositioning") or "") > 100 else ""),
        ])
    matrix = md_table(["claim", "contribution claim", "key evidence", "verdict", "confidence",
                       "required repositioning"], rows) if rows else "_(no claims)_"

    # ── claim by claim, with both sides quoted in full ──
    details = []
    for verdict in verdicts:
        cid = verdict["claim_id"]
        claim = claims.get(cid, {})
        tag = verdict["verdict"]
        parts = [
            f"### {cid} — {TAG_LABEL.get(tag, tag)}",
            f"_{TAG_MEANING.get(tag, '')}_",
            f"**The claim** ({claim.get('claim_type')}, {claim.get('strength')}), "
            f"from {claim.get('source_hint') or 'the paper'}"
            + ("" if claim.get("quote_verified", True)
               else " — ⚠️ this quote could not be found verbatim in the markdown"),
            blockquote(claim.get("quote") or "(no quote recorded)"),
            bullets([
                f"**Restated:** {claim.get('claim') or '—'}",
                f"**Core mechanism:** {claim.get('core_mechanism') or '—'}",
                f"**Claimed gain:** {claim.get('claimed_gain') or '—'}",
                f"**Setting:** {claim.get('setting') or '—'}",
            ]),
        ]

        comparisons = verdict.get("comparisons") or []
        if comparisons:
            parts.append(f"**Weighed against {len(comparisons)} candidate"
                         f"{'s' if len(comparisons) != 1 else ''}** "
                         f"({verdict.get('n_comparable', 0)} passed all three gate criteria):")
            for comparison in comparisons:
                meta = by_candidate.get(comparison["candidate_id"], {})
                header = (f"`{comparison['candidate_id']}` **{meta.get('title') or '(untitled)'}** "
                          f"— {meta.get('published') or 'date unknown'}"
                          + (" · **a baseline this paper runs against**"
                             if meta.get("is_baseline") else ""))
                parts.append(header)
                parts.append(blockquote(comparison.get("candidate_quote")
                                        or "(no quote recorded)"))
                parts.append(bullets([
                    f"**What it does:** {comparison.get('does_what') or '—'}",
                    f"**Comparability:** {_gate_marks(comparison)}",
                    f"**Covers the core mechanism:** "
                    f"{'yes' if comparison.get('covers_core_mechanism') else 'no'}",
                ]))
        else:
            parts.append("_No candidate in the pool was close enough to weigh against this "
                         "claim, which is why the verdict is `unclear` rather than "
                         "`supported`._")

        if verdict.get("reasoning"):
            parts += ["**Reasoning**", blockquote(verdict["reasoning"])]
        if verdict.get("residual_novelty"):
            parts += [f"**Residual novelty:** {verdict['residual_novelty']}"]
        if verdict.get("required_repositioning"):
            parts += [f"**Required repositioning:** {verdict['required_repositioning']}"]
        parts.append(f"**Confidence:** {verdict.get('confidence') or '—'}")
        details.append("\n\n".join(p for p in parts if p))

    # ── everything the pool did with candidates that were not used as evidence ──
    background = payload.get("verdicts", {}).get("background_only") or []
    background_md = md_table(
        ["candidate", "title", "why it is not overlap evidence"],
        [[f"`{b['candidate_id']}`",
          (by_candidate.get(b["candidate_id"], {}).get("title") or "—")[:80],
          b.get("why_not_comparable", "—")] for b in background]) if background else \
        "_(none — every weighed candidate either passed the gate or was not close enough " \
        "to weigh)_"

    excluded = payload.get("excluded_later") or []
    excluded_md = md_table(
        ["published", "title", "source"],
        [[e.get("published") or "?", (e.get("title") or "—")[:90], e.get("source") or "—"]
         for e in excluded]) if excluded else "_(none)_"

    value = support.get("novelty_support")
    counts = support.get("counts", {})
    headline = (f"**{support.get('n_claims', 0)} claims** · "
                f"{counts.get('supported', 0)} supported, "
                f"{counts.get('partially_overlapping', 0)} partially overlapping, "
                f"{counts.get('substantially_overlapped', 0)} substantially overlapped, "
                f"{counts.get('unclear', 0)} unclear · "
                + ("**novelty support n/a** — no claim could be decided against this pool"
                   if value is None else f"**novelty support {value:.2f}** over "
                                         f"{support.get('n_decided', 0)} decided claims"))

    return join_sections([
        generated_banner("experiments.p01_e2_novelty_gate.matrix"),
        f"# Novelty verification — paper `{stem}`",
        f"*{payload.get('title') or 'untitled'}*",
        headline,
        "## The target's experimental setting",
        "_Candidates are compared against this. All three criteria — task, dataset, primary "
        "metric — must match for a candidate to count as overlap evidence._",
        setting_block,
        "## Related-work matrix",
        matrix,
        "## Claim by claim",
        "_Both sides quoted, so a verdict can be rejected on the evidence rather than taken "
        "on trust._",
        *details,
        "## Background context",
        "_Topically related work that failed the comparability gate. Recorded, never counted "
        "as overlap evidence — the distinction DeepReviewer 2.0 draws explicitly._",
        background_md,
        f"## Excluded as published after {pool.get('cutoff', 'the cutoff')}",
        "_A work published after the target was submitted cannot have anticipated it. Listed "
        "because \"we found overlap but it postdates you\" is still information._",
        excluded_md,
        "## Pool composition",
        bullets([
            f"{pool.get('n_kept', 0)} candidates weighed, from {pool.get('n_total', 0)} "
            f"resolved",
            f"{pool.get('n_baselines', 0)} are baselines the paper runs against "
            f"({pool.get('n_baselines_found', 0)} of "
            f"{pool.get('n_baselines_sought', 0)} sought were located in the References)",
            f"{pool.get('n_retrieved', 0)} from pipeline retrieval, "
            f"{pool.get('n_cited', 0)} from the paper's own citations",
            f"{pool.get('n_excluded_later', 0)} excluded as published after "
            f"{pool.get('cutoff', '?')}",
            f"{pool.get('n_undated', 0)} kept despite an unresolvable publication date",
        ]),
    ])


def write_all(gate: dict[str, dict], out_dir: Path | None = None) -> list[Path]:
    """Every paper's matrix. ``out_dir`` scopes them to a judge other than the default one —
    ``ingest.py`` writes a DeepReviewer run's matrices beside, not over, the API judge's."""
    from experiments.common.envelope import write_text_atomic

    written = []
    for stem, payload in sorted(gate.items()):
        path = (out_dir or MATRIX_DIR) / f"{stem}.md"
        write_text_atomic(path, render_paper(payload))
        written.append(path)
    return written
