"""Rendering. Deterministic by construction, so re-rendering unchanged inputs produces no diff.

No timestamps in the body — they live in ``manifest.json`` — fixed ordering everywhere, and no
re-wrapping. That is a repo convention and it is load-bearing here: the loop re-renders the
gold-set report on every run, and a diff that is always non-empty is a diff nobody reads.
"""
from __future__ import annotations

from typing import Sequence

from novelty_rag.bench import HEADLINE_METRIC, K_VALUES
from novelty_rag.core import mdfmt as md


def _pct(value) -> str:
    return "—" if value is None else f"{100 * float(value):.1f}%"


def goldset_report(summary: dict, records: dict[str, dict], config: dict) -> str:
    """The oracle's own report: how big it is, and what it had to throw away."""
    adm = {s: r for s, r in records.items() if r.get("admissibility", {}).get("admitted")}

    overview = md.md_table(
        ["", "count"],
        [
            ["papers mined", summary["n_papers"]],
            ["**admitted**", f"**{summary['n_admitted']}**"],
            ["dropped", summary["n_dropped"]],
            ["retrieval targets", summary["n_retrieval_targets"]],
            ["**scoop targets** (`absent`)", f"**{summary['n_scoop_targets']}**"],
        ],
    )

    split_rows = [[k, v] for k, v in sorted(summary["by_split"].items())]
    strata_rows = [[k, v] for k, v in sorted(summary["by_stratum"].items())]
    citation_rows = [
        [status, n] for status, n in sorted(summary["citation_split"]["by_status"].items())
    ]

    drops: dict[str, int] = {}
    for r in records.values():
        if not r.get("admissibility", {}).get("admitted"):
            reason = r["admissibility"]["drop_reason"] or "unknown"
            drops[reason] = drops.get(reason, 0) + 1
    drop_rows = [[k, v] for k, v in sorted(drops.items(), key=lambda kv: (-kv[1], kv[0]))]

    paper_rows = [
        [
            r["stem"], md.esc_cell(r["title"][:58]), r["stratum"], r["split"],
            r["admissibility"]["n_retrieval_targets"],
            r["admissibility"]["n_scoop_targets"],
            r["reference_quality"],
            ", ".join(r["revision_flags"]) or "—",
        ]
        for _, r in sorted(adm.items())
    ]

    flagged = [r for r in adm.values() if r["revision_flags"]]
    caveats = [
        "**The `absent` stratum is the only one that measures retrieval.** `named_in_body` "
        "targets are quarantined because the answer is already in the input the system reads — "
        "including appendices, which is where a revised submission puts the citations its "
        "reviewers asked for.",
        "**`unknown` is never folded into `absent`.** A bibliography the converter mangled "
        "would otherwise inflate the one stratum the headline is computed over.",
        f"**The headline is `{HEADLINE_METRIC}`**, a macro mean over papers — one paper with "
        "eight golds cannot outvote seven papers with one each.",
    ]
    if flagged:
        caveats.append(
            f"**{len(flagged)} paper(s) look like post-review revisions** "
            f"({', '.join(sorted(r['stem'] for r in flagged))}): several reviewer-named works "
            "are discussed by name in the text. Their citation split is not trustworthy — check "
            "that the markdown is the *submitted* version, not the camera-ready."
        )

    return md.join_sections([
        md.generated_banner(__name__),
        "# The reviewer-grounded novelty oracle",
        "One paper is admitted when at least one work a reviewer named as prior art resolved to "
        "a real paper, could have predated the submission, and is not already discussed in the "
        "paper's own text. Everything else is recorded with its reason rather than dropped.",
        md.section("Size", overview),
        md.section("By split", md.md_table(["split", "papers"], split_rows)),
        md.section("By stratum", md.md_table(["stratum", "papers"], strata_rows)),
        md.section(
            "Where the named works sit",
            md.md_table(["citation status", "targets"], citation_rows)
            + "\n\n"
            + "`absent` is a genuine scoop; `cited_only` is a contextualization failure; "
              "`named_in_body` means retrieval is void.",
        ),
        md.section("Why papers were dropped", md.md_table(["reason", "papers"], drop_rows)
                   if drop_rows else "_None._"),
        md.section("Admitted papers", md.md_table(
            ["stem", "title", "stratum", "split", "targets", "scoops", "refs", "flags"],
            paper_rows,
        )),
        md.section("Reading this", md.bullets(caveats)),
        md.provenance(config),
    ])


def score_report(summary: dict, config: dict, *, label: str = "system") -> str:
    """One system run's numbers against the oracle."""
    rows = [[
        name,
        md.fmt_estimate(summary[name]),
    ] for name in (
        [f"recall_absent_at_{k}" for k in K_VALUES]
        + [f"recall_at_{k}" for k in K_VALUES]
        + ["edge_precision", "argument_recall"]
    ) if name in summary]

    per_paper = md.md_table(
        ["stem", "stratum", "scoops", "hit", "recall", "missed"],
        [
            [r["stem"], r["stratum"], r["n_scoop"], r["n_scoop_hit"], _pct(r["recall"]),
             md.esc_cell(", ".join(r["misses"][:3]) or "—")]
            for r in summary.get("per_paper") or []
        ],
    )

    channels = md.md_table(
        ["channel", "gold hits"],
        [[k, v] for k, v in (summary.get("channel_contribution") or {}).items()],
    ) if summary.get("channel_contribution") else "_No hits to attribute._"

    fw = summary.get("firewall") or {}
    firewall_block = (
        f"{md.HIT} No prompt contained gold-set content "
        f"({fw.get('n_prompts_inspected', 0)} inspected)."
        if not fw.get("n_hits")
        else f"{md.QUARANTINED} **{fw.get('n_quarantined_papers')} paper(s) quarantined** — "
             f"{fw.get('n_hits')} prompt(s) contained gold-set content. Their results are "
             f"withheld from every denominator: {', '.join(fw.get('quarantined', [])[:10])}."
    )

    return md.join_sections([
        md.generated_banner(__name__),
        f"# {label} against the novelty oracle",
        md.section("Metrics", md.md_table(["metric", "estimate"], rows) + "\n\n" + md.NOTATION_NOTE),
        md.section("Per paper", per_paper),
        md.section("Which channel found the golds", channels),
        md.section("Contamination firewall", firewall_block),
        md.provenance(config),
    ])


def dry_run_plan(corpus_size: int, todo: Sequence[str], cached: Sequence[str]) -> str:
    """What ``--dry-run`` prints. Exact call counts, because the loop prices against them."""
    return md.join_sections([
        "# Plan (no API calls made)",
        md.md_table(
            ["", "count"],
            [
                ["papers in corpus", corpus_size],
                ["already mined (cached)", len(cached)],
                ["**to mine**", f"**{len(todo)}**"],
                ["LLM calls", f"{len(todo)} (1 per paper)"],
                ["S2 requests", f"≤ {len(todo)} × targets — resolution is cached and free on a "
                                f"warm cache"],
            ],
        ),
        md.section("Papers to mine", ", ".join(todo) or "_none — everything is cached_"),
    ])
