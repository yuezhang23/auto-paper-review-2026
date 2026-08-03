"""Rank every concern raised about a paper by **how many independent sources raised it**.

The coverage metric answers "did this system find what the humans found". This answers a
different question the alignment data can also support: *which concerns about this paper are
accountable*, meaning several sources arrived at them separately. A concern four reviewers
and four systems all raise is a different object from one a single system raised once.

**A source is one collector of concerns**: each human reviewer (``R1``…``Rn``) and each
candidate system (``v0``, ``coreviewer4``, …). A concern's rank is the number of distinct
sources that raised it.

Two things make this more than a re-sort of the coverage table:

1. **Human-sourced concerns are flagged (★) and break ties upward.** The canonical issue
   list is human by construction, so inside it the flag would be vacuous — it only carries
   information because AI-only concerns are ranked in the *same* table. A concern three
   systems agree on but no reviewer raised is a genuinely different claim from one three
   reviewers raised, and the ranking has to be able to say so.
2. **AI-only concerns are given cross-arm identity.** The reverse pass in :mod:`.coverage`
   records that an arm raised something the humans did not, but each arm numbers its own
   concerns ``A1, A2, …`` with no relation to any other arm's. "Three systems raised the
   same extra concern" is therefore not answerable from the coverage artifacts, and one
   clustering call per paper is what makes it answerable. That call is cached.

Everything is traceable: each row carries, per source, the verbatim span that source wrote
and whether that span was located in the source text.

    python -m experiments.p01_e1_issue_coverage.consensus --arms v0 coreviewer2 coreviewer4 debias_prompt
"""
from __future__ import annotations

import argparse
import concurrent.futures
import sys
from typing import Sequence

from experiments.p01_e1_issue_coverage import store
from experiments.p01_e1_issue_coverage.metrics import load_coverage, load_issues
from experiments.p01_e1_issue_coverage.schemas import (
    EXTRA_CLUSTER_TOOL, ISSUE_CATEGORIES, PROMPT_VERSIONS,
)
from experiments.common.corpus import Corpus, PaperRecord, add_corpus_args, corpus_from_args
from experiments.common.envelope import RunEnvelope, write_text_atomic
from experiments.common.llm import call_tool_json
from experiments.common.mdfmt import (
    UNVERIFIED, blockquote, details, esc_cell, generated_banner, join_sections, md_table,
    provenance,
)

MODULE = "experiments.p01_e1_issue_coverage.consensus"

#: Arms whose reviews are treated as sources. ``human_holdout`` is deliberately absent: its
#: issue ids live in a different reference list (built without the held-out reviewer), so
#: its judgements cannot be joined to these rows — and that reviewer already appears as a
#: human source through ``raised_by``. Counting them twice would inflate exactly the rows
#: the ★ flag is supposed to distinguish.
DEFAULT_ARMS = ("v0_deepseek", "coreviewer2", "coreviewer4", "debias_prompt")

#: Extra kinds worth treating as a real concern. Boilerplate is still ranked — several arms
#: agreeing on a platitude is a finding about the arms — but it is labelled, never silently
#: mixed in with substantive agreement.
SUBSTANTIVE_KINDS = ("plausible_new_concern",)

CLUSTER_SYSTEM = """\
You are de-duplicating concerns that several automated reviewers raised about one paper.

Each concern is labelled and tagged with the system that wrote it. Different systems phrase
the same concern differently; your job is to decide which labels are the same concern.

Apply a strict standard, the same one used to judge coverage: two concerns match only when
they name the same specific problem — the same missing baseline, the same unsupported claim,
the same unclear definition. A shared topic is not a match. "The evaluation is narrow" and
"no ablation on the retriever" are different concerns even though both are about experiments.

Every label must appear in exactly one cluster. A concern only one system raised is a valid
cluster of one; do not force merges to make the list shorter."""

CLUSTER_USER = """\
Paper: {title}

=== CONCERNS RAISED BY THE CANDIDATE SYSTEMS, NONE OF WHICH THE HUMAN COMMITTEE RAISED ===
{items}

Group these labels with the submit_extra_clusters tool. Use every label exactly once."""


# ── step 1: cross-arm identity for the AI-only concerns ───────────────────────────

def collect_extras(coverage_by_arm: dict[str, dict], stem: str,
                   arms: Sequence[str]) -> list[dict]:
    """Every unmatched candidate concern for one paper, relabelled ``E01…En``.

    Labels are assigned here rather than reused from the per-arm ``A``-numbering, which is
    only unique within an arm. Ordering is by arm then by the arm's own item order, so the
    label set is deterministic for a fixed set of coverage artifacts.
    """
    out: list[dict] = []
    for arm in arms:
        payload = coverage_by_arm.get(arm, {}).get(stem)
        if not payload:
            continue
        for mapping in payload.get("reverse", {}).get("mappings", []):
            if mapping.get("matched_issue_id"):
                continue
            out.append({
                "label": f"E{len(out) + 1:02d}",
                "arm": arm,
                "ai_item_id": mapping.get("ai_item_id", ""),
                "text": (mapping.get("text") or "").strip(),
                "extra_kind": mapping.get("extra_kind") or "plausible_new_concern",
                "reason": (mapping.get("reason") or "").strip(),
            })
    return out


def cluster_extras(paper: PaperRecord, extras: Sequence[dict], vendor,
                   *, max_tokens: int = 8000) -> dict:
    """One call → clusters of labels that name the same concern. Repairs are counted."""
    if not extras:
        return {"clusters": [], "stats": {"n_extras": 0, "n_clusters": 0, "repairs": 0}}

    listing = "\n".join(f"[{e['label']}] ({e['arm']}) {e['text']}" for e in extras)
    raw = call_tool_json(
        vendor, EXTRA_CLUSTER_TOOL, CLUSTER_SYSTEM,
        CLUSTER_USER.format(title=paper.title or paper.stem, items=listing),
        max_tokens=max_tokens, label=f"extras[{paper.stem}]",
    )
    return _repair_clusters(raw, extras)


def _repair_clusters(raw: dict, extras: Sequence[dict]) -> dict:
    """Force the returned clusters to partition the label set exactly.

    Three failures are possible and all of them silently distort the ranking, so all three
    are repaired and counted: a hallucinated label would create a phantom source, a label
    placed in two clusters would double-count one, and an omitted label would drop a
    concern out of the table altogether.
    """
    by_label = {e["label"]: e for e in extras}
    seen: set[str] = set()
    clusters, hallucinated, duplicated = [], 0, 0

    for item in raw.get("clusters") or []:
        members = []
        for label in item.get("members") or []:
            label = str(label).strip()
            if label not in by_label:
                hallucinated += 1
                continue
            if label in seen:
                duplicated += 1
                continue
            seen.add(label)
            members.append(label)
        if not members:
            continue
        category = item.get("category")
        clusters.append({
            "members": members,
            "statement": (item.get("statement") or "").strip(),
            "detail": (item.get("detail") or "").strip(),
            "category": category if category in ISSUE_CATEGORIES else "other",
            "repaired": False,
        })

    orphans = [e for e in extras if e["label"] not in seen]
    for extra in orphans:
        # An omitted label becomes its own cluster, carrying the arm's own wording. Rank 1
        # is the conservative outcome: it claims no agreement that was not demonstrated.
        clusters.append({
            "members": [extra["label"]],
            "statement": _first_sentence(extra["text"]),
            "detail": extra["text"],
            "category": "other",
            "repaired": True,
        })

    # Deterministic order: widest agreement first, then by the earliest member label, so a
    # re-render of unchanged inputs is byte-identical.
    clusters.sort(key=lambda c: (-len({by_label[m]["arm"] for m in c["members"]}),
                                 min(c["members"])))
    for i, cluster in enumerate(clusters, 1):
        cluster["cluster_id"] = f"X{i:02d}"

    return {
        "clusters": clusters,
        "stats": {
            "n_extras": len(extras),
            "n_clusters": len(clusters),
            "repairs": hallucinated + duplicated + len(orphans),
            "n_hallucinated_labels": hallucinated,
            "n_duplicate_labels": duplicated,
            "n_orphan_labels": len(orphans),
        },
    }


def _first_sentence(text: str, limit: int = 200) -> str:
    text = " ".join((text or "").split())
    for stop in (". ", "; "):
        head, sep, _ = text.partition(stop)
        if sep and len(head) < limit:
            return head
    return text[:limit]


def load_or_cluster(paper: PaperRecord, extras: Sequence[dict], vendor,
                    *, force: bool = False) -> dict:
    meta = store.make_meta(
        kind="extras", prompt_version=PROMPT_VERSIONS["extras"],
        inputs=[(e["arm"], e["text"]) for e in extras],
    )
    path = store.extras_path(paper.stem)
    if not force:
        cached = store.load_if_fresh(path, meta)
        if cached:
            return cached
    return store.save(path, cluster_extras(paper, extras, vendor), meta)


# ── step 2: the ranked records ────────────────────────────────────────────────────

#: Major before minor before an AI-only concern, for tie-breaking only.
_SEVERITY_RANK = {"major": 0, "minor": 1}


def build_records(paper: PaperRecord, issues_payload: dict,
                  coverage_by_arm: dict[str, dict], clusters: dict,
                  arms: Sequence[str]) -> list[dict]:
    """Human issues and AI-only clusters as one list of source-attributed records."""
    records: list[dict] = []
    stem = paper.stem

    # Human committee issues: sources are the reviewers who raised it plus the arms whose
    # review the judge scored 1 against it.
    judged: dict[str, dict[str, dict]] = {}
    for arm in arms:
        payload = coverage_by_arm.get(arm, {}).get(stem) or {}
        judged[arm] = {j["issue_id"]: j for j in payload.get("judgements", [])}

    for issue in issues_payload.get("issues", []):
        quotes = {q.get("reviewer"): q for q in issue.get("quotes", [])}
        human_sources = [
            {"source": label, "kind": "human",
             "quote": (quotes.get(label) or {}).get("text", ""),
             "verified": bool((quotes.get(label) or {}).get("verified"))}
            for label in issue.get("raised_by", [])
        ]
        ai_sources = []
        for arm in arms:
            judgement = judged[arm].get(issue["issue_id"])
            if not judgement or judgement.get("label") != 1:
                continue
            ai_sources.append({
                "source": arm, "kind": "ai",
                "quote": judgement.get("evidence_span", ""),
                "verified": bool(judgement.get("evidence_verified")),
                "reason": judgement.get("reason", ""),
            })
        records.append(_finalize({
            "record_id": issue["issue_id"],
            "origin": "human_committee",
            "statement": issue.get("statement", ""),
            "detail": issue.get("detail", ""),
            "severity": issue.get("severity", "minor"),
            "category": issue.get("category", "other"),
            "extra_kinds": {},
        }, human_sources, ai_sources))

    # AI-only clusters: no human source by definition, which is the whole point of ranking
    # them here rather than in a separate appendix.
    extras_by_label = {e["label"]: e for e in collect_extras(coverage_by_arm, stem, arms)}
    for cluster in clusters.get("clusters", []):
        ai_sources, kinds = [], {}
        for label in cluster["members"]:
            extra = extras_by_label.get(label)
            if not extra:
                continue
            kinds[extra["extra_kind"]] = kinds.get(extra["extra_kind"], 0) + 1
            ai_sources.append({
                "source": extra["arm"], "kind": "ai", "quote": extra["text"],
                # The candidate's own words, taken from its own review: nothing to locate.
                "verified": True, "reason": extra["reason"],
                "extra_kind": extra["extra_kind"], "label": label,
            })
        records.append(_finalize({
            "record_id": cluster["cluster_id"],
            "origin": "ai_only",
            "statement": cluster["statement"],
            "detail": cluster["detail"],
            "severity": None,
            "category": cluster["category"],
            "extra_kinds": kinds,
            "cluster_repaired": cluster.get("repaired", False),
        }, [], ai_sources))

    records.sort(key=rank_key)
    for i, record in enumerate(records, 1):
        record["rank"] = i
    return records


def _finalize(base: dict, human_sources: list[dict], ai_sources: list[dict]) -> dict:
    """Attach the counted fields every consumer reads off a record."""
    arms_hit = sorted({s["source"] for s in ai_sources})
    n_human, n_ai = len(human_sources), len(arms_hit)
    return {
        **base,
        "human_sources": human_sources,
        "ai_sources": ai_sources,
        "n_human": n_human,
        "n_ai": n_ai,
        "n_sources": n_human + n_ai,
        "human_backed": n_human > 0,
        "corroboration": ("human+ai" if n_human and n_ai
                          else "human-only" if n_human else "ai-only"),
    }


def rank_key(record: dict) -> tuple:
    """Sources first, then human backing, then severity. Ties are broken deterministically.

    Human backing is a *tie-break*, not a multiplier. Weighting a human source at, say, 2×
    would put a number on relative credibility that nothing here measures; ordering equal
    counts in the humans' favour makes the same directional claim without inventing one.
    """
    return (-record["n_sources"], not record["human_backed"], -record["n_human"],
            -record["n_ai"], _SEVERITY_RANK.get(record.get("severity"), 2),
            record["record_id"])


def paper_summary(paper: PaperRecord, records: Sequence[dict], arms: Sequence[str]) -> dict:
    n_reviewers = len(paper.human_reviews)
    available = n_reviewers + len(arms)
    return {
        "stem": paper.stem,
        "title": paper.title,
        "decision": paper.decision,
        "n_reviewers": n_reviewers,
        "n_arms": len(arms),
        "n_sources_available": available,
        "n_records": len(records),
        "n_human_issues": sum(1 for r in records if r["origin"] == "human_committee"),
        "n_ai_only": sum(1 for r in records if r["origin"] == "ai_only"),
        "n_multi_source": sum(1 for r in records if r["n_sources"] > 1),
        "n_human_plus_ai": sum(1 for r in records if r["corroboration"] == "human+ai"),
        "n_unanimous": sum(1 for r in records if r["n_sources"] == available),
        "max_sources": max((r["n_sources"] for r in records), default=0),
    }


# ── step 3: rendering ─────────────────────────────────────────────────────────────

def _flag(record: dict) -> str:
    return "★" if record["human_backed"] else "·"


def _source_cell(record: dict) -> str:
    """Every source that raised this concern, humans first, in a table cell."""
    parts = [s["source"] for s in record["human_sources"]]
    parts += sorted({s["source"] for s in record["ai_sources"]})
    return ", ".join(parts) or "—"


def _kind_cell(record: dict) -> str:
    if record["origin"] == "human_committee":
        return record.get("severity") or "—"
    kinds = record.get("extra_kinds") or {}
    if not kinds:
        return "ai-only"
    return max(kinds.items(), key=lambda kv: kv[1])[0].replace("_", " ")


def ranked_table(records: Sequence[dict]) -> str:
    rows = []
    for record in records:
        rows.append([
            record["rank"], _flag(record), record["record_id"], record["n_sources"],
            record["n_human"], record["n_ai"], _kind_cell(record),
            record["category"], record["statement"], _source_cell(record),
        ])
    return md_table(
        ["#", "★", "ID", "srcs", "human", "AI", "kind", "category", "concern", "raised by"],
        rows, align=["r", "c", "l", "r", "r", "r", "l", "l", "l", "l"])


def _source_detail(record: dict) -> str:
    lines = []
    for source in record["human_sources"]:
        mark = "" if source["verified"] or not source["quote"] else f" {UNVERIFIED}"
        lines.append(f"**{source['source']}** · human reviewer{mark}")
        if source["quote"]:
            lines.append(blockquote(source["quote"]))
    for source in record["ai_sources"]:
        extra = f" · {source['extra_kind'].replace('_', ' ')}" if source.get("extra_kind") else ""
        mark = "" if source["verified"] or not source["quote"] else f" {UNVERIFIED}"
        lines.append(f"**{source['source']}** · system{extra}{mark}")
        if source["quote"]:
            lines.append(blockquote(source["quote"]))
        if source.get("reason"):
            lines.append(f"*judge:* {source['reason']}")
    return "\n\n".join(lines)


def render_paper(paper: PaperRecord, records: Sequence[dict], summary: dict,
                 arms: Sequence[str]) -> str:
    reviewers = ", ".join(r.label for r in paper.human_reviews) or "—"
    header = "\n".join([
        generated_banner(MODULE),
        "",
        f"# Source consensus · paper `{paper.stem}`",
        "",
        f"**{paper.title or '(untitled)'}**",
        "",
        f"Decision **{paper.decision or '—'}** · "
        f"{summary['n_sources_available']} sources available "
        f"({summary['n_reviewers']} human reviewers: {reviewers}; "
        f"{summary['n_arms']} systems: {', '.join(arms)})",
        "",
        f"{summary['n_records']} distinct concerns — "
        f"{summary['n_human_issues']} raised by the committee (★), "
        f"{summary['n_ai_only']} raised only by systems. "
        f"{summary['n_human_plus_ai']} were reached from both sides.",
    ])

    detail_blocks = []
    for record in records:
        title = (f"#{record['rank']} · {_flag(record)} `{record['record_id']}` · "
                 f"{record['n_sources']} sources ({record['n_human']} human + "
                 f"{record['n_ai']} AI) · {record['corroboration']}")
        body = "\n\n".join(x for x in [
            f"**{record['statement']}**",
            record.get("detail") or "",
            _source_detail(record),
        ] if x)
        detail_blocks.append(f"### {title}\n\n{body}")

    return join_sections([
        header,
        "## Ranked by number of confirming sources\n\n"
        "★ marks a concern at least one human reviewer raised.\n\n" + ranked_table(records),
        "## Traceability — every source, verbatim\n\n" + "\n\n".join(detail_blocks),
    ]) + "\n"


HOW_TO_READ = """\
**What a "source" is.** One collector of concerns about a paper: each human reviewer on the
committee (`R1`…`Rn`), and each candidate system whose review was judged (`v0`,
`coreviewer2`, …). A concern's score is the number of distinct sources that raised it.

**Where the rows come from.** Two places, ranked in one table:

- **★ human-committee issues** — the canonical list `issues.py` extracts from the real
  reviews, one row per de-duplicated concern. Its human sources are the reviewers listed in
  `raised_by`; its AI sources are the arms the coverage judge scored `1` against it.
- **AI-only concerns** — concerns a system raised that the reverse pass could not match to
  any human issue. Each arm numbers its own concerns independently, so they are clustered
  across arms by one LLM call per paper before being counted (`X01`, `X02`, …). These have
  no human source, which is exactly what the ★ column reports.

**Why the flag matters.** Inside the canonical list every row is human-sourced, so the flag
would carry no information. It carries information here because AI-only concerns sit in the
same ranking: a concern four systems agree on and no reviewer raised scores 4, the same as
one two reviewers and two systems raised, and the two are not the same claim.

**How ties break.** Source count first; then human-backed above AI-only; then more human
sources; then more AI sources; then major above minor. Human backing is a tie-break, not a
weight — a multiplier would put a number on relative credibility that nothing here measures.
"""

CAVEATS = """\
- **The four systems are not four independent sources.** `coreviewer2` and `coreviewer4` are
  chain extensions of `v0`, and `debias_prompt` is `v0` plus a clause in the system prompt.
  All four share Modules 1–2, the same paper text and the same underlying model. Agreement
  among them is closer to one source measured four times than to four witnesses, and a
  4-source AI-only row should be read as *stable output of one system family*, not as
  quadruple confirmation. Human reviewers are genuinely independent; this asymmetry is the
  strongest argument for the ★ flag doing the work rather than the raw count.
- **Human sources are counted from a merge the model performed.** `raised_by` is the
  extractor's judgement about which reviewers raised the same concern, not a field the
  reviewers filled in. An over-merge inflates a row's human count; an under-merge splits one
  concern into two low-ranked rows.
- **AI-only clustering is one unrepeated LLM call per paper.** The novelty gate measured its
  judge's non-determinism at 81% agreement across two passes; nothing equivalent has been
  run here, so treat AI-only source counts as ±1.
- **Boilerplate is ranked, not filtered.** An extra classified `generic_boilerplate` still
  scores its sources. Four arms agreeing on a platitude is a real finding about the arms,
  and hiding those rows would make the AI-only distribution look better than it is. The
  `kind` column is what separates them.
- **Absent from a row is not the same as disagreeing with it.** A source that did not raise
  a concern may have missed it, judged it unimportant, or simply run out of review. Nothing
  here measures dissent.
"""


def render_index(corpus: Corpus, per_paper: dict[str, dict], config: dict,
                 arms: Sequence[str], cluster_stats: dict) -> str:
    all_records = [(stem, r) for stem, data in per_paper.items() for r in data["records"]]

    dist: dict[int, dict[str, int]] = {}
    for _, record in all_records:
        cell = dist.setdefault(record["n_sources"], {"human_committee": 0, "ai_only": 0})
        cell[record["origin"]] += 1
    dist_rows = [[n, cell["human_committee"], cell["ai_only"],
                  cell["human_committee"] + cell["ai_only"]]
                 for n, cell in sorted(dist.items(), reverse=True)]
    dist_rows.append(["**total**",
                      sum(c["human_committee"] for c in dist.values()),
                      sum(c["ai_only"] for c in dist.values()), len(all_records)])

    top = sorted(all_records, key=lambda pair: rank_key(pair[1]))[:40]
    top_rows = [[
        i, _flag(r), f"[`{stem}`](papers/{stem}.md)", r["record_id"], r["n_sources"],
        f"{r['n_human']}+{r['n_ai']}", _kind_cell(r), r["category"], r["statement"],
    ] for i, (stem, r) in enumerate(top, 1)]

    ai_consensus = sorted(
        [(stem, r) for stem, r in all_records if r["origin"] == "ai_only" and r["n_ai"] >= 3],
        key=lambda pair: rank_key(pair[1]))
    ai_rows = [[
        f"[`{stem}`](papers/{stem}.md)", r["record_id"], r["n_ai"], _kind_cell(r),
        r["category"], r["statement"],
    ] for stem, r in ai_consensus]

    paper_rows = [[
        f"[`{s['stem']}`](papers/{s['stem']}.md)", s["decision"] or "—",
        s["n_sources_available"], s["n_records"], s["n_human_issues"], s["n_ai_only"],
        s["n_human_plus_ai"], s["n_multi_source"], s["max_sources"],
        (s["title"] or "")[:60],
    ] for s in (per_paper[p.stem]["summary"] for p in corpus if p.stem in per_paper)]

    n_human_rows = sum(1 for _, r in all_records if r["origin"] == "human_committee")
    n_ai_rows = len(all_records) - n_human_rows
    n_both = sum(1 for _, r in all_records if r["corroboration"] == "human+ai")
    n_solo = sum(1 for _, r in all_records if r["n_sources"] == 1)

    headline = "\n".join([
        f"- **{len(all_records)} distinct concerns** across {len(per_paper)} papers: "
        f"{n_human_rows} raised by human committees (★), {n_ai_rows} raised only by systems.",
        f"- **{n_both} reached from both sides** — "
        f"{n_both / n_human_rows:.0%} of the human issues had at least one system agree.",
        f"- **{n_solo} ({n_solo / len(all_records):.0%}) have a single source.** Most concerns "
        f"about most papers are raised once, by one collector, and nothing corroborates them.",
        f"- **{len(ai_consensus)} concerns were raised by 3+ systems and no human at all.** "
        f"Those are in their own table below; they are the rows where the ★ flag changes how "
        f"the count should be read.",
    ])

    return join_sections([
        "\n".join([generated_banner(MODULE), "", "# Concerns ranked by source agreement", "",
                   "*Which concerns about these papers are corroborated, and by whom.*"]),
        "## How to read this\n\n" + HOW_TO_READ,
        "## Provenance\n\n" + provenance(config, {
            "sources": f"{len(arms)} systems ({', '.join(arms)}) + each paper's human committee",
            "AI-only clustering": f"{cluster_stats['n_extras']} concerns → "
                                  f"{cluster_stats['n_clusters']} clusters, "
                                  f"{cluster_stats['repairs']} repairs",
        }),
        "## Headline\n\n" + headline,
        "## Distribution of source agreement\n\n"
        + md_table(["sources", "★ human-committee issues", "AI-only concerns", "total"],
                   dist_rows, align=["r", "r", "r", "r"])
        + f"\n\nThe two columns have different ceilings, so the shape of the table is partly "
          f"structural: an AI-only row cannot exceed **{len(arms)}** (there are only "
          f"{len(arms)} systems), while a ★ row can reach the paper's reviewer count plus "
          f"{len(arms)}. Read down a row, not across it.",
        "## Top 40 concerns corpus-wide\n\n"
        + md_table(["#", "★", "paper", "ID", "srcs", "h+ai", "kind", "category", "concern"],
                   top_rows, align=["r", "c", "l", "l", "r", "c", "l", "l", "l"]),
        "## Concerns 3+ systems agree on that no reviewer raised\n\n"
        + ("These carry no ★. Under the caveat below — the systems are not independent — the "
           "honest reading is *stable across the system family*, not *independently "
           "confirmed*.\n\n" + md_table(
               ["paper", "ID", "systems", "kind", "category", "concern"], ai_rows,
               align=["l", "l", "r", "l", "l", "l"])
           if ai_rows else "None: no concern was raised by three or more systems without "
                           "also appearing in the human committee's list."),
        "## Per paper\n\n"
        + md_table(["paper", "decision", "sources", "concerns", "★ human", "AI-only",
                    "both sides", "multi-source", "max", "title"],
                   paper_rows,
                   align=["l", "l", "r", "r", "r", "r", "r", "r", "r", "l"]),
        "## How to read the counts, honestly\n\n" + CAVEATS,
        "## Reproducing\n\n" + details("commands", "```bash\n"
            f"python -m experiments.p01_e1_issue_coverage.consensus --arms {' '.join(arms)}\n"
            "```\n\nThe clustering call is cached per paper under `consensus/extras/`; "
            "re-running with unchanged coverage artifacts costs 0 API calls and re-renders "
            "byte-identically."),
    ]) + "\n"


# ── CLI ───────────────────────────────────────────────────────────────────────────

def build(corpus: Corpus, arms: Sequence[str], vendor, *, workers: int = 6,
          force: bool = False) -> tuple[dict, dict]:
    issues_by_stem = load_issues(corpus)
    coverage_by_arm = {arm: load_coverage(arm, corpus) for arm in arms}

    def work(paper: PaperRecord):
        extras = collect_extras(coverage_by_arm, paper.stem, arms)
        clusters = (load_or_cluster(paper, extras, vendor, force=force) if extras
                    else {"clusters": [], "stats": {"n_extras": 0, "n_clusters": 0, "repairs": 0}})
        records = build_records(paper, issues_by_stem.get(paper.stem, {}),
                                coverage_by_arm, clusters, arms)
        return paper.stem, records, clusters["stats"]

    per_paper: dict[str, dict] = {}
    totals = {"n_extras": 0, "n_clusters": 0, "repairs": 0}
    papers = [p for p in corpus if p.stem in issues_by_stem]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for future in concurrent.futures.as_completed([pool.submit(work, p) for p in papers]):
            try:
                stem, records, stats = future.result()
            except Exception as exc:  # noqa: BLE001
                print(f"  consensus failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            paper = next(p for p in papers if p.stem == stem)
            per_paper[stem] = {"records": records,
                               "summary": paper_summary(paper, records, arms)}
            for key in totals:
                totals[key] += stats.get(key, 0)
            s = per_paper[stem]["summary"]
            print(f"  [{stem}] {s['n_records']} concerns "
                  f"({s['n_human_issues']} ★ human / {s['n_ai_only']} AI-only), "
                  f"{s['n_human_plus_ai']} corroborated both sides, max {s['max_sources']} sources")

    # Deterministic ordering for the rendered artifacts.
    ordered = {p.stem: per_paper[p.stem] for p in corpus if p.stem in per_paper}
    return ordered, totals


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_corpus_args(parser)
    parser.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS),
                        help="Systems to count as sources. human_holdout is not eligible — "
                             "its issue ids come from a different reference list.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true", help="Recluster even when cached.")
    parser.add_argument("--run-id", default="consensus")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if "human_holdout" in args.arms:
        parser.error("human_holdout cannot be a source here: its coverage is judged against "
                     "a reference list built without the held-out reviewer, so its issue ids "
                     "do not join to these rows. That reviewer already counts as a human "
                     "source through the canonical list's raised_by field.")

    corpus = corpus_from_args(args)
    if args.dry_run:
        print(f"Would rank concerns for {len(corpus)} papers over arms {', '.join(args.arms)} "
              f"— at most 1 clustering call per paper, cached.")
        return 0

    from review_pipeline.infra.clients import PipelineClients
    clients = PipelineClients.build()
    vendor = clients.vendor("review")

    print(f"\n[consensus] {len(corpus)} papers · arms {', '.join(args.arms)} · {vendor.describe()}")
    per_paper, totals = build(corpus, args.arms, vendor, workers=args.workers, force=args.force)
    if not per_paper:
        print("no papers produced records; run `issues` and `coverage` first", file=sys.stderr)
        return 2

    env = RunEnvelope.create(
        "p01_e1_issue_coverage", arm="consensus", corpus=corpus.describe(),
        params={"arms": list(args.arms), "clustering": totals,
                "prompt_versions": dict(PROMPT_VERSIONS)},
        vendors={"review": vendor.describe()}, run_id=args.run_id,
    )
    for stem, data in per_paper.items():
        env.papers[stem] = {**data["summary"], "records": data["records"]}

    all_records = [r for data in per_paper.values() for r in data["records"]]
    summary = {
        "n_papers": len(per_paper),
        "n_records": len(all_records),
        "n_human_committee": sum(1 for r in all_records if r["origin"] == "human_committee"),
        "n_ai_only": sum(1 for r in all_records if r["origin"] == "ai_only"),
        "n_human_plus_ai": sum(1 for r in all_records if r["corroboration"] == "human+ai"),
        "n_single_source": sum(1 for r in all_records if r["n_sources"] == 1),
        "n_ai_only_3plus": sum(1 for r in all_records
                               if r["origin"] == "ai_only" and r["n_ai"] >= 3),
        "clustering": totals,
    }
    path = env.finish(summary)

    for stem, data in per_paper.items():
        paper = next(p for p in corpus if p.stem == stem)
        write_text_atomic(store.consensus_paper_path(stem),
                          render_paper(paper, data["records"], data["summary"], args.arms))
    write_text_atomic(store.CONSENSUS_DIR / "consensus.md",
                      render_index(corpus, per_paper, env.to_dict()["config"], args.arms, totals))

    print(f"\n[consensus] {summary['n_records']} concerns · "
          f"{summary['n_human_committee']} ★ human / {summary['n_ai_only']} AI-only · "
          f"{summary['n_human_plus_ai']} corroborated from both sides · "
          f"{summary['n_single_source']} single-source")
    print(f"  → {store.CONSENSUS_DIR / 'consensus.md'}")
    print(f"  → {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
