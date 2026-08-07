"""The metrics. Frozen, and the contract the system must conform to.

``bench/`` may not import ``system/``, so the *shape* of a system result is defined here and the
system writes to it. That direction is deliberate: if the metric could read the system's own
types, changing a type would change the score without anyone editing this file.

## What a system hands us, per paper

    {
      "stem": "585",
      "ranked": [{"canonical_key": "arxiv:2405.16273", "arxiv_id": "2405.16273",
                  "title": "...", "channels": ["per_claim"], "rank": 1}, ...],
      "edges":  [{"claim_id": "C1", "target": "arxiv:2405.16273", "type": "anticipated_by",
                  "confidence": "high"}, ...],
      "policy_hash": "9f2c...",
    }

## The three numbers, and why they are three rather than one

- **``recall_absent_at_20``** is the headline and the only thing the loop hill-climbs. It is a
  **macro** mean — each paper counts once — so one paper carrying 8 golds cannot drown seven
  papers carrying one each. Restricted to the ``absent`` stratum because that is the only one
  measuring what this system adds; a citation-only pool caps near 8% on it.
- **``edge_precision``** asks whether the graph's *assertions* are right, not just whether the
  pool was deep enough. A system can win on recall by returning 50 plausible papers and
  asserting nothing.
- **``argument_recall``** asks whether the reviewer's actual argument was reconstructed — the
  work found *and* an overlap edge drawn to a claim.

They are reported side by side and never averaged. Averaging them would let a gain in the cheap
one pay for a loss in the expensive one, and the mapping — not the evidence — would be doing the
work.
"""
from __future__ import annotations

from typing import Any

from novelty_rag.bench import BOOTSTRAP_SEED, HEADLINE_METRIC, K_VALUES, N_BOOTSTRAP
from novelty_rag.bench.goldset import record_from_dict
from novelty_rag.bench.schemas import GoldTarget
from novelty_rag.core import stats as st

#: How close two titles must be to count as the same work when neither carries a shared id.
#: Stricter than ``titlematch``'s own default, because a false match here credits a hit the
#: system never made.
TITLE_MATCH_RATIO = 0.92


def matches(target: GoldTarget, candidate: dict) -> str:
    """Is this retrieved candidate this gold work? Returns the probe that fired, or ``""``.

    Three probes in decreasing trustworthiness. The title fallback exists because a system may
    legitimately find the same work under a different identity — the journal version rather than
    the preprint — and refusing to credit that would measure id plumbing rather than retrieval.
    """
    from review_pipeline.modules.shared import titlematch

    res = target.resolution
    if res.canonical_key and res.canonical_key == str(candidate.get("canonical_key") or ""):
        return "canonical_key"
    if res.arxiv_id and res.arxiv_id == str(candidate.get("arxiv_id") or ""):
        return "arxiv_id"
    if res.title and candidate.get("title"):
        if titlematch.same_title(res.title, str(candidate["title"]), ratio=TITLE_MATCH_RATIO):
            return "title"
    return ""


def hits_for_paper(record: dict, result: dict, k: int) -> dict:
    """Which of this paper's gold targets appear in the top ``k``, and via which channel."""
    gold = record_from_dict(record)
    ranked = sorted(
        (result.get("ranked") or []),
        key=lambda c: (int(c.get("rank", 10**6)), str(c.get("canonical_key") or "")),
    )[:k]

    found: dict[str, dict] = {}
    for target in gold.retrieval_targets():
        for candidate in ranked:
            if probe := matches(target, candidate):
                found[target.target_id] = {
                    "rank": int(candidate.get("rank", 0)),
                    "matched_by": probe,
                    "channels": list(candidate.get("channels") or []),
                    "is_scoop": target.is_scoop_candidate,
                }
                break
    return found


def _per_paper_recall(records: dict[str, dict], results: dict[str, dict], k: int,
                      *, scoop_only: bool) -> list[tuple[str, float, int, int]]:
    """``[(stem, recall, n_hit, n_total)]`` for papers that have a denominator at all."""
    rows: list[tuple[str, float, int, int]] = []
    for stem, record in sorted(records.items()):
        gold = record_from_dict(record)
        targets = gold.scoop_targets() if scoop_only else gold.retrieval_targets()
        if not targets:
            continue
        found = hits_for_paper(record, results.get(stem) or {}, k)
        wanted = {t.target_id for t in targets}
        n_hit = len(wanted & set(found))
        rows.append((stem, n_hit / len(wanted), n_hit, len(wanted)))
    return rows


def recall(records: dict[str, dict], results: dict[str, dict], k: int,
           *, scoop_only: bool = True) -> st.Estimate:
    rows = _per_paper_recall(records, results, k, scoop_only=scoop_only)
    return st.bootstrap_mean([r[1] for r in rows], n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED)


def edge_precision(records: dict[str, dict], results: dict[str, dict]) -> st.Estimate:
    """Of the ``anticipated_by`` edges the graph asserts, how many name a real gold work?

    Only ``anticipated_by`` counts. ``partially_overlaps`` is a hedge and ``comparable_setting``
    is a gate result; scoring those as assertions would reward a system for asserting everything
    weakly.
    """
    per_paper: list[float] = []
    for stem, record in sorted(records.items()):
        result = results.get(stem) or {}
        asserted = [e for e in (result.get("edges") or []) if e.get("type") == "anticipated_by"]
        if not asserted:
            continue
        gold = record_from_dict(record)
        gold_keys = {t.resolution.canonical_key for t in gold.retrieval_targets()
                     if t.resolution.canonical_key}
        n_right = sum(1 for e in asserted if str(e.get("target") or "") in gold_keys)
        per_paper.append(n_right / len(asserted))
    return st.bootstrap_mean(per_paper, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED)


def argument_recall(records: dict[str, dict], results: dict[str, dict],
                    k: int = max(K_VALUES)) -> st.Estimate:
    """Fraction of verified reviewer objections the system reconstructed.

    An argument counts as reconstructed when at least one work it named was both retrieved *and*
    connected to a claim by an overlap edge. Retrieval alone is not enough — the reviewer's point
    was that the work anticipates the paper, and a system that returns it without saying so has
    not made the argument.
    """
    per_paper: list[float] = []
    for stem, record in sorted(records.items()):
        gold = record_from_dict(record)
        by_id = {t.target_id: t for t in gold.retrieval_targets()}
        arguments = [a for a in gold.verified_arguments()
                     if a.polarity == "objection" and any(t in by_id for t in a.target_ids)]
        if not arguments:
            continue
        result = results.get(stem) or {}
        found = hits_for_paper(record, result, k)
        asserted = {str(e.get("target") or "") for e in (result.get("edges") or [])
                    if e.get("type") in ("anticipated_by", "partially_overlaps")}
        reconstructed = 0
        for arg in arguments:
            for tid in arg.target_ids:
                target = by_id.get(tid)
                if target is not None and tid in found \
                        and target.resolution.canonical_key in asserted:
                    reconstructed += 1
                    break
        per_paper.append(reconstructed / len(arguments))
    return st.bootstrap_mean(per_paper, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED)


def per_paper_table(records: dict[str, dict], results: dict[str, dict],
                    k: int = 20) -> list[dict]:
    """One row per paper — what the scorecard's hit/miss strip and the report's table read."""
    rows: list[dict] = []
    for stem, record in sorted(records.items()):
        gold = record_from_dict(record)
        scoops = gold.scoop_targets()
        found = hits_for_paper(record, results.get(stem) or {}, k)
        hit_ids = set(found)
        n_hit = sum(1 for t in scoops if t.target_id in hit_ids)
        rows.append({
            "stem": stem,
            "title": record.get("title", ""),
            "stratum": record.get("stratum", ""),
            "split": record.get("split", "dev"),
            "n_scoop": len(scoops),
            "n_scoop_hit": n_hit,
            "n_retrieval": len(gold.retrieval_targets()),
            "n_retrieval_hit": len(hit_ids),
            "recall": (n_hit / len(scoops)) if scoops else None,
            "misses": [t.raw_name for t in scoops if t.target_id not in hit_ids],
            "hits": [{"name": t.raw_name, **found[t.target_id]}
                     for t in scoops if t.target_id in hit_ids],
        })
    return rows


def channel_contribution(records: dict[str, dict], results: dict[str, dict],
                         k: int = 20) -> dict[str, int]:
    """How many gold hits each retrieval channel is responsible for.

    A hit found by two channels credits both — this answers "what would I lose by turning this
    channel off", which is the question the stagnation escape hatch needs, not "who got there
    first".
    """
    counts: dict[str, int] = {}
    for stem, record in sorted(records.items()):
        for detail in hits_for_paper(record, results.get(stem) or {}, k).values():
            for channel in detail["channels"] or ["unattributed"]:
                counts[channel] = counts.get(channel, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def summarize(records: dict[str, dict], results: dict[str, dict],
              *, firewall_report: dict | None = None) -> dict:
    """Every number for one system run over one split. This is what the ledger stores."""
    out: dict[str, Any] = {
        "n_papers": len(records),
        "n_scored": sum(1 for s in records if s in results),
        "headline_metric": HEADLINE_METRIC,
    }
    for k in K_VALUES:
        out[f"recall_absent_at_{k}"] = recall(records, results, k, scoop_only=True)
        out[f"recall_at_{k}"] = recall(records, results, k, scoop_only=False)
    out["edge_precision"] = edge_precision(records, results)
    out["argument_recall"] = argument_recall(records, results)
    out["channel_contribution"] = channel_contribution(records, results, k=min(K_VALUES))
    out["per_paper"] = per_paper_table(records, results, k=min(K_VALUES))
    if firewall_report is not None:
        out["firewall"] = firewall_report
    return out


def headline(summary: dict) -> st.Estimate:
    """The one number, looked up by name so nothing can disagree about what was optimized."""
    return summary.get(HEADLINE_METRIC) or st.Estimate(
        value=None, ci_low=None, ci_high=None, n=0, method="missing", underpowered=True
    )


def paired_delta(summary_a: dict, summary_b: dict) -> st.Estimate:
    """Paper-paired delta on the headline metric, ``a - b``. The loop's accept test.

    Paired, not two independent intervals: at n≈30 two overlapping intervals routinely hide a
    difference the paired comparison shows clearly. Only papers present in *both* runs
    contribute, so a crashed paper cannot look like an improvement.
    """
    a = {r["stem"]: r["recall"] for r in summary_a.get("per_paper") or []}
    b = {r["stem"]: r["recall"] for r in summary_b.get("per_paper") or []}
    shared = sorted(s for s in set(a) & set(b) if a[s] is not None and b[s] is not None)
    return st.bootstrap_paired_delta(
        [a[s] for s in shared], [b[s] for s in shared],
        n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED,
    )
