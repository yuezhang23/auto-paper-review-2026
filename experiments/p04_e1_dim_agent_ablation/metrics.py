"""Metrics over the ablation artifacts. No API calls — everything here reads what was written.

Three families, chosen because each answers a question the sweep was run to settle:

**Cost** in billed input tokens and ``context_duplication_ratio``, never dollars. The Agent
SDK's CLI prices every request at Anthropic rates whatever endpoint it is pointed at, so a
dollar figure on DeepSeek is Anthropic pricing applied to another vendor's tokens. Tokens are
vendor-invariant, and duplication is the quantity the "5x redundant" claim is actually about.

**Groundedness** — every arm cites ids against the *same* per-paper ledger, so the share of
dimensions resting on a verified quote, and the count of invented ids, compare directly.

**Agreement** — mean absolute per-dimension delta against a baseline arm, and against the human
committee where the corpus has scores. Reported as directional evidence: at this corpus size an
improvement claim is unsupportable, so the bar is non-inferiority within ±1.0.

Plus **inter-dimension correlation**, which tests the single-context design's one real
theoretical weakness — anchoring, where seven scores drawn from one reading correlate more than
seven drawn from seven contexts.
"""
from __future__ import annotations

import statistics
from typing import Any, Iterable, Sequence

from review_pipeline.infra.tools import DIMENSIONS

#: Below this many papers a correlation is noise dressed as a number. Reported as None instead.
MIN_N_FOR_CORRELATION = 5


def _scores_of(record: dict) -> dict[str, int]:
    return {d: e["score"] for d, e in (record.get("scores") or {}).items()
            if isinstance(e, dict) and isinstance(e.get("score"), int)}


def cost_summary(records: Sequence[dict]) -> dict[str, Any]:
    """Token spend and context duplication for one arm, averaged over papers."""
    runs = [r.get("run_info") or {} for r in records]
    dup = [r["context_duplication_ratio"] for r in runs
           if isinstance(r.get("context_duplication_ratio"), (int, float))]
    billed = [int(r.get("total_billed_input_tokens") or 0) for r in runs]
    out_toks = [int(r.get("total_output_tokens") or 0) for r in runs]
    ctx = [int(r.get("total_context_chars") or 0) for r in runs]
    est = [float(r.get("total_cost_usd") or 0.0) for r in runs]
    return {
        "n_papers": len(records),
        "mean_context_duplication": round(statistics.fmean(dup), 2) if dup else None,
        "mean_context_chars": round(statistics.fmean(ctx)) if ctx else None,
        # 0 on the grounded backend: that path goes through the OpenAI-compatible client, which
        # does not surface usage the way the Agent SDK's ResultMessage does. Compare duplication
        # and context chars across backends; compare tokens within the agents backend.
        "mean_billed_input_tokens": round(statistics.fmean(billed)) if any(billed) else None,
        "mean_output_tokens": round(statistics.fmean(out_toks)) if any(out_toks) else None,
        "mean_cost_usd_estimate": round(statistics.fmean(est), 4) if any(est) else None,
        "cost_basis": next((r.get("cost_basis") for r in runs if r.get("cost_basis")), None),
    }


def groundedness_summary(records: Sequence[dict]) -> dict[str, Any]:
    """How much of each arm's judgment rests on verified evidence."""
    n_dims = n_grounded = n_invented = n_defaulted = 0
    verified_rates: list[float] = []
    for rec in records:
        judgments = rec.get("judgments") or {}
        n_dims += len(judgments)
        for j in judgments.values():
            n_grounded += bool(j.get("grounded"))
            n_invented += len(j.get("invented_ids") or [])
            n_defaulted += bool(j.get("defaulted"))
        rate = (rec.get("ledger_stats") or {}).get("quote_verified_rate")
        if isinstance(rate, (int, float)):
            verified_rates.append(float(rate))
    return {
        "n_judgments": n_dims,
        "grounded_rate": round(n_grounded / n_dims, 3) if n_dims else None,
        "invented_ids": n_invented,
        # A defaulted dimension is one where the agent never submitted and a 5 was substituted.
        # Surfaced separately because averaging those in would quietly pull every arm toward 5.
        "defaulted": n_defaulted,
        "mean_quote_verified_rate": (
            round(statistics.fmean(verified_rates), 3) if verified_rates else None
        ),
    }


def score_distribution(records: Sequence[dict]) -> dict[str, Any]:
    """Per-dimension mean and spread, plus how often the arm reaches for the middle.

    ``mid_band_rate`` is the share of scores in 5-6. An LLM judge collapsing every paper into
    the middle is the standard failure of this task, and per-dimension anchors exist to fight
    it — so it is worth reporting rather than discovering later in a flat correlation.
    """
    by_dim: dict[str, list[int]] = {d: [] for d in DIMENSIONS}
    for rec in records:
        for dim, score in _scores_of(rec).items():
            by_dim[dim].append(score)
    all_scores = [s for v in by_dim.values() for s in v]
    return {
        "per_dimension": {
            dim: {
                "n": len(v),
                "mean": round(statistics.fmean(v), 2) if v else None,
                "stdev": round(statistics.stdev(v), 2) if len(v) > 1 else None,
            }
            for dim, v in by_dim.items() if v
        },
        "overall_mean": round(statistics.fmean(all_scores), 2) if all_scores else None,
        "mid_band_rate": (
            round(sum(1 for s in all_scores if 5 <= s <= 6) / len(all_scores), 3)
            if all_scores else None
        ),
    }


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < MIN_N_FOR_CORRELATION or len(xs) != len(ys):
        return None
    try:
        return round(statistics.correlation(xs, ys), 3)
    except statistics.StatisticsError:  # zero variance — a constant column
        return None


def inter_dimension_correlation(records: Sequence[dict]) -> dict[str, Any]:
    """Mean pairwise correlation between dimensions within one arm.

    The anchoring test. If one shared context correlates the seven scores more tightly than
    seven separate contexts do, this is where it shows — and it is the single-context design's
    main theoretical cost, so it should be measured rather than argued about.
    """
    columns: dict[str, list[int]] = {d: [] for d in DIMENSIONS}
    usable = [r for r in records if len(_scores_of(r)) == len(DIMENSIONS)]
    for rec in usable:
        for dim, score in _scores_of(rec).items():
            columns[dim].append(score)

    pairs: list[float] = []
    for i, a in enumerate(DIMENSIONS):
        for b in DIMENSIONS[i + 1:]:
            r = _pearson(columns[a], columns[b])
            if r is not None:
                pairs.append(r)
    return {
        "n_papers": len(usable),
        "n_pairs": len(pairs),
        "mean_abs_correlation": round(statistics.fmean([abs(p) for p in pairs]), 3) if pairs else None,
        "note": (
            None if pairs else
            f"needs {MIN_N_FOR_CORRELATION}+ papers with all 7 dimensions; had {len(usable)}"
        ),
    }


def paired_deltas(
    arm_records: Sequence[dict],
    baseline_records: Sequence[dict],
) -> dict[str, Any]:
    """Per-dimension signed and absolute deltas against a baseline arm, paired by paper."""
    base = {r["paper_id"]: _scores_of(r) for r in baseline_records}
    per_dim: dict[str, list[int]] = {d: [] for d in DIMENSIONS}
    for rec in arm_records:
        other = base.get(rec["paper_id"])
        if not other:
            continue
        for dim, score in _scores_of(rec).items():
            if dim in other:
                per_dim[dim].append(score - other[dim])

    deltas = {
        dim: {
            "n": len(v),
            "mean_delta": round(statistics.fmean(v), 2),
            "mean_abs_delta": round(statistics.fmean([abs(x) for x in v]), 2),
            "max_abs_delta": max(abs(x) for x in v),
        }
        for dim, v in per_dim.items() if v
    }
    flat = [x for v in per_dim.values() for x in v]
    return {
        "per_dimension": deltas,
        "n_paired": len(flat),
        "mean_abs_delta": round(statistics.fmean([abs(x) for x in flat]), 2) if flat else None,
        "mean_signed_delta": round(statistics.fmean(flat), 2) if flat else None,
        # The non-inferiority bar from the redesign doc: within ±1.0 of the baseline.
        "within_one": (
            round(sum(1 for x in flat if abs(x) <= 1) / len(flat), 3) if flat else None
        ),
        "identical_rate": (
            round(sum(1 for x in flat if x == 0) / len(flat), 3) if flat else None
        ),
    }


def human_deltas(records: Sequence[dict], human_dims: dict[str, dict]) -> dict[str, Any]:
    """Per-dimension deltas against the human committee, where the corpus has scores."""
    per_dim: dict[str, list[int]] = {d: [] for d in DIMENSIONS}
    matched = 0
    for rec in records:
        human = human_dims.get(rec["paper_id"])
        if not isinstance(human, dict):
            continue
        matched += 1
        for dim, score in _scores_of(rec).items():
            entry = human.get(dim)
            value = entry.get("score") if isinstance(entry, dict) else entry
            if isinstance(value, (int, float)):
                per_dim[dim].append(score - int(value))
    flat = [x for v in per_dim.values() for x in v]
    return {
        "n_papers_with_human": matched,
        "per_dimension": {
            dim: {"n": len(v), "mean_delta": round(statistics.fmean(v), 2),
                  "mean_abs_delta": round(statistics.fmean([abs(x) for x in v]), 2)}
            for dim, v in per_dim.items() if v
        },
        "mean_abs_delta": round(statistics.fmean([abs(x) for x in flat]), 2) if flat else None,
        "mean_signed_delta": round(statistics.fmean(flat), 2) if flat else None,
    }


def summarize_arm(
    arm_id: str,
    records: Sequence[dict],
    baseline_records: Sequence[dict] | None,
    human_dims: dict[str, dict] | None,
) -> dict[str, Any]:
    """Everything computable for one arm from its artifacts."""
    summary: dict[str, Any] = {
        "arm_id": arm_id,
        "cost": cost_summary(records),
        "groundedness": groundedness_summary(records),
        "scores": score_distribution(records),
        "inter_dimension_correlation": inter_dimension_correlation(records),
        "mean_seconds": (
            round(statistics.fmean([float(r.get("seconds") or 0) for r in records]), 1)
            if records else None
        ),
        "errors": [
            f"{r['paper_id']}: {t.get('dimension')}: {t.get('error')}"
            for r in records
            for t in ((r.get("run_info") or {}).get("telemetry") or [])
            if t.get("error")
        ],
    }
    if baseline_records:
        summary["vs_baseline"] = paired_deltas(records, baseline_records)
    if human_dims:
        summary["vs_human"] = human_deltas(records, human_dims)
    return summary


def flat_scores(records: Iterable[dict]) -> dict[str, dict[str, int]]:
    """``{paper_stem: {dim: score}}`` — the shape ``common.dimension_scores`` reads."""
    return {r["paper_id"]: _scores_of(r) for r in records}
