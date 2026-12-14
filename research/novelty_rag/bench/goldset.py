"""Stage 6: assemble the gold set, and decide which papers are admissible at all.

This is where your "if the arguments are not retrievable, with no solid sources to reference,
drop the paper" rule is enforced — and it is enforced on a *typed* condition rather than a vibe.
A paper is admissible when it has at least one :attr:`GoldTarget.is_retrieval_target`, which
requires all four of:

1. the referent is a **paper** (``role == retrieval_target``, derived from the model's type);
2. it **resolved** to a checkable identity;
3. it is **temporally eligible** — it could have anticipated the target;
4. it is **not already discussed** in the target's own text.

Each of those excluded silently would corrupt the metric in the flattering direction, which is
why every dropped paper is written to the audit with the reason rather than simply absent.

Two files come out of this stage and the difference between them is the contamination boundary:

- ``goldset/<stem>.json`` — everything. Tracked in git: a benchmark oracle that is not frozen and
  citable is not an oracle.
- ``goldset/public.json`` — the projection the system is allowed to see. It holds the stem, the
  title, whether markdown exists, and the split. **Nothing else.** Not the stratum, not the
  arguments, not the count of targets — a system that knows a paper has three golds knows to
  keep digging on that paper, which is the answer key leaking through a side channel.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from novelty_rag import GOLDSET_DIR
from novelty_rag.bench import GOLD_VERSION
from novelty_rag.bench import citations as cit
from novelty_rag.bench import label as lab
from novelty_rag.bench import temporal as temp
from novelty_rag.bench.schemas import (
    GoldArgument, GoldRecord, GoldTarget, Resolution,
)
from novelty_rag.core.corpus import Paper
from novelty_rag.core.envelope import write_json_atomic

PUBLIC_PATH = GOLDSET_DIR / "public.json"
AUDIT_PATH = GOLDSET_DIR / "audit.json"


# ── assembling one paper ──────────────────────────────────────────────────────────

def build_record(paper: Paper, mined: dict, resolver, *, split: str | None = None) -> dict:
    """One paper's gold record, as a plain dict. Pure apart from ``resolver``'s network use."""
    labels = lab.label_paper(paper, mined)

    parts: dict | None = None
    cutoff = None
    if paper.has_markdown:
        parts = cit.paper_parts(paper.markdown())
        cutoff = temp.resolve_for_paper(reference_arxiv_ids=parts["reference_arxiv_ids"])
    else:
        # Without paper text we cannot run the citation split, so no target can satisfy
        # condition 4 and the paper will be dropped. Mining it was still worth it: mining is the
        # expensive half, it is cached, and the paper becomes admissible the moment its markdown
        # lands without re-spending a call.
        cutoff = temp.resolve_for_paper()

    bibliography = [
        {"arxiv_id": i} for i in (parts or {}).get("reference_arxiv_ids", ())
    ]

    targets: list[dict] = []
    for raw in mined.get("targets") or []:
        resolution = resolver.resolve(raw, bibliography=bibliography)
        if parts is not None:
            status, evidence = cit.classify(raw, resolution, parts)
        else:
            status, evidence = "unknown", {"probes": [], "reference_quality": "absent",
                                           "why": "no markdown on disk"}
        temporal, temporal_evidence = temp.classify(resolution, cutoff)
        evidence["temporal"] = temporal_evidence
        targets.append({
            "target_id": raw["target_id"],
            "raw_name": raw["raw_name"],
            "referent_type": raw["referent_type"],
            "role": raw["role"],
            "composition_group": raw.get("composition_group"),
            "arxiv_id_hint": raw.get("arxiv_id_hint", ""),
            # The identifier the reviewer actually linked, and which attribution tier found it.
            # Carried onto the record rather than consumed by the resolver and dropped: it is the
            # most auditable fact about a target, it is what a human override table needs to
            # adjudicate one, and without it a wrong resolution cannot be traced to its source.
            "external_ref": raw.get("external_ref"),
            "id_source": raw.get("id_source", "none"),
            "id_conflict": raw.get("id_conflict", ""),
            "resolution": resolution,
            "citation_status": status,
            "citation_evidence": evidence,
            "temporal": temporal,
            "source_arguments": list(raw.get("source_arguments") or []),
        })

    record = {
        "stem": paper.stem,
        "paper_id": paper.paper_id,
        "title": paper.title,
        "decision": paper.decision,
        "accepted": paper.accepted,
        "average_rating": paper.average_rating,
        "n_reviewers": labels["n_reviewers"],
        "n_objecting": labels["n_objecting"],
        "n_praising": labels["n_praising"],
        "stratum": labels["stratum"],
        "consensus_tier": labels["consensus_tier"],
        "decisiveness": labels["decisiveness"],
        "arguments": mined.get("arguments") or [],
        "targets": targets,
        "reference_quality": cit.reference_quality(parts) if parts else "absent",
        "revision_flags": _revision_flags(targets),
        "matched_control": None,
        "split": split or lab.split_for(paper.stem),
        "slice": "corpus",
        "mine_version": mined.get("mine_version", ""),
        "resolve_version": (targets[0]["resolution"]["resolver_version"] if targets else ""),
        "summary": mined.get("summary", ""),
        "gold_version": GOLD_VERSION,
        "has_markdown": paper.has_markdown,
        "validation": mined.get("validation") or {},
    }
    record["admissibility"] = admissibility(record)
    return record


def _revision_flags(targets: Sequence[dict]) -> list[str]:
    """Signals that the markdown on disk may be a post-review revision.

    A gold work the reviewer said was *missing* but which the paper discusses by name is the
    signature of a camera-ready: the authors added it in response. One such target is ordinary;
    several is a reason to distrust the whole paper's citation split, so the flag is raised and
    the record carries it into the report.
    """
    named = [t for t in targets if t["citation_status"] == "named_in_body"]
    flags: list[str] = []
    if len(named) >= 2:
        flags.append("multiple_golds_named_in_body")
    if named and all(t["citation_status"] == "named_in_body"
                     for t in targets if t["role"] == "retrieval_target"):
        flags.append("every_gold_named_in_body")
    return flags


def admissibility(record: dict) -> dict:
    """Why this paper is or is not in the benchmark. Always recorded, never implicit."""
    reasons: dict[str, int] = {}
    n_retrieval = 0
    n_scoop = 0
    for t in record["targets"]:
        gt = target_from_dict(t)
        if gt.is_retrieval_target:
            n_retrieval += 1
            if gt.is_scoop_candidate:
                n_scoop += 1
            continue
        if t["role"] != "retrieval_target":
            key = f"not_a_paper:{t['role']}"
        elif not t["resolution"].get("status") == "resolved":
            key = f"unresolved:{t['resolution'].get('reason', 'none')}"
        elif t["temporal"] != "eligible":
            key = f"temporal:{t['temporal']}"
        else:
            key = f"citation:{t['citation_status']}"
        reasons[key] = reasons.get(key, 0) + 1
    return {
        "admitted": n_retrieval > 0,
        "n_retrieval_targets": n_retrieval,
        "n_scoop_targets": n_scoop,
        "excluded_targets": dict(sorted(reasons.items())),
        "drop_reason": "" if n_retrieval else _drop_reason(record, reasons),
    }


def _drop_reason(record: dict, reasons: dict[str, int]) -> str:
    if not record["targets"]:
        return "no_named_referents"
    if not record.get("has_markdown"):
        return "no_markdown"
    if reasons:
        return max(reasons.items(), key=lambda kv: kv[1])[0]
    return "no_retrieval_targets"


# ── typed views over the stored dicts ─────────────────────────────────────────────

def target_from_dict(payload: dict) -> GoldTarget:
    res = payload.get("resolution") or {}
    return GoldTarget(
        target_id=payload["target_id"],
        raw_name=payload.get("raw_name", ""),
        referent_type=payload.get("referent_type", ""),
        role=payload.get("role", "context_only"),
        composition_group=payload.get("composition_group"),
        arxiv_id_hint=payload.get("arxiv_id_hint", ""),
        resolution=Resolution(**{
            k: v for k, v in res.items()
            if k in Resolution.__dataclass_fields__ and k != "candidates_considered"
        }, candidates_considered=tuple(res.get("candidates_considered") or ())),
        citation_status=payload.get("citation_status", "unknown"),
        citation_evidence=payload.get("citation_evidence") or {},
        temporal=payload.get("temporal", "unknown"),
        source_arguments=tuple(payload.get("source_arguments") or ()),
    )


def record_from_dict(payload: dict) -> GoldRecord:
    """The typed view. Used by metrics, which should never index raw dicts."""
    return GoldRecord(
        stem=payload["stem"],
        paper_id=payload.get("paper_id", ""),
        title=payload.get("title", ""),
        decision=payload.get("decision", ""),
        accepted=bool(payload.get("accepted")),
        average_rating=payload.get("average_rating"),
        n_reviewers=int(payload.get("n_reviewers") or 0),
        n_objecting=int(payload.get("n_objecting") or 0),
        n_praising=int(payload.get("n_praising") or 0),
        stratum=payload.get("stratum", "CTRL_REJECT"),
        consensus_tier=payload.get("consensus_tier", "none"),
        decisiveness=payload.get("decisiveness") or {},
        arguments=tuple(
            GoldArgument(
                argument_id=a["argument_id"], review_id=a.get("review_id", ""),
                reviewer_label=a.get("reviewer_label", ""), polarity=a.get("polarity", ""),
                concern_type=a.get("concern_type", ""), quote=a.get("quote", ""),
                quote_verified=bool(a.get("quote_verified")),
                quote_offsets=tuple(a["quote_offsets"]) if a.get("quote_offsets") else None,
                explanation=a.get("explanation", ""),
                target_ids=tuple(a.get("target_ids") or ()),
            )
            for a in payload.get("arguments") or []
        ),
        targets=tuple(target_from_dict(t) for t in payload.get("targets") or []),
        reference_quality=payload.get("reference_quality", "absent"),
        revision_flags=tuple(payload.get("revision_flags") or ()),
        matched_control=payload.get("matched_control"),
        split=payload.get("split", "dev"),
        slice=payload.get("slice", "corpus"),
        mine_version=payload.get("mine_version", ""),
        resolve_version=payload.get("resolve_version", ""),
        summary=payload.get("summary", ""),
    )


# ── persistence ───────────────────────────────────────────────────────────────────

def record_path(stem: str, *, root: Path | None = None) -> Path:
    return (root or GOLDSET_DIR) / f"{stem}.json"


def write_record(record: dict, *, root: Path | None = None) -> Path:
    path = record_path(record["stem"], root=root)
    write_json_atomic(path, record)
    return path


def load_records(stems: Iterable[str] | None = None, *,
                 root: Path | None = None) -> dict[str, dict]:
    """Every stored gold record, keyed by stem. Missing files are simply absent."""
    base = root or GOLDSET_DIR
    if not base.is_dir():
        return {}
    out: dict[str, dict] = {}
    wanted = set(stems) if stems is not None else None
    for path in sorted(base.glob("*.json")):
        if path.name in {"public.json", "audit.json", "overrides.json"}:
            continue
        if wanted is not None and path.stem not in wanted:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and payload.get("stem"):
            out[payload["stem"]] = payload
    return out


def admitted(records: dict[str, dict], *, split: str | None = None) -> dict[str, dict]:
    """Only the papers the benchmark scores, optionally restricted to one split."""
    return {
        stem: r for stem, r in sorted(records.items())
        if r.get("admissibility", {}).get("admitted")
        and (split is None or r.get("split") == split)
    }


def write_public(records: dict[str, dict], *, path: Path | None = None) -> Path:
    """The projection the system may read. Four fields, and adding a fifth needs an argument."""
    payload = {
        "gold_version": GOLD_VERSION,
        "papers": [
            {
                "stem": r["stem"],
                "title": r["title"],
                "has_markdown": bool(r.get("has_markdown")),
                "split": r.get("split", "dev"),
            }
            for _, r in sorted(records.items())
            if r.get("admissibility", {}).get("admitted")
        ],
    }
    target = path or PUBLIC_PATH
    write_json_atomic(target, payload)
    return target


def write_audit(records: dict[str, dict], extra: dict[str, Any] | None = None,
                *, path: Path | None = None) -> Path:
    """Every dropped paper and every unresolved name, with its reason. The human's work queue."""
    dropped = {
        stem: {
            "title": r["title"],
            "drop_reason": r["admissibility"]["drop_reason"],
            "excluded_targets": r["admissibility"]["excluded_targets"],
            "names": [t["raw_name"] for t in r["targets"]],
        }
        for stem, r in sorted(records.items())
        if not r.get("admissibility", {}).get("admitted")
    }
    unresolved = [
        {
            "stem": stem, "target_id": t["target_id"], "raw_name": t["raw_name"],
            "referent_type": t["referent_type"],
            "reason": t["resolution"].get("reason", ""),
            "candidates_considered": t["resolution"].get("candidates_considered", []),
        }
        for stem, r in sorted(records.items())
        for t in r["targets"]
        if t["role"] == "retrieval_target" and t["resolution"].get("status") != "resolved"
    ]
    payload = {
        "n_papers": len(records),
        "n_admitted": len(admitted(records)),
        "n_dropped": len(dropped),
        "dropped": dropped,
        "unresolved_names": unresolved,
        **(extra or {}),
    }
    target = path or AUDIT_PATH
    write_json_atomic(target, payload)
    return target


def summarize(records: dict[str, dict]) -> dict:
    """Headline counts for the report and for ``--dry-run``."""
    adm = admitted(records)
    n_scoop = sum(r["admissibility"]["n_scoop_targets"] for r in adm.values())
    n_retrieval = sum(r["admissibility"]["n_retrieval_targets"] for r in adm.values())
    by_split: dict[str, int] = {}
    for r in adm.values():
        by_split[r["split"]] = by_split.get(r["split"], 0) + 1
    return {
        "n_papers": len(records),
        "n_admitted": len(adm),
        "n_dropped": len(records) - len(adm),
        "n_retrieval_targets": n_retrieval,
        "n_scoop_targets": n_scoop,
        "by_split": dict(sorted(by_split.items())),
        "by_stratum": lab.summarize(list(adm.values()))["by_stratum"],
        "citation_split": cit.summarize(
            [t["citation_status"] for r in records.values() for t in r["targets"]
             if t["role"] == "retrieval_target"]
        ),
        "gold_version": GOLD_VERSION,
    }
