"""Stage 9b Pass A — read the paper once, into checkable evidence.

The scorer used to ask seven agents to read seven tailored renderings of the same paper and
each return prose. Nothing about that was checkable: a rationale citing "Section 5" cannot be
verified, and every consumer downstream discards the prose anyway.

Here one pass produces *records*, each pinning a reviewable fact to a verbatim span. The span
is then located in the paper by :mod:`review_pipeline.modules.shared.textmatch` — the same
matcher the novelty gate already trusts for claim quotes — so a hallucinated quote is caught
before any judgment reads it. Pass B cites record ids, which makes a score traceable to
characters in the paper.

Two design points worth stating, because both are easy to get wrong:

**Ids are assigned here, never by the model.** ``p01_e2_novelty_gate/schemas.py`` learned this
already: asked to invent stable unique ids, models produce duplicates, gaps and drift between
calls. The model returns unordered records; ``E001…`` is ours.

**Absence is evidence.** "No error bars anywhere" is often the single most decision-relevant
fact about a paper, and it cannot be quoted. Absence records carry no quote and are instead
corroborated by a deterministic probe over the markdown — if the probe finds the thing the
model said was missing, the record is dropped. That catches the most damaging hallucination
class in review scoring: inventing a missing thing that is present.
"""
from __future__ import annotations

import concurrent.futures
import logging
import re
from typing import Any, TypedDict

from review_pipeline.infra.tools import DIMENSIONS, EVIDENCE_LEDGER_TOOL
from review_pipeline.modules.shared import textmatch
from review_pipeline.modules.shared.utils import call_tool_json
from review_pipeline.modules.understanding.rubric import (
    SHARDS,
    STUB_ROLES,
    section_role,
)

logger = logging.getLogger(__name__)

PROMPT_VERSION = "ledger.v1"

#: Longest excerpt sent to one shard call. Shards are role-partitioned so this rarely binds;
#: when it does, the *tail* is kept as well as the head — a results section truncated at the
#: front loses the numbers, truncated in the middle loses less.
_MAX_SHARD_CHARS = 90_000


class LedgerRecord(TypedDict, total=False):
    id: str
    kind: str
    section: str
    quote: str
    note: str
    dimensions: list[str]
    polarity: str
    quote_verified: bool | None
    char_start: int | None
    char_end: int | None
    #: Which document ``quote`` and the offsets belong to. Absent or ``None`` means the target
    #: paper's markdown — the original and overwhelmingly common case, so nothing needs
    #: migrating. A value like ``"arXiv:2410.07698"`` means the quote was copied from *that*
    #: document and was verified against it, which matters because a record quoting a candidate
    #: paper's abstract can never be located in the target and would otherwise be stamped
    #: unverified and silently excluded from every groundedness count.
    source_ref: str | None


class Ledger(TypedDict):
    prompt_version: str
    records: list[LedgerRecord]
    stats: dict[str, Any]


# ── absence probes ────────────────────────────────────────────────────────────────
# Cheap regexes over the whole markdown. Each answers "is the thing the model called missing
# actually present?". A hit contradicts the absence claim and the record is dropped.
_PROBES: dict[str, re.Pattern[str]] = {
    "variance": re.compile(r"±|\bstd\b|standard deviation|std\.?\s*dev|standard error|"
                           r"error bar|confidence interval|\bCI\b|\bseeds?\b|\bp\s*[<=]\s*0\.",
                           re.IGNORECASE),
    "code_release": re.compile(r"github\.com|gitlab\.com|zenodo|huggingface\.co|"
                               r"code (?:is |will be )?(?:available|released)|anonymous\.4open",
                               re.IGNORECASE),
    "ablation": re.compile(r"\bablat", re.IGNORECASE),
    "limitations": re.compile(r"\blimitations?\b", re.IGNORECASE),
    "human_eval": re.compile(r"human (?:evaluation|study|annotat)|annotators?\b", re.IGNORECASE),
    "compute": re.compile(r"\bGPU|\bA100|\bH100|\bTPU|GPU-hours?|\bV100", re.IGNORECASE),
}

#: Which probe a given absence note is about. Matched against the note text.
_PROBE_HINTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("variance", re.compile(r"error bar|variance|std|standard deviation|seed|significan",
                            re.IGNORECASE)),
    ("code_release", re.compile(r"\bcode\b|reproduc|artifact|repository", re.IGNORECASE)),
    ("ablation", re.compile(r"\bablat", re.IGNORECASE)),
    ("limitations", re.compile(r"\blimitation", re.IGNORECASE)),
    ("human_eval", re.compile(r"human eval|human study|annotat", re.IGNORECASE)),
    ("compute", re.compile(r"\bcompute\b|\bGPU\b|hardware|training cost", re.IGNORECASE)),
)


def _probe_for(note: str) -> str | None:
    for name, pattern in _PROBE_HINTS:
        if pattern.search(note or ""):
            return name
    return None


# ── prompts ───────────────────────────────────────────────────────────────────────
_SYSTEM = (
    "You are building an evidence base that expert peer reviewers will reason over. You are "
    "NOT reviewing the paper: do not praise it, criticize it, or assign any score.\n\n"
    "For the excerpt you are given, emit records that a reviewer would want to weigh. Each "
    "record quotes the paper VERBATIM — copy the characters exactly as they appear, "
    "including any odd spacing or hyphenation. A quote that has been paraphrased or tidied "
    "will fail verification and be discarded.\n\n"
    "Prefer records that are specific and checkable: a number with its metric and dataset, a "
    "named baseline, a stated assumption, an explicit claim of novelty, an admitted "
    "limitation. Skip filler.\n\n"
    "You may also record what is NOT there, using kind='absence' with an empty quote — for "
    "example missing variance/error bars, no released code, no ablation, no limitations "
    "section. Only record an absence you actually checked for; each is verified against the "
    "full paper afterwards and dropped if wrong."
)

_USER = (
    "Paper sections below (shard: {shard}). Emit at most {budget} records, then call "
    "submit_evidence_records.\n\n{body}"
)


def _shard_body(sections: list[dict], roles: tuple[str, ...]) -> str:
    parts: list[str] = []
    for sec in sections:
        role = section_role(sec.get("title", ""))
        if role not in roles or role in STUB_ROLES:
            continue
        raw = (sec.get("raw") or "").strip()
        if not raw:
            continue
        if len(raw) > _MAX_SHARD_CHARS:
            head = raw[: _MAX_SHARD_CHARS // 2]
            tail = raw[-_MAX_SHARD_CHARS // 2:]
            raw = f"{head}\n\n[… {len(raw) - _MAX_SHARD_CHARS:,} characters elided …]\n\n{tail}"
        parts.append(f"## {sec.get('title', '')}\n{raw}")
    return "\n\n".join(parts)


def _extract_shard(name: str, body: str, budget: int, vendor: Any) -> list[dict]:
    if not body.strip():
        return []
    try:
        payload = call_tool_json(
            vendor, EVIDENCE_LEDGER_TOOL, _SYSTEM,
            _USER.format(shard=name, budget=budget, body=body),
            max_tokens=8192, thinking=False,
        )
    except Exception as exc:  # noqa: BLE001 — one bad shard must not lose the others
        logger.warning("[ledger] shard %r failed: %s", name, exc)
        return []
    records = payload.get("records") if isinstance(payload, dict) else None
    return [r for r in (records or []) if isinstance(r, dict)][:budget]


# ── assembly ──────────────────────────────────────────────────────────────────────

def _clean(record: dict) -> LedgerRecord | None:
    kind = str(record.get("kind") or "").strip()
    quote = str(record.get("quote") or "").strip()
    note = str(record.get("note") or "").strip()
    if not note or (kind != "absence" and len(quote) < 10):
        return None
    dims = [d for d in (record.get("dimensions") or []) if d in DIMENSIONS]
    cleaned: LedgerRecord = {
        "kind": kind or "claim",
        "section": str(record.get("section") or "").strip(),
        "quote": quote,
        "note": note,
        "dimensions": dims or list(DIMENSIONS[:1]),
        "polarity": record.get("polarity") if record.get("polarity") in
                    ("supports", "undercuts", "neutral") else "neutral",
    }
    # This function deliberately rebuilds the record rather than copying it, so anything the
    # model invented is dropped. ``source_ref`` has to be listed explicitly to survive that.
    if record.get("source_ref"):
        cleaned["source_ref"] = str(record["source_ref"]).strip()
    return cleaned


def _dedupe(records: list[LedgerRecord]) -> list[LedgerRecord]:
    """Drop records whose normalized quote is already present — shards can overlap on a
    figure caption the converter emitted twice."""
    seen: set[str] = set()
    out: list[LedgerRecord] = []
    for rec in records:
        key = textmatch.normalize(rec["quote"])[:160] if rec["quote"] else f"absence::{rec['note'][:80].lower()}"
        if key in seen:
            continue
        seen.add(key)
        out.append(rec)
    return out


def _verify(records: list[LedgerRecord], paper_md: str) -> tuple[list[LedgerRecord], int]:
    """Locate every quote in the paper; corroborate every absence with a probe.

    Returns ``(kept, n_absence_dropped_by_probe)``. Records carrying a ``source_ref`` are
    skipped: their quote belongs to another document and was verified by whoever produced them,
    so locating it in the target would fail by construction.
    """
    probes = {name: bool(pattern.search(paper_md)) for name, pattern in _PROBES.items()}
    kept: list[LedgerRecord] = []
    dropped = 0
    for rec in records:
        if rec.get("source_ref"):
            kept.append(rec)
            continue
        if rec["kind"] == "absence":
            probe = _probe_for(rec["note"])
            if probe is not None and probes.get(probe):
                logger.info("[ledger] dropped absence contradicted by probe %r: %s",
                            probe, rec["note"][:70])
                dropped += 1
                continue
            rec["quote_verified"] = None
            kept.append(rec)
            continue
        ok, start, end = textmatch.locate(rec["quote"], paper_md)
        rec["quote_verified"] = bool(ok)
        rec["char_start"], rec["char_end"] = start, end
        kept.append(rec)
    return kept, dropped


def build_ledger(paper_md: str, paper_sections: dict, vendor: Any,
                 workers: int = 4) -> Ledger:
    """Read the paper once and return its verified evidence ledger."""
    sections = paper_sections.get("sections", []) if isinstance(paper_sections, dict) else []
    jobs = [(name, _shard_body(sections, roles), budget) for name, roles, budget in SHARDS]
    jobs = [j for j in jobs if j[1].strip()]

    raw: list[dict] = []
    if jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, len(jobs)))) as pool:
            futures = [pool.submit(_extract_shard, n, b, k, vendor) for n, b, k in jobs]
            for fut in concurrent.futures.as_completed(futures):
                raw.extend(fut.result())

    cleaned = [c for c in (_clean(r) for r in raw) if c is not None]
    records, n_probe_dropped = _verify(_dedupe(cleaned), paper_md)
    # Ids last, over the final ordering, so they are dense and stable.
    records.sort(key=lambda r: (r["kind"], r["section"]))
    for i, rec in enumerate(records, 1):
        rec["id"] = f"E{i:03d}"

    stats = ledger_stats(records, shards=[j[0] for j in jobs],
                         n_absence_dropped_by_probe=n_probe_dropped)
    logger.info("[ledger] %d records, %s quotes verified, %d absence",
                len(records),
                f"{stats['quote_verified_rate']:.0%}" if stats["quote_verified_rate"] is not None else "n/a",
                stats["n_absence"])
    return {"prompt_version": PROMPT_VERSION, "records": records, "stats": stats}


def ledger_stats(
    records: list[LedgerRecord],
    *,
    shards: list[str] | None = None,
    n_absence_dropped_by_probe: int = 0,
) -> dict[str, Any]:
    """Summary counts over a record list.

    Extracted from :func:`build_ledger` so it can be recomputed after :func:`merge` — a merged
    ledger whose stats still describe only the first half is worse than no stats.

    Two fields replace the old ``n_dropped_unverified``, which was hard-coded to ``0`` and
    misleading in both directions: unverified quotes are **kept** (and were uncounted), while
    absence records contradicted by a probe genuinely **are** dropped (and were also uncounted).
    ``n_unverified_kept`` and ``n_absence_dropped_by_probe`` say what actually happens.
    """
    verifiable = [r for r in records if r["kind"] != "absence" and not r.get("source_ref")]
    verified = [r for r in verifiable if r.get("quote_verified")]
    external = [r for r in records if r.get("source_ref")]
    external_ok = [r for r in external if r.get("quote_verified")]
    return {
        "n_records": len(records),
        "n_absence": sum(1 for r in records if r["kind"] == "absence"),
        "n_unverified_kept": sum(1 for r in records if r.get("quote_verified") is False),
        "n_absence_dropped_by_probe": n_absence_dropped_by_probe,
        "quote_verified_rate": round(len(verified) / len(verifiable), 4) if verifiable else None,
        # Reported separately: an external quote is verified against the document it came from,
        # so averaging it into the paper's rate would conflate two different measurements.
        "n_external": len(external),
        "external_quote_verified_rate": (round(len(external_ok) / len(external), 4)
                                         if external else None),
        "by_kind": {k: sum(1 for r in records if r["kind"] == k) for k in
                    sorted({r["kind"] for r in records})},
        "coverage_by_dimension": {d: sum(1 for r in records if d in r["dimensions"])
                                  for d in DIMENSIONS},
        "shards": shards or [],
    }


def merge(ledger: Ledger, extra: list[LedgerRecord]) -> Ledger:
    """Append externally-produced records to a ledger and recompute its stats.

    Used to fold prior-work evidence (built by :mod:`review_pipeline.modules.novelty`) into the
    paper's own ledger, so both Stage 9b backends read one list and neither ``_audit`` has to
    learn about a second evidence source.

    ``extra`` must already carry ids, and those ids must not collide with the ledger's own.
    Renumbering here would invalidate every cached judgement that cites an ``E###``, which is
    why the prior-work pack uses its own ``N###`` namespace rather than continuing the sequence.
    """
    if not extra:
        return ledger
    existing = {r.get("id") for r in ledger.get("records", [])}
    clashes = sorted(existing & {r.get("id") for r in extra})
    if clashes:
        raise ValueError(f"cannot merge: ids already in the ledger: {', '.join(clashes[:5])}")
    missing = [r for r in extra if not r.get("id")]
    if missing:
        raise ValueError(f"cannot merge: {len(missing)} record(s) carry no id")

    records = [*ledger.get("records", []), *extra]
    stats = ledger_stats(records, shards=(ledger.get("stats") or {}).get("shards"),
                         n_absence_dropped_by_probe=(ledger.get("stats") or {}).get(
                             "n_absence_dropped_by_probe", 0))
    return {**ledger, "records": records, "stats": stats}


# ── auditing a Pass B judgment ────────────────────────────────────────────────────

#: Substituted when a backend returns no usable score. Reported as ``defaulted``, never
#: silently averaged in — see :func:`audit_citations`.
DEFAULT_SCORE = 5


def audit_citations(
    ledger: Ledger | dict | None,
    *,
    cited_ids: Any,
    rationale: Any,
    score: Any,
    missing_rationale: str,
) -> dict:
    """Resolve one dimension's citations against the ledger, identically for both backends.

    Lives here rather than in either backend because the two had drifted: ``scorer_grounded``
    substituted a 5 for an unparseable score without recording that it had, while
    ``agent_scorer`` set a ``defaulted`` flag. The p04 ablation compares the backends on
    exactly that field via ``j.get("defaulted")``, so the grounded arm scored a structural
    zero defaults whatever actually happened, in the direction that flattered it.

    An ungrounded or defaulted judgment is *reported*, never rewritten — clamping a score
    toward the middle would be an untested intervention on the metric under comparison.
    """
    known = {r["id"]: r for r in (ledger or {}).get("records", [])}
    cited = [str(i).strip() for i in (cited_ids or []) if str(i).strip()]
    resolved = [i for i in cited if i in known]
    verified = [i for i in resolved if known[i].get("quote_verified") is not False]
    try:
        clamped, defaulted = max(1, min(10, int(score))), False
    except (TypeError, ValueError):
        clamped, defaulted = DEFAULT_SCORE, True
    return {
        "rationale": str(rationale or missing_rationale).strip(),
        "score": clamped,
        "cited_record_ids": cited,
        "resolved_ids": resolved,
        "invented_ids": [i for i in cited if i not in known],
        "grounded": bool(verified),
        # Explicit so a consumer can drop defaulted dimensions instead of averaging them in.
        "defaulted": defaulted,
    }


# ── rendering for Pass B ──────────────────────────────────────────────────────────

def format_ledger(ledger: Ledger) -> str:
    """The ledger as a prompt block, grouped by kind, one line per record.

    Unverified quotes are marked rather than removed: a reviewer should be able to see that
    the extractor produced something it could not stand behind, and Pass B is told to weigh
    them accordingly.
    """
    records = ledger.get("records", [])
    if not records:
        return "(no evidence records were extracted for this paper)"
    lines: list[str] = []
    for kind in sorted({r["kind"] for r in records}):
        lines.append(f"\n### {kind}")
        for rec in (r for r in records if r["kind"] == kind):
            mark = "" if rec.get("quote_verified") is not False else "  [UNVERIFIED QUOTE]"
            where = f" §{rec['section']}" if rec.get("section") else ""
            body = f'"{rec["quote"]}"' if rec["quote"] else "(nothing found in the paper)"
            # ``source_ref`` names the document a quote came from when it is not this paper.
            # Without it a reader cannot tell an admission by the authors from a sentence
            # lifted out of a competing paper's abstract — opposite meanings, same shape.
            origin = f" [from {rec['source_ref']}]" if rec.get("source_ref") else ""
            # Polarity was collected and validated from the first version of this module and
            # then never rendered, so the extractor was paying to produce a field no reader saw.
            stance = (f"  [{rec['polarity']}]"
                      if rec.get("polarity") and rec["polarity"] != "neutral" else "")
            lines.append(f"[{rec['id']}]{where}{origin} {body} — {rec['note']}{stance}{mark}")
    return "\n".join(lines)


def relevant_ids(ledger: Ledger, dim: str, k: int = 12) -> list[str]:
    """Ids the extractor tagged for this dimension — a pointer list, not a filter.

    Pass B always sees the whole ledger. Cross-dimension evidence (a limitation admitted in
    the conclusion bearing on `claims_well_supported`) is exactly what per-dimension slicing
    used to destroy, so this only nudges attention.

    The budget is split evenly across **id prefixes**. A paper's own evidence is ``E###`` and
    prior-work evidence is ``N###``; taking a flat first-``k`` would let whichever namespace
    sorts first consume the entire pointer list, and for `originality` — where the pack can run
    to twenty-odd records — that would push every one of the paper's own novelty statements out
    of view.
    """
    hits = [r["id"] for r in ledger.get("records", []) if dim in r.get("dimensions", [])]
    prefixes = sorted({h[0] for h in hits if h})
    if len(prefixes) < 2:
        return hits[:k]
    share = max(1, k // len(prefixes))
    picked = [h for p in prefixes for h in [x for x in hits if x.startswith(p)][:share]]
    # Any budget the smaller namespaces left unspent goes back to the rest, in original order.
    if len(picked) < k:
        picked += [h for h in hits if h not in set(picked)][:k - len(picked)]
    return [h for h in hits if h in set(picked)][:k]
