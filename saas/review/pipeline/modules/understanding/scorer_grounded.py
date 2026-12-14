"""Stage 9b Pass B — all 7 dimensions in one call, each citing the evidence ledger.

What changed and why, in one paragraph: the previous backend ran seven Claude Agent SDK
agents, each over its own rendering of the paper. Measured on this corpus those seven
renderings were 62-81% byte-identical and totalled ~159k tokens per paper where ~31k would
do, and no section was omitted for all seven dimensions in more than one paper — so the
per-dimension tailoring bought a 20-38% delta at 5.2x the input. Papers here are 17-59k
tokens against a 1M window, so the split was never solving a capacity problem: it bought
specialization by varying the *context*, which is the one lever that multiplies cost, when
specialization is a *prompt* property that costs nothing.

So: one context, one call, seven scores — and every score must cite ledger ids whose quotes
were verified against the paper. ``tools.GROUNDED_SCORE_TOOL`` extends the reason-before-score
ordering ``SCORE_TOOL`` already used by one stage: **ids, then rationale, then number**.

Context order is deliberate. Long stable material first, short varying instruction last —
which is both the lost-in-the-middle mitigation (the paper card is at the head, the ledger at
the tail, bulk prose in the middle where dilution is cheapest) and the shape a prefix cache
wants. Omitted sections appear as *visible stubs*: the model always sees the paper's complete
table of contents and is told exactly what it was not shown, so it can never penalize a paper
for an ablation that was merely withheld from it.
"""
from __future__ import annotations

import logging
import re
from typing import Any

from saas.review.pipeline.infra.tools import (
    DIMENSIONS,
    GROUNDED_SCORE_TOOL,
    SCORE_SCALE_GUIDE,
    _DIMENSION_DESCRIPTIONS,
)
from saas.review.pipeline.modules.shared.utils import build_related_work_context, call_tool_json
from saas.review.pipeline.modules.understanding import ledger as ledger_mod
from saas.review.pipeline.modules.understanding.rubric import (
    DIMENSION_ANCHORS,
    STUB_ROLES,
    section_role,
)

logger = logging.getLogger(__name__)

#: Body budget in characters. Papers here top out near 240k, so this rarely binds; when it
#: does, the largest appendix-role sections are stubbed first.
BODY_BUDGET_CHARS = 170_000

_ARXIV_RE = re.compile(r"arXiv:\s*(\d{4}\.\d{4,5})", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(19[89]\d|20[0-2]\d)\b")


def _reference_facts(raw: str) -> str:
    """References replaced by what a reviewer actually uses them for."""
    years = [int(y) for y in _YEAR_RE.findall(raw)]
    entries = max(raw.count("\n["), raw.count("\n- "), len(_ARXIV_RE.findall(raw)))
    bits = [f"~{entries} entries" if entries else "entry count unclear"]
    if years:
        recent = sum(1 for y in years if y >= max(years) - 2)
        bits.append(f"years {min(years)}-{max(years)}, {recent} from the last three")
    bits.append(f"{len(set(_ARXIV_RE.findall(raw)))} distinct arXiv ids")
    return "; ".join(bits)


def _stub(sec: dict, role: str, reason: str, ledger: dict) -> str:
    subs = [s for s in (sec.get("subheadings") or []) if s]
    ids = [r["id"] for r in ledger.get("records", [])
           if r.get("section") and r["section"].strip() == (sec.get("title") or "").strip()]
    detail = [f"{len(sec.get('raw') or ''):,} chars", reason]
    if subs:
        detail.append("subheadings: " + ", ".join(subs[:6]))
    if ids:
        detail.append("represented by ledger records " + ", ".join(ids[:8]))
    return f"## {sec.get('title', '')}\n[not shown in full — {'; '.join(detail)}]"


def render_body(paper_sections: dict, ledger: dict, budget: int = BODY_BUDGET_CHARS) -> str:
    """The paper in document order: raw by default, visible stubs where not.

    Nothing ever disappears. The previous backend dropped omitted sections with a bare
    ``continue``, which left the model unable to tell "this paper has no ablation" from
    "the ablation was withheld from you" — a distinction that matters enormously for
    `soundness_of_experiments`.
    """
    sections = paper_sections.get("sections", []) if isinstance(paper_sections, dict) else []
    rendered: list[tuple[int, str, int]] = []  # (index, text, cost) in document order
    for i, sec in enumerate(sections):
        role = section_role(sec.get("title", ""))
        raw = (sec.get("raw") or "").strip()
        if role == "references":
            rendered.append((i, _stub(sec, role, _reference_facts(raw), ledger), 0))
        elif role in STUB_ROLES:
            rendered.append((i, _stub(sec, role, "administrative section", ledger), 0))
        else:
            rendered.append((i, f"## {sec.get('title', '')}\n{raw}", len(raw)))

    total = sum(c for _, _, c in rendered)
    if total > budget:
        # Over budget: stub the largest appendix-role sections first, then the largest of
        # anything else. Still visible, still counted.
        order = sorted(
            (i for i, _, c in rendered if c),
            key=lambda i: (section_role(sections[i].get("title", "")) != "appendix",
                           -len(sections[i].get("raw") or "")),
        )
        for i in order:
            if total <= budget:
                break
            cost = len(sections[i].get("raw") or "")
            rendered[i] = (i, _stub(sections[i], section_role(sections[i].get("title", "")),
                                    "elided to fit the context budget", ledger), 0)
            total -= cost
    return "\n\n".join(text for _, text, _ in rendered)


def _paper_card(paper_sections: dict) -> str:
    """Title, abstract and the complete section outline with sizes — the paper's shape."""
    sections = paper_sections.get("sections", []) if isinstance(paper_sections, dict) else []
    front = next((s for s in sections if section_role(s.get("title", "")) in ("front", "abstract")), None)
    head = ((front or {}).get("raw") or "")[:2500].strip()
    outline = "\n".join(
        f"  {i + 1:2}. {s.get('title', '')}  ({len(s.get('raw') or ''):,} chars, "
        f"role={section_role(s.get('title', ''))})"
        for i, s in enumerate(sections)
    )
    return f"=== PAPER CARD ===\n{head}\n\n--- full section outline ---\n{outline}"


_SYSTEM = (
    "You are a meticulous peer reviewer for top ML/CS venues. You are scoring ONE paper on 7 "
    "quality dimensions.\n\n"
    "{scale}\n\n"
    "You are given the paper, an evidence ledger, and per-dimension anchors. The ledger is "
    "the checkable part: every record was extracted from this paper and its quote was "
    "verified character-for-character against the source. Records marked [UNVERIFIED QUOTE] "
    "could not be located — treat them with suspicion. Records of kind 'absence' record "
    "something the paper does NOT contain, and were each corroborated against the full text.\n\n"
    "For every dimension, in this order: name the ledger record ids you are relying on, "
    "write the rationale that reads them, then choose the score the rationale implies. Cite "
    "ids inline as [E007]. Never invent an id. If the ledger carries nothing bearing on a "
    "dimension, cite nothing and say so — the scale reserves 5 for exactly that.\n\n"
    "Sections shown as '[not shown in full — …]' exist in the paper but were not included "
    "here. Do not treat them as missing content; the ledger records named in the stub stand "
    "in for them.\n\n"
    "You must NOT use this paper's peer reviews, ratings, rebuttals or accept/reject "
    "decision. Score on merits only."
)


def build_context(paper_sections: dict, ledger: dict, summaries: dict | None = None) -> str:
    """The user message: card, body, related work, ledger — then nothing dimension-specific.

    Everything here is identical for all 7 dimensions by construction, because all 7 are
    answered in one call. That is the whole cost argument.
    """
    related = build_related_work_context(summaries or {})
    anchors = "\n\n".join(
        f"### {dim}\n{_DIMENSION_DESCRIPTIONS[dim].splitlines()[0]}\n{DIMENSION_ANCHORS[dim]}\n"
        f"ledger records tagged for this dimension: "
        f"{', '.join(ledger_mod.relevant_ids(ledger, dim)) or '(none)'}"
        for dim in DIMENSIONS
    )
    return "\n\n".join(filter(None, [
        _paper_card(paper_sections),
        "=== PAPER ===",
        render_body(paper_sections, ledger),
        related.strip() or None,
        "=== EVIDENCE LEDGER ===",
        ledger_mod.format_ledger(ledger),
        "=== DIMENSION ANCHORS ===",
        anchors,
        "Now call submit_grounded_scores for all 7 dimensions.",
    ]))


def _audit(payload: dict, ledger: dict) -> dict:
    """Resolve every citation against the ledger. A score citing nothing verifiable is
    reported as ungrounded — it is not silently rewritten."""
    known = {r["id"]: r for r in ledger.get("records", [])}
    out: dict[str, dict] = {}
    for dim in DIMENSIONS:
        entry = payload.get(dim) if isinstance(payload, dict) else None
        entry = entry if isinstance(entry, dict) else {}
        cited = [str(i).strip() for i in (entry.get("cited_record_ids") or [])]
        resolved = [i for i in cited if i in known]
        verified = [i for i in resolved if known[i].get("quote_verified") is not False]
        try:
            score = max(1, min(10, int(entry.get("score"))))
        except (TypeError, ValueError):
            score = 5
        out[dim] = {
            "rationale": str(entry.get("rationale") or "(no rationale returned)").strip(),
            "score": score,
            "cited_record_ids": cited,
            "resolved_ids": resolved,
            "invented_ids": [i for i in cited if i not in known],
            "grounded": bool(verified),
        }
    return out


def score_paper_grounded(
    paper_sections: dict,
    summaries: dict,
    vendor: Any,
    paper_md: str,
    ledger: dict | None = None,
) -> tuple[dict, dict, dict]:
    """``(scores, judgments, ledger)`` — the 7 dimensions, their audit trail, the evidence.

    ``scores`` keeps the exact ``{dim: {rationale, score}}`` shape every consumer expects, so
    nothing downstream changes.
    """
    if ledger is None:
        ledger = ledger_mod.build_ledger(paper_md, paper_sections, vendor)

    system = _SYSTEM.format(scale=SCORE_SCALE_GUIDE)
    user = build_context(paper_sections, ledger, summaries)
    logger.info("[scorer] one context, %d chars, %d ledger records",
                len(user), len(ledger.get("records", [])))

    payload = call_tool_json(vendor, GROUNDED_SCORE_TOOL, system, user,
                             max_tokens=8192, thinking=False)
    judgments = _audit(payload if isinstance(payload, dict) else {}, ledger)
    scores = {d: {"rationale": j["rationale"], "score": j["score"]} for d, j in judgments.items()}

    grounded = sum(1 for j in judgments.values() if j["grounded"])
    invented = sum(len(j["invented_ids"]) for j in judgments.values())
    logger.info("[scorer] %d/7 dimensions grounded in verified evidence; %d invented ids",
                grounded, invented)
    return scores, judgments, ledger
