"""Rendering a paper into a scoring context — shared by both Stage 9b backends.

``scorer_grounded`` renders one context for all 7 dimensions; ``agent_scorer`` renders one per
dimension from that dimension's ``.claude/scoring-agents/`` recipe. They are the same
operation with a different section disposition, so it lives here once rather than twice.

The invariant this module exists to enforce: **the paper's table of contents is always
complete**. A section is shown in full, or shown as a stub that states its size, its
subheadings and the ledger records standing in for it — but the heading is always there. The
pre-redesign scorer dropped unselected sections with a bare ``continue``, which left the model
unable to distinguish "this paper has no ablation study" from "the ablation study was withheld
from you", and it penalized papers for the second. Silent omission is still reachable, but only
through an explicit ``omit`` in a recipe, and only the ablation variants use it.

Ordering is deliberate and is the same in both backends: paper card, body, related work,
ledger, then the short varying instruction. Long stable material first and short varying
instruction last is both the lost-in-the-middle mitigation (Liu et al. 2023 — the card at the
head, the dense ledger at the recency-privileged tail, bulk prose in the middle where dilution
is cheapest) and the shape a prefix cache wants.
"""
from __future__ import annotations

import re
from typing import Any, Protocol

from review_pipeline.modules.understanding.rubric import STUB_ROLES, section_role

#: Body budget in characters. Papers in this corpus top out near 240k, so this rarely binds;
#: when it does, the largest appendix-role sections are stubbed first — still visible, still
#: counted, never silently gone.
BODY_BUDGET_CHARS = 170_000

_ARXIV_RE = re.compile(r"arXiv:\s*(\d{4}\.\d{4,5})", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(19[89]\d|20[0-2]\d)\b")


class Recipe(Protocol):
    """Anything that can say how a section role should be rendered.

    Structurally typed so this module does not import ``agent_defs`` (which imports the tool
    registry, which nothing here needs). ``agent_defs.SectionRecipe`` satisfies it.
    """

    def disposition(self, role: str) -> str:  # "raw" | "stub" | "omit"
        ...


class _GroundedRecipe:
    """The single-context default: everything raw except references and admin sections.

    References become derived facts — ten thousand characters of citation strings is the worst
    signal-per-token in a paper — and admin sections say nothing about quality. Note that
    ``value_to_research_community`` is the one dimension for which admin sections *are*
    evidence, which is exactly the kind of thing a per-dimension recipe can express and this
    shared default cannot.
    """

    def disposition(self, role: str) -> str:
        return "stub" if role in STUB_ROLES else "raw"


DEFAULT_RECIPE: Recipe = _GroundedRecipe()


def reference_facts(raw: str) -> str:
    """References replaced by what a reviewer actually uses them for.

    Entry count, year span, how many are recent, and how many distinct arXiv ids — enough to
    judge whether a bibliography is shallow, stale, or appropriately current, at ~1% of the
    tokens the citation strings would cost.
    """
    years = [int(y) for y in _YEAR_RE.findall(raw)]
    entries = max(raw.count("\n["), raw.count("\n- "), len(_ARXIV_RE.findall(raw)))
    bits = [f"~{entries} entries" if entries else "entry count unclear"]
    if years:
        recent = sum(1 for y in years if y >= max(years) - 2)
        bits.append(f"years {min(years)}-{max(years)}, {recent} from the last three")
    bits.append(f"{len(set(_ARXIV_RE.findall(raw)))} distinct arXiv ids")
    return "; ".join(bits)


def _ledger_ids_for(sec: dict, ledger: dict) -> list[str]:
    title = (sec.get("title") or "").strip()
    return [
        r["id"] for r in (ledger or {}).get("records", [])
        if r.get("section") and r["section"].strip() == title
    ]


def stub(sec: dict, reason: str, ledger: dict) -> str:
    """A withheld section, rendered so the agent knows precisely what it is missing."""
    subs = [s for s in (sec.get("subheadings") or []) if s]
    ids = _ledger_ids_for(sec, ledger)
    detail = [f"{len(sec.get('raw') or ''):,} chars", reason]
    if subs:
        detail.append("subheadings: " + ", ".join(subs[:6]))
    if ids:
        detail.append("represented by ledger records " + ", ".join(ids[:8]))
    return f"## {sec.get('title', '')}\n[not shown in full — {'; '.join(detail)}]"


def render_body(
    paper_sections: dict,
    ledger: dict | None = None,
    recipe: Recipe | None = None,
    budget: int = BODY_BUDGET_CHARS,
) -> str:
    """The paper in document order, each section raw, stubbed, or omitted per ``recipe``."""
    ledger = ledger or {}
    recipe = recipe or DEFAULT_RECIPE
    sections = paper_sections.get("sections", []) if isinstance(paper_sections, dict) else []

    rendered: list[tuple[int, str, int]] = []  # (index, text, char cost) in document order
    for i, sec in enumerate(sections):
        role = section_role(sec.get("title", ""))
        how = recipe.disposition(role)
        raw = (sec.get("raw") or "").strip()
        if how == "omit":
            continue
        if how == "raw" and role != "references":
            rendered.append((i, f"## {sec.get('title', '')}\n{raw}", len(raw)))
        elif role == "references":
            # Never sent raw even when a recipe asks: the facts carry the reviewable signal and
            # the strings are pure cost. A recipe wanting real citations should read the ledger.
            rendered.append((i, stub(sec, reference_facts(raw), ledger), 0))
        elif role in STUB_ROLES:
            rendered.append((i, stub(sec, "administrative section", ledger), 0))
        else:
            rendered.append((i, stub(sec, "not selected for this dimension", ledger), 0))

    total = sum(cost for _, _, cost in rendered)
    if total > budget:
        # Over budget: stub the largest appendix-role sections first, then the largest of
        # anything else. Deterministic, and the stub still names the ledger records.
        by_index = {i: n for n, (i, _, _) in enumerate(rendered)}
        order = sorted(
            (i for i, _, cost in rendered if cost),
            key=lambda i: (section_role(sections[i].get("title", "")) != "appendix",
                           -len(sections[i].get("raw") or "")),
        )
        for i in order:
            if total <= budget:
                break
            cost = len(sections[i].get("raw") or "")
            rendered[by_index[i]] = (i, stub(sections[i], "elided to fit the context budget",
                                             ledger), 0)
            total -= cost

    return "\n\n".join(text for _, text, _ in rendered)


def paper_card(paper_sections: dict) -> str:
    """Title, abstract and the complete section outline with sizes — the paper's shape.

    Always the full outline, including sections the recipe stubs or omits, so an agent can see
    that a paper *has* an ablation section even when it was not shown one.
    """
    sections = paper_sections.get("sections", []) if isinstance(paper_sections, dict) else []
    front = next(
        (s for s in sections if section_role(s.get("title", "")) in ("front", "abstract")),
        None,
    )
    head = ((front or {}).get("raw") or "")[:2500].strip()
    outline = "\n".join(
        f"  {i + 1:2}. {s.get('title', '')}  ({len(s.get('raw') or ''):,} chars, "
        f"role={section_role(s.get('title', ''))})"
        for i, s in enumerate(sections)
    )
    return f"=== PAPER CARD ===\n{head}\n\n--- full section outline ---\n{outline}"


def section_role_counts(paper_sections: dict) -> dict[str, int]:
    """``{role: n}`` for a paper — reported in run manifests so an ablation can tell whether a
    recipe difference actually bit on a given paper, or the paper simply had no such sections."""
    sections = paper_sections.get("sections", []) if isinstance(paper_sections, dict) else []
    counts: dict[str, int] = {}
    for sec in sections:
        role = section_role(sec.get("title", ""))
        counts[role] = counts.get(role, 0) + 1
    return counts


def describe_disposition(paper_sections: dict, recipe: Recipe) -> dict[str, Any]:
    """What this recipe did to this paper: counts and the titles it withheld.

    Cheap, deterministic, and the thing you want in the artifact when a score looks wrong —
    "was this agent even shown the experiments?" should be answerable without a rerun.
    """
    sections = paper_sections.get("sections", []) if isinstance(paper_sections, dict) else []
    buckets: dict[str, list[str]] = {"raw": [], "stub": [], "omit": []}
    chars = {"raw": 0, "stub": 0, "omit": 0}
    for sec in sections:
        role = section_role(sec.get("title", ""))
        how = recipe.disposition(role)
        if how == "raw" and role == "references":
            how = "stub"  # render_body always stubs references; report what actually happened
        buckets[how].append(sec.get("title", ""))
        chars[how] += len(sec.get("raw") or "")
    return {
        "n_raw": len(buckets["raw"]),
        "n_stub": len(buckets["stub"]),
        "n_omit": len(buckets["omit"]),
        "chars_raw": chars["raw"],
        "chars_withheld": chars["stub"] + chars["omit"],
        "stubbed_titles": buckets["stub"],
        "omitted_titles": buckets["omit"],
    }
