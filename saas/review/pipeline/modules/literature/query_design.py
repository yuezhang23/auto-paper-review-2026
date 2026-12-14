from __future__ import annotations

import re

from saas.review.pipeline.infra.clients import LLMVendor
from saas.review.pipeline.infra.tools import PAPER_PROFILE_TOOL, PROFILE_QUERY_TOOL
from saas.review.pipeline.modules.shared.utils import call_tool_json

# ── Query-context selection ──────────────────────────────────────────────────
# Feeding a paper's whole text to the literature-search query generator wastes context on
# material that says nothing about the paper's problem / method / benchmarks: the reference
# list and the appendices/supplementary sections. These helpers pick the query-relevant
# sections out of a ``paper_structure`` so Module 3 can ground its queries on the core content.

# Leading section label to strip for matching: "1", "3.2", "A", "A.", "IV" + a separator.
_LEADING_LABEL_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*|[a-z](?:\.\d+)*|[ivxlcdm]+)[.):]?\s+", re.IGNORECASE
)
# Sections dropped even when they sit before References (they carry no query signal).
_QUERY_DENY_SUBSTRINGS = (
    "acknowledg", "broader impact", "ethics", "impact statement",
    "reproducibility statement", "checklist",
)


def _normalize_title(title: str) -> str:
    """Lowercase, drop a leading section label ('1', '3.2', 'A.', roman), collapse whitespace —
    so 'A RELATED WORK' / '2 Related Works' compare cleanly."""
    t = (title or "").replace("*", "").replace("`", "").strip().lower()
    t = _LEADING_LABEL_RE.sub("", t, count=1)
    return re.sub(r"\s+", " ", t).strip(" .:-")


def select_query_sections(paper_structure: dict | None) -> tuple[list[dict], list[str]]:
    """Split a ``paper_structure`` into (kept, dropped_titles) for query generation.

    Keeps the sections that inform "find related work" (problem, method, related work,
    benchmarks) and drops the rest: everything from the References section onward (the reference
    list and all appendices — including lettered ones a title-keyword filter would miss), plus a
    small deny-list (acknowledgments / ethics / broader-impact / reproducibility / checklist).
    """
    sections = (paper_structure or {}).get("sections", []) or []
    # Truncate at the first References/Bibliography section — drop it and everything after.
    cut = len(sections)
    for i, sec in enumerate(sections):
        norm = _normalize_title(sec.get("title", ""))
        if norm.startswith("reference") or norm.startswith("bibliograph"):
            cut = i
            break
    kept: list[dict] = []
    dropped: list[str] = [s.get("title", "") for s in sections[cut:]]
    for sec in sections[:cut]:
        norm = _normalize_title(sec.get("title", ""))
        if any(bad in norm for bad in _QUERY_DENY_SUBSTRINGS):
            dropped.append(sec.get("title", ""))
        else:
            kept.append(sec)
    return kept, dropped


# ── Stage 3a — paper profiling (question→answer dictionary) ──────────────────
# The five questions the profiler answers about the paper. The keys match
# PAPER_PROFILE_TOOL's fields; the values are the human-readable questions that become the
# keys of the profile's ``qa`` dictionary (a literal question→answer mapping).
PROFILE_QUESTIONS = {
    "problem": "What is the core problem or research question the paper addresses?",
    "prior_work": "What relevant work has already been done on this problem?",
    "open_challenges": "What problems or challenges remain unsolved by prior work?",
    "target_problems": "Which of these problems is the paper's proposed idea designed to solve?",
    "methodology": "What methodology, framework, or methods does the paper use to solve the target problems?",
}

_PROFILE_SYSTEM_PREAMBLE = """\
You are an expert academic paper analyst helping to ground a paper review in prior work.
You will be given the query-relevant sections of a research paper (the reference list and
appendices are omitted). Read them, decide which 3-4 sections best cover the paper's proposed
idea, and profile the paper by answering a fixed set of questions grounded in those sections.
"""

_QUERY_SYSTEM_PREAMBLE = """\
You are an expert academic paper analyst. You will be given a structured profile of a research
paper as question→answer pairs. Your task: turn that profile into arXiv search queries that
retrieve the most relevant related work — prioritizing the paper's methodology and the specific
problem it solves.
"""


def build_paper_profile(
    paper_structure: dict | None,
    fallback_md: str | None = None,
    venue: str = "ICLR",
    vendor: LLMVendor | None = None,
    extra_context: str | None = None,
) -> dict:
    """Profile the target paper into a question→answer dictionary (Stage 3a).

    The model reads the query-relevant sections, picks the 3-4 that cover the proposed idea,
    and answers ``PROFILE_QUESTIONS``. ``extra_context`` (fetched target metadata) is prepended
    to ground the profile when the OCR'd markdown is noisy.

    Returns ``{"sections_used": [titles], "qa": {question_text: answer}}`` — ``qa`` is the
    literal question→answer mapping consumed by ``generate_search_queries``.
    """
    vendor = vendor or LLMVendor.for_stage("query")
    kept, _ = select_query_sections(paper_structure)
    menu = "\n\n".join(
        f"### {s.get('title') or '(untitled)'}\n{s.get('raw', '')}" for s in kept
    ).strip()
    if len(menu) < 200:  # nothing meaningful kept — use the full text
        menu = fallback_md.strip()

    hint = f"{extra_context.strip()}\n\n" if extra_context else ""
    questions = "\n".join(f"- {q}" for q in PROFILE_QUESTIONS.values())
    user_message = (
        f"{hint}"
        f"The query-relevant sections of a paper submitted to {venue} are listed above. "
        f"First identify the 3-4 sections that best cover the paper's proposed idea (typically "
        f"the abstract/front matter, introduction, method/approach, and related work). Then "
        f"answer each question below, grounding every answer in those sections and naming the "
        f"concrete problem, methods, and techniques:\n{questions}"
    )

    tool_input = call_tool_json(
        vendor, PAPER_PROFILE_TOOL, _PROFILE_SYSTEM_PREAMBLE + "\n\n" + menu,
        user_message, max_tokens=2048,
    )
    qa = {
        question: (tool_input.get(key) or "").strip()
        for key, question in PROFILE_QUESTIONS.items()
    }
    return {"sections_used": tool_input.get("sections_used", []), "qa": qa}


# ── Stage 3b — arXiv query generation from the profile ───────────────────────
def _render_profile(profile: dict | None) -> str:
    """Render a profile's ``qa`` dict into ``Q: … / A: …`` lines for the query generator."""
    qa = (profile or {}).get("qa", {}) if isinstance(profile, dict) else {}
    return "\n\n".join(f"Q: {q}\nA: {a}" for q, a in qa.items() if a)


def generate_search_queries(
    profile: dict,
    venue: str = "ICLR",
    vendor: LLMVendor | None = None,
    extra_context: str | None = None,
) -> list[str]:
    """Build a flat, deduplicated list of arXiv search queries from a paper profile (Stage 3b).

    Produces one bucket per profile question and flattens them **methodology + target-problem
    first** (the work closest to the paper's approach), then prior-work, problem, and challenge
    queries. ``extra_context`` (target metadata) is prepended to keep the queries on-topic.
    """
    vendor = vendor or LLMVendor.for_stage("query")
    profile_text = _render_profile(profile)

    hint = f"{extra_context.strip()}\n\n" if extra_context else ""
    user_message = (
        f"{hint}"
        f"Above is a structured profile of a paper submitted to {venue}, as question→answer "
        f"pairs about its problem, prior work, open challenges, target problem, and "
        f"methodology. Generate concise arXiv search queries for each bucket. Prioritize "
        f"methodology_queries and target_problem_queries: name the concrete technique(s) and "
        f"the specific problem so we retrieve the papers most relevant to this paper's "
        f"approach. Avoid overly generic terms."
    )

    tool_input = call_tool_json(
        vendor, PROFILE_QUERY_TOOL, _QUERY_SYSTEM_PREAMBLE + "\n\n" + profile_text,
        user_message, max_tokens=2048,
    )
    ordered = (
        tool_input.get("methodology_queries", [])
        + tool_input.get("target_problem_queries", [])
        + tool_input.get("prior_work_queries", [])
        + tool_input.get("problem_queries", [])
        + tool_input.get("challenge_queries", [])
    )
    seen: set[str] = set()
    queries: list[str] = []
    for q in ordered:
        q = (q or "").strip()
        if q and q.lower() not in seen:
            seen.add(q.lower())
            queries.append(q)
    return queries

