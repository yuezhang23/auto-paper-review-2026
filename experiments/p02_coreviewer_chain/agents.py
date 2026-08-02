"""The Co-Reviewer agents, as plain functions.

Deliberately free of any pipeline import: each agent takes text and a vendor and returns a
dict, and :func:`run_chain` receives its cache accessor by injection. That keeps the chain
unit-testable with a fake, and keeps the interesting logic out of the module that has to
know about ``PipelineContext``.

Agent 1 is the baseline's ``generate_review`` called unchanged — that is what makes this an
ablation of Stage 9a rather than a replacement for it.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable, Sequence, TypedDict

from experiments.common.llm import call_tool_json
from experiments.common.review_md import ILCRReviewLike
from experiments.p02_coreviewer_chain.tools import CRITIQUE_TOOL, FLAG_TOOL, refine_tool

#: Chain steps, in execution order. ``()`` is the single-pass baseline.
ALL_AGENTS = ("crit", "flag", "revise")

#: How much of the paper each auditing agent sees.
#: ``full`` is faithful to the paper; ``body`` drops references/appendix (~25% cheaper);
#: ``none`` shows only the draft review, which tests whether the gains need the paper at all.
CONTEXT_MODES = ("full", "body", "none")


class Critique(TypedDict, total=False):
    thoroughness: dict
    internal_coherence: dict
    score_comment_consistency: dict
    vague_statements: list[str]
    coverage_gaps: list[str]
    hedging_issues: list[str]
    tone_issues: list[str]
    improvement_requirements: list[str]


class MismatchFlags(TypedDict, total=False):
    flags: list[dict]
    rating_verdict: dict
    missing_sections: list[str]


EVALUATOR_SYSTEM = """\
You are the review evaluator in a multi-stage peer-review process. A colleague has written a
draft review of a paper. Your job is to audit the DRAFT, not the paper.

Ask three questions and answer them with evidence from the draft:

1. Is it thorough? Does it engage with the paper's actual contribution, method, and
   evidence, or does it circle around generalities that would fit any submission?
2. Is it internally coherent? Does it praise something in one place and condemn it in
   another? Does its summary match its critique?
3. Do the scores follow from the words? A rating of 8 alongside three unresolved
   methodological objections is a mismatch, and so is a 3 alongside only cosmetic nits.

Also identify vague statements an author could not act on, aspects of the paper the draft
never assessed, hedging or unwarranted certainty, and tone problems.

Be specific and quote the draft. Do not rewrite the review — that is the reviser's job. Do
not soften your assessment because the draft is fluent; fluency is not thoroughness."""

FLAGGER_SYSTEM = """\
You are the mismatch flagger. You have a draft review and an evaluator's critique of it.

Your single job is finding internal contradictions the reviser must resolve — above all,
places where the assigned rating is not supported by the written critique. Reviews commonly
list serious unaddressed weaknesses and then assign a comfortable score; that is exactly the
mismatch you exist to catch.

Judge the rating against the critique as written, and say which way it should move. Report
only mismatches you can point at concretely. Finding none is a legitimate answer — do not
manufacture flags to look useful."""

REFINER_SYSTEM = """\
You are the refiner. You have the paper, a draft review, an evaluator's critique, and
possibly a list of flagged mismatches. Produce the final review.

Requirements:

- Address every improvement requirement and every flag. Replace vague claims with specific,
  evidence-grounded ones; fill the coverage gaps; fix contradictions.
- Make the rating follow from the final written critique. If the critique documents serious
  unresolved problems, the rating must reflect that, even when the draft's rating was
  higher. Do not carry the draft's rating over out of inertia.
- Set confidence honestly against how much of the paper you could actually verify.
- Keep what the draft got right. This is a revision, not a fresh review.

Ground every claim in the paper. Do not invent findings the draft did not have and you
cannot verify."""


def _paper_block(paper_markdown: str, mode: str) -> str:
    if mode == "none" or not paper_markdown:
        return ""
    return f"=== PAPER ===\n{paper_markdown}\n"


def _render_review(review: ILCRReviewLike) -> str:
    lines = [f"RATING: {review.get('rating')}/10",
             f"CONFIDENCE: {review.get('confidence')}/5",
             "", "SUMMARY:", (review.get("summary") or "").strip()]
    for title, key in (("STRENGTHS", "strengths"), ("WEAKNESSES", "weaknesses"),
                       ("QUESTIONS", "questions")):
        items = review.get(key) or []
        lines += ["", f"{title}:"]
        lines += [f"- {i}" for i in items] if items else ["- (none)"]
    lim = (review.get("limitations_and_societal_impact") or "").strip()
    if lim:
        lines += ["", "LIMITATIONS AND SOCIETAL IMPACT:", lim]
    return "\n".join(lines)


def _render_critique(critique: Critique) -> str:
    lines = []
    for key, label in (("thoroughness", "Thoroughness"),
                       ("internal_coherence", "Internal coherence"),
                       ("score_comment_consistency", "Score/critique consistency")):
        entry = critique.get(key) or {}
        lines.append(f"{label}: {entry.get('rating', '?')}/5 — {entry.get('notes', '')}")
    for key, label in (("vague_statements", "Vague statements"),
                       ("coverage_gaps", "Coverage gaps"),
                       ("hedging_issues", "Hedging / overconfidence"),
                       ("tone_issues", "Tone issues"),
                       ("improvement_requirements", "Required improvements")):
        items = critique.get(key) or []
        if items:
            lines += [f"\n{label}:"] + [f"- {i}" for i in items]
    return "\n".join(lines)


def _render_flags(flags: MismatchFlags) -> str:
    items = flags.get("flags") or []
    lines = []
    if items:
        lines.append("Flagged mismatches:")
        for f in items:
            lines.append(f"- [{f.get('severity', '?')}/{f.get('kind', '?')}] "
                         f"{f.get('evidence', '')} → FIX: {f.get('required_fix', '')}")
    verdict = flags.get("rating_verdict") or {}
    if verdict:
        lines.append(f"\nRating verdict: {verdict.get('direction', 'keep')} "
                     f"(suggested {verdict.get('suggested_rating', '?')}/10) — "
                     f"{verdict.get('justification', '')}")
    missing = flags.get("missing_sections") or []
    if missing:
        lines.append("\nMissing sections: " + ", ".join(missing))
    return "\n".join(lines) if lines else "No mismatches flagged."


def evaluate_review(paper_markdown: str, review: ILCRReviewLike, vendor, *,
                    context_mode: str = "full", max_tokens: int = 4096,
                    label: str = "") -> Critique:
    user = (f"{_paper_block(paper_markdown, context_mode)}\n"
            f"=== DRAFT REVIEW TO AUDIT ===\n{_render_review(review)}\n\n"
            f"Audit this draft with the submit_review_critique tool.")
    return call_tool_json(vendor, CRITIQUE_TOOL, EVALUATOR_SYSTEM, user,
                          max_tokens=max_tokens, label=label or "critique")


def flag_mismatches(paper_markdown: str, review: ILCRReviewLike, critique: Critique, vendor, *,
                    context_mode: str = "full", max_tokens: int = 4096,
                    label: str = "") -> MismatchFlags:
    user = (f"{_paper_block(paper_markdown, context_mode)}\n"
            f"=== DRAFT REVIEW ===\n{_render_review(review)}\n\n"
            f"=== EVALUATOR'S CRITIQUE ===\n{_render_critique(critique)}\n\n"
            f"Find the internal mismatches with the submit_mismatch_flags tool.")
    return call_tool_json(vendor, FLAG_TOOL, FLAGGER_SYSTEM, user,
                          max_tokens=max_tokens, label=label or "flags")


def refine_review(paper_markdown: str, review: ILCRReviewLike, critique: Critique,
                  flags: MismatchFlags | None, vendor, *,
                  venue: str = "ICLR", year: int = 2026,
                  context_mode: str = "full", max_tokens: int = 4096,
                  label: str = "") -> ILCRReviewLike:
    blocks = [_paper_block(paper_markdown, "full" if context_mode != "none" else "none"),
              f"=== DRAFT REVIEW ===\n{_render_review(review)}",
              f"=== EVALUATOR'S CRITIQUE ===\n{_render_critique(critique)}"]
    if flags is not None:
        blocks.append(f"=== FLAGGED MISMATCHES ===\n{_render_flags(flags)}")
    blocks.append(f"Write the final {venue} {year} review with the submit_refined_review tool.")
    return call_tool_json(vendor, refine_tool(), REFINER_SYSTEM, "\n\n".join(blocks),
                          max_tokens=max_tokens, label=label or "refine")


def run_chain(
    paper_markdown: str,
    generate: Callable[[], ILCRReviewLike],
    vendor,
    *,
    agents: Sequence[str] = ALL_AGENTS,
    venue: str = "ICLR",
    year: int = 2026,
    context_mode: str = "full",
    step: Callable[[str, Callable[[], Any]], Any] | None = None,
    stage_keys: dict[str, str] | None = None,
) -> dict:
    """Run the chain and return ``{"review", "draft", "critique", "flags", "agents"}``.

    ``step(stage_key, compute)`` is the injected cache envelope — in production the
    pipeline module's ``self.stage``, in tests a plain ``lambda k, f: f()``.
    """
    unknown = [a for a in agents if a not in ALL_AGENTS]
    if unknown:
        raise ValueError(f"unknown agents {unknown}; expected a subset of {ALL_AGENTS}")
    if context_mode not in CONTEXT_MODES:
        raise ValueError(f"unknown context_mode {context_mode!r}; expected one of {CONTEXT_MODES}")
    if "revise" not in agents and ("crit" in agents or "flag" in agents):
        # Agents 2 and 3 produce critiques, not reviews; without the reviser nothing would
        # consume them and the arm would silently equal the baseline.
        raise ValueError("a chain that critiques or flags must also include 'revise'")

    step = step or (lambda key, compute: compute())
    keys = stage_keys or {}

    draft: ILCRReviewLike = step(keys.get("crit_draft", "cr_agent1"), generate)
    result = {"draft": draft, "review": draft, "critique": None, "flags": None,
              "agents": list(agents), "context_mode": context_mode}
    if not agents:
        return result

    critique = step(keys.get("critique", "cr_critique"),
                    lambda: evaluate_review(paper_markdown, draft, vendor,
                                            context_mode=context_mode))
    result["critique"] = critique

    flags = None
    if "flag" in agents:
        flags = step(keys.get("flags", "cr_flags"),
                     lambda: flag_mismatches(paper_markdown, draft, critique, vendor,
                                             context_mode=context_mode))
        result["flags"] = flags

    result["review"] = step(keys.get("final", "cr_final"),
                            lambda: refine_review(paper_markdown, draft, critique, flags, vendor,
                                                  venue=venue, year=year,
                                                  context_mode=context_mode))
    return result
