"""Tool schemas for the Co-Reviewer agents.

``REFINE_TOOL`` deliberately reuses v0's ``REVIEW_TOOL`` parameter schema verbatim
under a new name. That is not a shortcut — it is the mechanical guarantee that every arm
emits the same ``ILCRReview`` shape, so the coverage judge, the dimension aligner, and the
acceptance classifier all keep working across arms with no special-casing, and any measured
difference is attributable to the chain rather than to a changed output contract.
"""
from __future__ import annotations

import copy
from typing import Any

def _judgement(what: str) -> dict[str, Any]:
    """A 1-5 judgement with its evidence written first, so the number follows the argument."""
    return {
        "type": "object",
        "required": ["notes", "rating"],
        "properties": {
            "notes": {"type": "string",
                      "description": f"1-3 sentences of evidence about {what}, "
                                     f"written BEFORE the rating."},
            "rating": {"type": "integer", "minimum": 1, "maximum": 5,
                       "description": "1 = seriously deficient, 5 = exemplary."},
        },
    }


CRITIQUE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_review_critique",
        "description": (
            "Audit a draft peer review. You are reviewing the REVIEW, not the paper. Judge "
            "whether the critique is thorough, internally coherent, and consistent with the "
            "scores it assigns, and identify what a revision must fix. Be concrete: point at "
            "specific claims in the draft, not general advice about good reviewing."
        ),
        "parameters": {
            "type": "object",
            "required": ["thoroughness", "internal_coherence", "score_comment_consistency",
                         "vague_statements", "coverage_gaps", "hedging_issues", "tone_issues",
                         "improvement_requirements"],
            "properties": {
                "thoroughness": _judgement("how completely the draft engages with the paper"),
                "internal_coherence": _judgement("whether the draft contradicts itself"),
                "score_comment_consistency": _judgement(
                    "whether the assigned rating follows from the written critique"),
                "vague_statements": {
                    "type": "array", "items": {"type": "string"},
                    "description": (
                        "Claims in the draft too generic to act on — quote or closely "
                        "paraphrase each. \"The experiments could be stronger\" is vague; "
                        "\"Table 2 lacks error bars\" is not."
                    ),
                },
                "coverage_gaps": {
                    "type": "array", "items": {"type": "string"},
                    "description": (
                        "Aspects of the paper the draft fails to assess at all — a section, "
                        "a central claim, the experimental protocol, the related work, "
                        "reproducibility, or limitations."
                    ),
                },
                "hedging_issues": {
                    "type": "array", "items": {"type": "string"},
                    "description": (
                        "Places where the draft is evasive or, conversely, states a "
                        "contestable judgment with unwarranted certainty."
                    ),
                },
                "tone_issues": {
                    "type": "array", "items": {"type": "string"},
                    "description": "Dismissive, promotional, or inconsistent tone in the draft.",
                },
                "improvement_requirements": {
                    "type": "array", "minItems": 3, "items": {"type": "string"},
                    "description": (
                        "The concrete changes a revision must make, most important first. "
                        "Each must be actionable by a reviser who has the paper and the draft."
                    ),
                },
            },
        },
    },
}

FLAG_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "submit_mismatch_flags",
        "description": (
            "Cross-check a draft review against its own critique and find internal "
            "contradictions: a rating the written critique does not support, a claimed "
            "strength contradicted elsewhere, a logical gap, a required section missing. "
            "Report only mismatches you can point to concretely; an empty list is a valid "
            "and useful answer."
        ),
        "parameters": {
            "type": "object",
            "required": ["flags", "rating_verdict", "missing_sections"],
            "properties": {
                "flags": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["kind", "evidence", "severity", "required_fix"],
                        "properties": {
                            "kind": {
                                "type": "string",
                                "enum": ["score_critique_mismatch", "unwarranted_score",
                                         "logical_fallacy", "missing_section",
                                         "tone_inconsistency"],
                            },
                            "evidence": {
                                "type": "string",
                                "description": "What in the draft shows this, quoted or closely paraphrased.",
                            },
                            "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                            "required_fix": {
                                "type": "string",
                                "description": "The specific change that resolves it.",
                            },
                        },
                    },
                },
                "rating_verdict": {
                    "type": "object",
                    "required": ["justification", "direction", "suggested_rating"],
                    "properties": {
                        "justification": {
                            "type": "string",
                            "description": (
                                "Why the written critique does or does not support the draft's "
                                "rating. Write this BEFORE choosing a direction."
                            ),
                        },
                        "direction": {"type": "string", "enum": ["raise", "lower", "keep"]},
                        "suggested_rating": {"type": "integer", "minimum": 1, "maximum": 10},
                    },
                },
                "missing_sections": {
                    "type": "array", "items": {"type": "string"},
                    "description": "Required review sections that are absent or empty.",
                },
            },
        },
    },
}


def _renamed_review_tool() -> dict[str, Any]:
    """``REVIEW_TOOL`` with a new name and description, parameters untouched.

    Imported lazily, per the experiments layer's rule that the baseline is reached into
    inside a function rather than at module import.
    """
    from review_pipeline.infra.tools import REVIEW_TOOL

    tool = copy.deepcopy(REVIEW_TOOL)
    tool["function"]["name"] = "submit_refined_review"
    tool["function"]["description"] = (
        "Submit the final, refined peer review. Same contract as the original review: every "
        "field must be filled, and the rating must follow from the written critique rather "
        "than being carried over unchanged out of habit."
    )
    return tool


def refine_tool() -> dict[str, Any]:
    return _renamed_review_tool()
