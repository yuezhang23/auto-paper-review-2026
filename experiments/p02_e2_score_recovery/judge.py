"""The blind judge: reconstruct a review's scores from its prose alone.

One call per (paper, arm). The judge never sees the paper, only the review — the question is
not "is this review right" but "does this review say what its numbers claim". Withholding the
paper is deliberate: a judge that could read the submission would start scoring the paper
itself and the residual would stop measuring consistency.

The schema forces evidence before every score, matching the reason-before-score idiom used
everywhere else in this repo. That ordering is not cosmetic — a model asked for a number
first and a justification second produces justifications for numbers it has already
committed to.
"""
from __future__ import annotations

from experiments.common.corpus import DIMENSION_LABELS, DIMENSIONS
from experiments.common.llm import call_tool_json
from experiments.p02_e2_score_recovery.blind import blind_review, leaks_a_number

PROMPT_VERSION = "recover_v1"


def _dimension_property(dim: str) -> dict:
    return {
        "type": "object",
        "description": f"{DIMENSION_LABELS[dim]} as the review's text implies it.",
        "properties": {
            "evidence": {
                "type": "string",
                "description": "A short verbatim phrase from the review that fixes this "
                               "dimension, or 'not discussed' when the review is silent.",
            },
            "score": {
                "type": "integer", "minimum": 1, "maximum": 10,
                "description": "1-10. Use 5 when the review says nothing about this "
                               "dimension — do not guess from the overall tone.",
            },
        },
        "required": ["evidence", "score"],
    }


RECOVER_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_recovered_scores",
        "description": "Reconstruct the scores this review's own text implies.",
        "parameters": {
            "type": "object",
            "properties": {
                "overall_reasoning": {
                    "type": "string",
                    "description": "How severe is this review overall, and on what basis? "
                                   "Two or three sentences, written before any number.",
                },
                "severity": {
                    "type": "string",
                    "enum": ["enthusiastic", "positive", "mixed", "critical", "damning"],
                    "description": "The stance the prose takes, independent of any score.",
                },
                **{dim: _dimension_property(dim) for dim in DIMENSIONS},
                "rating": {
                    "type": "integer", "minimum": 1, "maximum": 10,
                    "description": "The overall rating this review's text implies, on a 1-10 "
                                   "scale where 1 is a clear reject and 10 a clear accept.",
                },
                "confidence_in_recovery": {
                    "type": "integer", "minimum": 1, "maximum": 5,
                    "description": "How determinate the review's text is about its own "
                                   "verdict. 1 = the prose could support almost any score.",
                },
            },
            "required": ["overall_reasoning", "severity", *DIMENSIONS, "rating",
                         "confidence_in_recovery"],
        },
    },
}

SYSTEM = """\
You are reconstructing the scores that a peer review's own text implies.

You have the review but not the paper. Judge only what the review says — never whether its
claims about the paper are correct, and never how good the paper sounds to you.

All numbers have been removed from the review and replaced with placeholders ([NUM], [PCT],
[YEAR], [REF]). This is intentional. Infer the scores from the substance and the severity of
what is written: what the reviewer treats as blocking, what they merely note, how much of
the work they credit, and how decisive their language is.

Calibration, on a 1-10 rating scale:
- 8-10: the review reads as an endorsement; weaknesses are refinements.
- 6-7: broadly positive with real but addressable concerns.
- 4-5: mixed; the concerns are substantive and the reviewer is unconvinced.
- 1-3: the review identifies problems it treats as disqualifying.

Where the review is silent on a dimension, say so in the evidence field and score 5. A
confident-sounding review that never discusses experiments does not thereby have sound
experiments."""

USER_TEMPLATE = """\
Below is a peer review with all numerals removed.

{review}

Reconstruct the scores this text implies, using the submit_recovered_scores tool."""


def recover_scores(review: dict, vendor, *, label: str = "", max_tokens: int = 3000) -> dict:
    """One blind judgement of one review. Raises if blinding failed."""
    blinded = blind_review(review)
    if leaks_a_number(blinded):
        raise ValueError(f"blinding left a digit in the review ({label}) — "
                         "the recovery measure would be invalid")
    if len(blinded.strip()) < 200:
        raise ValueError(f"review too short to judge after blinding ({label})")

    raw = call_tool_json(
        vendor, RECOVER_TOOL, SYSTEM, USER_TEMPLATE.format(review=blinded),
        max_tokens=max_tokens, label=label or "recover",
    )
    return {
        "overall_reasoning": raw.get("overall_reasoning", ""),
        "severity": raw.get("severity"),
        "rating": _as_int(raw.get("rating")),
        "confidence_in_recovery": _as_int(raw.get("confidence_in_recovery")),
        "dimensions": {dim: _as_int((raw.get(dim) or {}).get("score")) for dim in DIMENSIONS},
        "evidence": {dim: (raw.get(dim) or {}).get("evidence", "") for dim in DIMENSIONS},
        "blinded_chars": len(blinded),
        "prompt_version": PROMPT_VERSION,
    }


def _as_int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
