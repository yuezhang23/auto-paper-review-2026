"""Pin the Stage-9a markdown parser against the baseline's own formatter."""
from __future__ import annotations

import pytest

from experiments.common.review_md import (
    ai_concern_items,
    parse_review_markdown,
    review_full_text,
    review_text_for_judge,
)

FIXTURE = {
    "summary": "The paper proposes a detector that separates memorised generations from\ninterpolated ones.",
    "strengths": ["Clear problem framing.", "The failure mode is real and well motivated."],
    "weaknesses": [
        "No n-gram overlap baseline, so the 6-point gain is unattributable.",
        "Only two model families are evaluated.",
    ],
    "questions": ["How does the detector behave under paraphrase attacks?", "What is the inference cost?"],
    "limitations_and_societal_impact": "Limitations are acknowledged only in the appendix.",
    "rating": 4,
    "confidence": 3,
    "ethics_flag": False,
}


def _render(review):
    """Render through the real baseline formatter; skip if the pipeline can't be imported."""
    pytest.importorskip("review_pipeline.modules.understanding.summarize_and_review",
                        reason="baseline pipeline not importable in this environment")
    from review_pipeline.modules.understanding.summarize_and_review import format_review_markdown
    return format_review_markdown(review)


def test_round_trip_against_the_baseline_formatter():
    """If the baseline ever changes its headings, this fails instead of coverage degrading."""
    parsed = parse_review_markdown(_render(FIXTURE))
    assert parsed is not None
    for key, expected in FIXTURE.items():
        assert parsed[key] == expected, f"round-trip lost {key}"


def test_ethics_flag_true_round_trips():
    review = {**FIXTURE, "ethics_flag": True}
    assert parse_review_markdown(_render(review))["ethics_flag"] is True


def test_multiline_bullets_are_folded_not_split():
    md = """# ICLR 2026 Paper Review

## Summary
A summary.

## Strengths
- One strength.

## Weaknesses
- A weakness that runs across
  two source lines.
- A second weakness.

## Questions for Authors
1. First question?

## Limitations and Societal Impact
None stated.

## Rating
**5/10 — borderline**

## Confidence
**3/5** — fairly confident

## Ethics Review Flag
No
"""
    parsed = parse_review_markdown(md)
    assert parsed["weaknesses"] == [
        "A weakness that runs across two source lines.",
        "A second weakness.",
    ]
    assert parsed["questions"] == ["First question?"]
    assert parsed["rating"] == 5 and parsed["confidence"] == 3


def test_rejects_non_review_text():
    assert parse_review_markdown("") is None
    assert parse_review_markdown("just some prose with no headings") is None


def test_judge_text_excludes_strengths_and_scores():
    text = review_text_for_judge(FIXTURE)
    assert "n-gram overlap baseline" in text
    assert "paraphrase attacks" in text
    assert "Clear problem framing" not in text  # strengths are not concerns
    assert "4/10" not in text                    # no score leakage into the judge


def test_ai_concern_items_are_labelled_contiguously():
    items = ai_concern_items(FIXTURE)
    assert [i for i, _ in items] == ["A1", "A2", "A3", "A4"]
    assert items[0][1].startswith("No n-gram overlap")


def test_full_text_includes_strengths():
    assert "Clear problem framing." in review_full_text(FIXTURE)
