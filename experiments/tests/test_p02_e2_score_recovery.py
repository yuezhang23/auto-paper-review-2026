"""Blinding, and turning recovered scores into a consistency measure."""
from __future__ import annotations

import pytest

from experiments.p02_e2_score_recovery import blind as B
from experiments.p02_e2_score_recovery import metrics as M

REVIEW = {
    "summary": "The paper proposes a router trained on 3 datasets and reports 12.4% gains.",
    "strengths": ["Table 2 is convincing.", "Clear writing throughout."],
    "weaknesses": ["No comparison against the 2021 baseline.",
                   "Section 4.1 omits the ablation."],
    "questions": ["Why does Figure 3 disagree with Table 5?"],
    "limitations_and_societal_impact": "",
    "rating": 7,
    "confidence": 4,
}


# ── blinding ──────────────────────────────────────────────────────────────────────

def test_blinding_removes_every_digit():
    text = B.blind_review(REVIEW)
    assert not B.leaks_a_number(text), text


def test_blinding_keeps_the_sentence_readable():
    """A digit is replaced, not deleted — 'gains of' reads as a truncation bug."""
    text = B.blind_review(REVIEW)
    assert "[PCT] gains" in text
    assert "Table [REF]" in text
    assert "[YEAR] baseline" in text


def test_the_scorecard_is_dropped_not_masked():
    """A masked `Rating: [NUM]` still tells the judge where the answer was."""
    text = B.strip_numbers("Some prose here.\nRating: 8\nConfidence: 4\nMore prose.")
    assert "Rating" not in text and "Confidence" not in text
    assert "Some prose here." in text and "More prose." in text


def test_bulleted_and_bold_score_lines_are_caught_too():
    text = B.strip_numbers("- **Rating:** 8\n* Soundness: 3\nreal content")
    assert "Rating" not in text and "Soundness" not in text
    assert "real content" in text


def test_empty_sections_are_omitted_rather_than_left_as_bare_headings():
    text = B.blind_review({**REVIEW, "questions": [],
                           "limitations_and_societal_impact": "   "})
    assert "## Questions" not in text
    assert "## Limitations" not in text


def test_a_leak_is_detected():
    assert B.leaks_a_number("scored 8 overall")
    assert not B.leaks_a_number("scored [NUM] overall")


# ── consistency ───────────────────────────────────────────────────────────────────

def test_consistency_is_one_when_the_prose_recovers_the_score():
    assert M.consistency(7, 7) == 1.0


def test_consistency_spans_the_full_scale():
    assert M.consistency(1, 10) == pytest.approx(0.0)
    assert M.consistency(4, 7) == pytest.approx(1 - 3 / 9)


def test_a_missing_side_yields_none_rather_than_a_default():
    assert M.consistency(None, 7) is None
    assert M.consistency(7, None) is None


def test_the_residual_is_signed_so_direction_survives():
    """Negative means the prose reads harsher than the number — the leniency mechanism."""
    entry = M.paper_entry(8, None, {"rating": 5, "dimensions": {}})
    assert entry["rating_residual"] == -3
    assert entry["rating_consistency"] == pytest.approx(1 - 3 / 9)


def test_dimension_consistency_averages_only_the_dimensions_both_sides_have():
    from experiments.common.corpus import DIMENSIONS
    recorded = {d: 6 for d in DIMENSIONS}
    recovered = {"dimensions": {DIMENSIONS[0]: 6, DIMENSIONS[1]: 3}, "rating": 6}
    entry = M.paper_entry(6, recorded, recovered)
    assert entry["dimensions"][DIMENSIONS[0]]["consistency"] == 1.0
    assert entry["dimensions"][DIMENSIONS[2]]["consistency"] is None
    # Mean over the two that were recovered, not over all seven.
    assert entry["dimension_consistency"] == pytest.approx((1.0 + (1 - 3 / 9)) / 2)


def test_worst_papers_surfaces_the_least_consistent_first():
    per_paper = {
        "a": {"rating_consistency": 0.9},
        "b": {"rating_consistency": 0.2},
        "c": {"rating_consistency": 0.5},
        "d": {"rating_consistency": None},
    }
    worst = M.worst_papers(per_paper, limit=2)
    assert [stem for stem, _ in worst] == ["b", "c"]


def test_summarize_reports_estimates_not_bare_numbers():
    per_paper = {str(i): M.paper_entry(7, None, {"rating": 6 + i % 2, "dimensions": {}})
                 for i in range(12)}
    summary = M.summarize_arm(per_paper, n_boot=50)
    est = summary["rating_consistency"]
    assert {"value", "ci_low", "ci_high", "n"} <= set(est)
