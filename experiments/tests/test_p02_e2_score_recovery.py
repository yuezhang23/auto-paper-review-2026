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


# ── identifiers vs quantities ─────────────────────────────────────────────────────

IDENTIFIER_TEXT = ("Experiments on Qwen2.5-VL (3B and 7B) and InternVL2 (8B) using GPT-4o "
                   "as a judge on 8xH200 GPUs reach word F1 of 0.82 on a 107k-image set.")


def test_model_and_hardware_identifiers_survive_blinding():
    """An earlier masker produced 'Qwen2.[NUM]-VL': it mangled identifiers and still missed
    3B and H200. A rating never hides inside a model name."""
    out = B.strip_numbers(IDENTIFIER_TEXT)
    for token in ("Qwen2.5-VL", "3B", "7B", "InternVL2", "8B", "GPT-4o", "H200", "F1",
                  "107k-image"):
        assert token in out, f"{token} should have survived: {out}"


def test_a_bare_quantity_beside_identifiers_is_still_masked():
    out = B.strip_numbers(IDENTIFIER_TEXT)
    assert "0.82" not in out and "[NUM]" in out


def test_an_identifier_is_not_reported_as_a_leak():
    assert not B.leaks_a_number(B.strip_numbers(IDENTIFIER_TEXT))


def test_a_bare_number_is_still_reported_as_a_leak():
    assert B.leaks_a_number("the reviewer gives it 8 overall")
    assert B.leaks_a_number("a score of 7.5")


def test_percentages_and_years_are_typed_separately():
    out = B.strip_numbers("A 12% gain over the 2021 baseline in Table 3.")
    assert "[PCT]" in out and "[YEAR]" in out and "Table [REF]" in out


def test_a_numbered_heading_is_masked():
    """Human reviews number their weaknesses: '### 1. Limited benchmark coverage'."""
    out = B.strip_numbers("### 1. Limited coverage\n### 2. Missing baselines")
    assert not B.leaks_a_number(out), out
    assert "Limited coverage" in out and "Missing baselines" in out


def test_a_year_at_the_end_of_a_citation_is_masked():
    out = B.strip_numbers("Wang et al. Benchmarking PDF parsing. arXiv, 2024. (CVPR'24)")
    assert not B.leaks_a_number(out), out


def test_a_decimal_is_still_consumed_whole():
    assert B.strip_numbers("F1 of 0.82 and 12.4 points") == "F1 of [NUM] and [NUM] points"


def test_an_arxiv_id_is_masked_whole_not_split_across_the_year_pattern():
    out = B.strip_numbers("see https://arxiv.org/abs/2412.11300 for the proof")
    assert not B.leaks_a_number(out), out
    assert "[YEAR]" not in out, "the id is not a year"
