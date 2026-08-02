"""Renderer: deterministic output, correct badging, no leakage of unverified quotes."""
from __future__ import annotations

import pytest

from experiments.p01_e1_issue_coverage import render as R
from experiments.common.corpus import HumanReview, PaperRecord

PAPER = PaperRecord(
    stem="585", paper_id="oid", title="Detecting LLM Memorization",
    decision="Reject", accepted=False, average_rating=2.0, markdown_path=None,
    human_reviews=(
        HumanReview("R1", "a", "A summary.", "- Clear framing", "- No n-gram baseline.",
                    "- Paraphrase attacks?", 2.0, 4.0, 2.0, 2.0, 1.0),
        HumanReview("R2", "b", "Another summary.", "- Useful task", "- Only two models.",
                    "", 2.0, 3.0, 2.0, 3.0, 2.0),
    ),
    human_dims={"originality": {"score": 3}, "importance_of_research_question": {"score": 5},
                "claims_well_supported": {"score": 2}, "soundness_of_experiments": {"score": 2},
                "clarity_of_writing": {"score": 4}, "value_to_research_community": {"score": 3},
                "contextualization_relative_to_prior_work": {"score": 3}},
)

ISSUES = {
    "stats": {"n_issues": 2, "n_major": 1, "n_minor": 1},
    "_meta": {"prompt_version": "1"},
    "issues": [
        {"issue_id": "I01", "statement": "No n-gram overlap baseline.",
         "detail": "The gain cannot be attributed.", "severity": "major",
         "category": "experiments", "raised_by": ["R1"],
         "quotes": [{"reviewer": "R1", "text": "No n-gram baseline.", "verified": True}]},
        {"issue_id": "I02", "statement": "Only two model families evaluated.",
         "detail": "", "severity": "minor", "category": "experiments", "raised_by": ["R2"],
         "quotes": [{"reviewer": "R2", "text": "Only two models.", "verified": False}]},
    ],
}

AI_REVIEW = {
    "summary": "The paper proposes a detector.",
    "strengths": ["Clear motivation."],
    "weaknesses": ["the paper omits a simple n-gram overlap baseline",
                   "inference cost is never discussed"],
    "questions": ["How does it scale?"],
    "limitations_and_societal_impact": "",
    "rating": 6, "confidence": 3, "ethics_flag": False,
}

COVERAGE = {
    "pipeline": {"585": {
        "stem": "585", "arm": "pipeline", "status": "ok", "rating": 6, "confidence": 3,
        "judgements": [
            {"issue_id": "I01", "label": 1, "reason": "names the same missing baseline",
             "evidence_span": "the paper omits a simple n-gram overlap baseline",
             "evidence_verified": True, "span_start": 0, "span_end": 10, "repaired": False},
            {"issue_id": "I02", "label": 0, "reason": "not mentioned", "evidence_span": "",
             "evidence_verified": False, "span_start": None, "span_end": None, "repaired": False},
        ],
        "overall_assessment": "Covered the baseline gap, missed the model-family point.",
        "stats": {"n_issues": 2, "n_covered": 1, "judge_repairs": 0, "n_injected": 0,
                  "n_duplicates": 0, "n_evidence_verified": 1, "evidence_verified_rate": 1.0},
        "reverse": {"mappings": [
            {"ai_item_id": "A1", "text": "the paper omits a simple n-gram overlap baseline",
             "reason": "", "matched_issue_id": "I01", "extra_kind": "not_extra"},
            {"ai_item_id": "A2", "text": "inference cost is never discussed",
             "reason": "", "matched_issue_id": "", "extra_kind": "plausible_new_concern"},
        ], "stats": {"n_ai_items": 3, "n_extra": 1,
                     "extra_kinds": {"plausible_new_concern": 1}}},
        "_structured": AI_REVIEW,
        "_dimension_scores": {"originality": 5, "importance_of_research_question": 6,
                              "claims_well_supported": 4, "soundness_of_experiments": 4,
                              "clarity_of_writing": 6, "value_to_research_community": 5,
                              "contextualization_relative_to_prior_work": 4},
    }},
}


@pytest.fixture
def rendered():
    return R.render_paper(PAPER, ISSUES, COVERAGE, ["pipeline"])


def test_render_is_deterministic(rendered):
    """Reports are committed; a re-render on unchanged input must not produce a diff."""
    assert R.render_paper(PAPER, ISSUES, COVERAGE, ["pipeline"]) == rendered


def test_no_timestamp_leaks_into_the_markdown(rendered):
    import re
    assert not re.search(r"\d{4}-\d{2}-\d{2}T", rendered)


def test_header_carries_decision_and_ratings(rendered):
    assert "Reject" in rendered
    assert "R1 2" in rendered and "R2 2" in rendered


def test_scorecard_reports_coverage_and_rating_delta(rendered):
    assert "50% (1/2)" in rendered      # overall
    assert "100% (1/1)" in rendered     # major
    assert "+4.00" in rendered          # rating 6 vs human 2.0


def test_every_review_block_uses_the_same_skeleton(rendered):
    for heading in ("#### Summary", "#### Strengths", "#### Weaknesses", "#### Questions"):
        assert rendered.count(heading) == 3   # R1, R2, and the pipeline arm


def test_covered_weakness_is_badged_with_the_issue_it_matched(rendered):
    line = next(l for l in rendered.splitlines()
                if "omits a simple n-gram overlap baseline" in l and l.startswith("-"))
    assert "`I01`" in line


def test_extra_concern_is_badged_and_tabulated(rendered):
    assert "plausible_new_concern" in rendered
    assert "inference cost is never discussed" in rendered


def test_issue_section_shows_the_verified_quote_and_the_miss(rendered):
    assert '"the paper omits a simple n-gram overlap baseline"' in rendered
    assert "not mentioned" in rendered           # the judge's reasoning for the miss


def test_unverified_human_quote_is_marked(rendered):
    """A quote we could not locate is shown but explicitly flagged, never silently trusted."""
    assert "not located verbatim" in rendered


def test_dimension_table_shows_human_and_delta(rendered):
    assert "Originality" in rendered
    assert "+2" in rendered   # AI 5 vs human 3


def test_major_miss_is_called_out():
    cov = {"pipeline": {"585": {**COVERAGE["pipeline"]["585"],
                                "judgements": [{**j, "label": 0, "evidence_span": "",
                                                "evidence_verified": False}
                                               for j in COVERAGE["pipeline"]["585"]["judgements"]]}}}
    out = R.render_paper(PAPER, ISSUES, cov, ["pipeline"])
    assert "MISS — no arm covered this major issue." in out


def test_missing_arm_renders_without_crashing():
    out = R.render_paper(PAPER, ISSUES, {"ghost": {}}, ["ghost"])
    assert "not run" in out


def test_index_totals_are_pooled_correctly():
    from experiments.common.corpus import Corpus
    corpus = Corpus("t", PAPER.markdown_path or __import__("pathlib").Path("."),
                    __import__("pathlib").Path("."), None, (PAPER,))
    out = R.render_index(corpus, {"585": ISSUES}, COVERAGE, ["pipeline"])
    assert "**all 1**" in out and "0A/1R" in out
    assert "**50% (1/2)**" in out
    assert "paired" in out  # the caveat about independent intervals


def test_reviews_dir_parsing():
    from pathlib import Path
    assert R.parse_reviews_dirs(["a"], ["a=/x/y"]) == {"a": Path("/x/y")}
    assert R.parse_reviews_dirs(["human_holdout"], None) == {}
    with pytest.raises(SystemExit):
        R.parse_reviews_dirs(["pipeline"], None)
    with pytest.raises(SystemExit):
        R.parse_reviews_dirs(["pipeline"], ["no-equals-sign"])
