"""Co-Reviewer's metric suite, once it is applied beyond the arm it was written for."""
from __future__ import annotations

from experiments.p02_e1_review_quality import metrics as M


class _Review:
    def __init__(self, label, text):
        self.label = label
        self._text = text

    def text(self):
        return self._text


class _Paper:
    stem = "1"
    average_rating = 5.0

    def __init__(self, reviews):
        self.human_reviews = reviews


REVIEW = {"summary": "The router is interesting but the evaluation is thin.",
          "strengths": ["clear"], "weaknesses": ["thin evaluation"], "questions": [],
          "limitations_and_societal_impact": "", "rating": 6, "confidence": 4}


def test_the_held_out_reviewer_is_not_scored_against_its_own_text():
    """Applying the suite to the human ceiling exposed this: ROUGE-1 came out at 0.99."""
    own = "The router is interesting but the evaluation is thin."
    paper = _Paper([_Review("R1", "Completely different concerns entirely."),
                    _Review("R2", own)])

    unfiltered = M.paper_metrics(paper, REVIEW, section_titles=[])
    filtered = M.paper_metrics(paper, REVIEW, section_titles=[], exclude_reviewers=("R2",))
    if unfiltered["rouge"] is None:          # rouge_score not installed
        return
    assert unfiltered["rouge"]["rouge1"]["max"] > 0.8, "self-match scores near 1"
    assert filtered["rouge"]["rouge1"]["max"] == 0.0, (
        "with its own text removed the reference set shares nothing")
    assert filtered["rouge_excluded_reviewers"] == ["R2"]


def test_every_other_arm_keeps_the_whole_committee_as_reference():
    paper = _Paper([_Review("R1", "a"), _Review("R2", "b")])
    assert M.paper_metrics(paper, REVIEW, section_titles=[])["rouge_excluded_reviewers"] == []
