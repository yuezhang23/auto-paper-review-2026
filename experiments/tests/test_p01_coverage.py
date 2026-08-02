"""Coverage post-validation: span location, id repair, strict-policy accounting.

These are the parts that decide what gets highlighted and what the headline number is, so
they are tested without touching an LLM.
"""
from __future__ import annotations

import pytest

from experiments.p01_coverage_protocol import coverage as CV
from experiments.p01_coverage_protocol import issues as ISS
from experiments.common.arms import ArmReview
from experiments.common.corpus import HumanReview, PaperRecord

CANDIDATE = (
    "Summary:\nThe paper proposes a memorisation detector.\n\n"
    "Weaknesses:\n"
    "- the paper omits a simple n-gram overlap baseline, which makes the reported 6-point "
    "gain hard to attribute\n"
    "- no variance across seeds is reported anywhere in Table 2\n\n"
    "Questions:\n- What is the inference cost of the detector?"
)

ISSUES = [
    {"issue_id": "I01", "statement": "No n-gram overlap baseline.", "detail": "…",
     "severity": "major", "category": "experiments", "raised_by": ["R1"], "quotes": []},
    {"issue_id": "I02", "statement": "Lemma 3.1 assumes i.i.d. sampling.", "detail": "…",
     "severity": "major", "category": "soundness", "raised_by": ["R3"], "quotes": []},
    {"issue_id": "I03", "statement": "No seed variance in Table 2.", "detail": "…",
     "severity": "minor", "category": "experiments", "raised_by": ["R2"], "quotes": []},
]


# ── span location ─────────────────────────────────────────────────────────────────

def test_exact_span_maps_back_to_original_offsets():
    span = "no variance across seeds is reported anywhere in Table 2"
    ok, start, end = CV.locate_span(span, CANDIDATE)
    assert ok
    assert CANDIDATE[start:end] == span


def test_span_with_reflowed_whitespace_still_locates():
    """Judges routinely re-wrap the quote; that must not lose the highlight."""
    span = "the paper omits a simple\n   n-gram overlap   baseline"
    ok, start, end = CV.locate_span(span, CANDIDATE)
    assert ok
    assert CANDIDATE[start:end] == "the paper omits a simple n-gram overlap baseline"


def test_span_differing_in_case_locates():
    ok, start, end = CV.locate_span("NO VARIANCE ACROSS SEEDS", CANDIDATE)
    assert ok and CANDIDATE[start:end].lower() == "no variance across seeds"


def test_paraphrased_span_is_rejected():
    """A paraphrase is exactly what must not become a highlight."""
    ok, start, end = CV.locate_span(
        "the authors did not include any baseline based on n-gram overlap statistics", CANDIDATE)
    assert not ok and start is None


def test_empty_span_is_rejected():
    assert CV.locate_span("", CANDIDATE) == (False, None, None)
    assert CV.locate_span("   ", CANDIDATE) == (False, None, None)


# ── id repair + verification ──────────────────────────────────────────────────────

def test_missing_issue_is_injected_as_uncovered():
    """Strict policy: a judge that skips an issue must not shrink the denominator."""
    raw = [{"issue_id": "I01", "label": 1, "reason": "same baseline",
            "evidence_span": "n-gram overlap baseline"}]
    out = CV._repair_and_verify(ISSUES, raw, CANDIDATE, overall_assessment="")
    assert out["stats"]["n_issues"] == 3
    assert out["stats"]["n_covered"] == 1
    assert out["stats"]["n_injected"] == 2
    injected = [j for j in out["judgements"] if j["repaired"]]
    assert {j["issue_id"] for j in injected} == {"I02", "I03"}
    assert all(j["label"] == 0 for j in injected)


def test_duplicate_verdicts_keep_the_first_and_are_counted():
    raw = [
        {"issue_id": "I01", "label": 1, "reason": "first", "evidence_span": "n-gram overlap baseline"},
        {"issue_id": "I01", "label": 0, "reason": "second", "evidence_span": ""},
        {"issue_id": "I02", "label": 0, "reason": "absent", "evidence_span": ""},
        {"issue_id": "I03", "label": 0, "reason": "absent", "evidence_span": ""},
    ]
    out = CV._repair_and_verify(ISSUES, raw, CANDIDATE, overall_assessment="")
    first = next(j for j in out["judgements"] if j["issue_id"] == "I01")
    assert first["label"] == 1 and first["reason"] == "first"
    assert out["stats"]["n_duplicates"] == 1
    assert out["stats"]["judge_repairs"] == 1


def test_judgement_order_follows_the_issue_list_not_the_response():
    raw = [{"issue_id": i, "label": 0, "reason": "", "evidence_span": ""}
           for i in ("I03", "I01", "I02")]
    out = CV._repair_and_verify(ISSUES, raw, CANDIDATE, overall_assessment="")
    assert [j["issue_id"] for j in out["judgements"]] == ["I01", "I02", "I03"]


def test_unverifiable_evidence_keeps_the_label_but_loses_the_highlight():
    """The protocol judges semantics, not quoting — so the label stands and we flag it."""
    raw = [{"issue_id": "I01", "label": 1, "reason": "covered",
            "evidence_span": "a completely invented sentence that is nowhere in the review"},
           {"issue_id": "I02", "label": 0, "reason": "", "evidence_span": ""},
           {"issue_id": "I03", "label": 0, "reason": "", "evidence_span": ""}]
    out = CV._repair_and_verify(ISSUES, raw, CANDIDATE, overall_assessment="")
    j = out["judgements"][0]
    assert j["label"] == 1                  # coverage still counts
    assert j["evidence_verified"] is False  # but nothing is highlighted
    assert j["span_start"] is None
    assert out["stats"]["evidence_verified_rate"] == 0.0


def test_verified_rate_is_over_positive_labels_only():
    raw = [{"issue_id": "I01", "label": 1, "reason": "", "evidence_span": "n-gram overlap baseline"},
           {"issue_id": "I02", "label": 0, "reason": "", "evidence_span": ""},
           {"issue_id": "I03", "label": 1, "reason": "", "evidence_span": "not in the text at all"}]
    out = CV._repair_and_verify(ISSUES, raw, CANDIDATE, overall_assessment="")
    assert out["stats"]["evidence_verified_rate"] == pytest.approx(0.5)


def test_label_0_never_carries_a_span():
    raw = [{"issue_id": i["issue_id"], "label": 0, "reason": "",
            "evidence_span": "n-gram overlap baseline"} for i in ISSUES]
    out = CV._repair_and_verify(ISSUES, raw, CANDIDATE, overall_assessment="")
    assert all(j["evidence_span"] == "" for j in out["judgements"])


def test_truthy_label_variants_are_normalized():
    raw = [{"issue_id": "I01", "label": "1", "reason": "", "evidence_span": ""},
           {"issue_id": "I02", "label": True, "reason": "", "evidence_span": ""},
           {"issue_id": "I03", "label": 7, "reason": "", "evidence_span": ""}]
    out = CV._repair_and_verify(ISSUES, raw, CANDIDATE, overall_assessment="")
    assert [j["label"] for j in out["judgements"]] == [1, 1, 0]


def test_chunking_covers_every_issue_exactly_once():
    many = [{**ISSUES[0], "issue_id": f"I{i:02d}"} for i in range(1, 26)]
    chunks = CV._chunks(many, CV.MAX_ISSUES_PER_CALL)
    assert len(chunks) == 2
    flat = [i["issue_id"] for c in chunks for i in c]
    assert flat == [i["issue_id"] for i in many]


# ── missing candidate output ──────────────────────────────────────────────────────

def _paper() -> PaperRecord:
    return PaperRecord(stem="585", paper_id="x", title="T", decision="Reject",
                       accepted=False, average_rating=2.0, markdown_path=None,
                       human_reviews=(HumanReview("R1", "r1", "s", "st", "w", "q",
                                                  2.0, 4.0, 2.0, 2.0, 1.0),))


def test_missing_candidate_scores_zero_but_stays_in_the_denominator(tmp_path, monkeypatch):
    """DeepReviewer's strict policy: declining to answer must not beat answering badly."""
    monkeypatch.setattr(CV.store, "COVERAGE_DIR", tmp_path)
    payload = CV.run_paper_arm(
        _paper(), {"issues": ISSUES}, ArmReview("dead_arm", "585", "missing"),
        vendor=None, reverse=True,
    )
    assert payload["stats"]["n_issues"] == 3
    assert payload["stats"]["n_covered"] == 0
    assert all(j["label"] == 0 for j in payload["judgements"])


# ── issue-list post-processing ────────────────────────────────────────────────────

def test_issue_ids_are_assigned_by_us_not_the_model():
    paper = _paper()
    raw = {"issues": [
        {"statement": "A", "detail": "", "severity": "major", "category": "experiments",
         "raised_by": ["R1"], "quotes": [{"reviewer": "R1", "text": "w"}]},
        {"statement": "B", "detail": "", "severity": "bogus", "category": "not_a_category",
         "raised_by": ["R9"], "quotes": []},
    ], "praise": []}
    out = ISS._postprocess(raw, paper, exclude_reviewers=())
    assert [i["issue_id"] for i in out["issues"]] == ["I01", "I02"]
    assert out["issues"][1]["severity"] == "minor"        # unknown severity → minor
    assert out["issues"][1]["category"] == "other"        # unknown category → other
    assert out["issues"][1]["raised_by"] == ["R1"]        # unknown reviewer → the committee
    assert out["stats"]["n_major"] == 1


def test_quote_verification_flags_a_paraphrase():
    paper = _paper()   # reviewer R1's weaknesses text is exactly "w"
    raw = {"issues": [{"statement": "A", "detail": "", "severity": "major",
                       "category": "experiments", "raised_by": ["R1"],
                       "quotes": [{"reviewer": "R1", "text": "invented text"}]}],
           "praise": []}
    out = ISS._postprocess(raw, paper, exclude_reviewers=())
    assert out["issues"][0]["quotes"][0]["verified"] is False
    assert out["stats"]["quote_verified_rate"] == 0.0


def test_excluded_reviewer_is_dropped_from_the_reference_committee():
    paper = PaperRecord(
        stem="1", paper_id="x", title="T", decision="Reject", accepted=False,
        average_rating=3.0, markdown_path=None,
        human_reviews=(
            HumanReview("R1", "a", "s1", "", "weak one", "", 4.0, 3.0, None, None, None),
            HumanReview("R2", "b", "s2", "", "weak two", "", 2.0, 3.0, None, None, None),
        ))
    blob = ISS.format_reviews_for_extraction(paper, exclude=("R2",))
    assert "weak one" in blob and "weak two" not in blob
