"""Span matching: tolerant of formatting drift, intolerant of paraphrase.

That distinction is the whole point — a formatting artifact should still be highlighted, a
paraphrase must not be, because a highlight claims "the AI wrote this".
"""
from __future__ import annotations

import pytest

from experiments.p01_e1_issue_coverage import textmatch as T

REVIEW = (
    "Weaknesses:\n"
    "- The pseudo-labeling strategy has a fundamental problem: it tags the **model's own "
    "errors** on degraded images, not necessarily the visually unreadable regions.\n"
    "- The paper claims (Section 5.1) that “When the image is unreadable, models tend to "
    "guess and are often wrong,” but this assumption is not validated.\n"
    "- No n-gram overlap baseline is reported.\n"
)


def _slice(span: str) -> str:
    ok, start, end = T.locate(span, REVIEW)
    assert ok, f"expected to locate: {span!r}"
    return REVIEW[start:end]


# ── formatting drift: must still match ────────────────────────────────────────────

def test_markdown_emphasis_stripped_by_the_model_still_matches():
    assert "model's own errors" in _slice("it tags the model's own errors on degraded images")


def test_smart_quotes_straightened_by_the_model_still_match():
    assert "When the image is unreadable" in _slice(
        'that "When the image is unreadable, models tend to guess and are often wrong,"')


def test_bullet_list_flattened_into_prose_still_matches():
    span = "No n-gram overlap baseline is reported."
    assert _slice(span).endswith("No n-gram overlap baseline is reported.")


def test_reflowed_whitespace_still_matches():
    assert _slice("it   tags\n  the **model's own errors**").strip()


def test_case_differences_still_match():
    assert "n-gram" in _slice("NO N-GRAM OVERLAP BASELINE IS REPORTED")


def test_returned_offsets_are_into_the_original_text():
    ok, start, end = T.locate("No n-gram overlap baseline is reported.", REVIEW)
    assert ok
    assert REVIEW[start:end] == "No n-gram overlap baseline is reported."


# ── paraphrase: must not match ────────────────────────────────────────────────────

def test_paraphrase_is_rejected():
    ok, _, _ = T.locate(
        "the authors never compare against a simple overlap-based detector", REVIEW)
    assert not ok


def test_semantically_close_but_differently_worded_is_rejected():
    ok, _, _ = T.locate("the pseudo-labelling approach conflates errors with unreadability", REVIEW)
    assert not ok


def test_empty_and_missing_inputs_are_rejected():
    assert T.locate("", REVIEW) == (False, None, None)
    assert T.locate("   ", REVIEW) == (False, None, None)
    assert T.locate("anything", "") == (False, None, None)


# ── normalization invariants ──────────────────────────────────────────────────────

def test_interior_hyphens_survive_but_bullet_markers_do_not():
    """'n-gram' is a word; a leading '- ' is a bullet. They must be treated differently."""
    norm = T.normalize("- n-gram overlap\n- second item")
    assert "n-gram overlap" in norm
    assert not norm.startswith("-")
    assert "second item" in norm


def test_numbered_list_markers_are_dropped():
    assert T.normalize("1. first\n2) second") == "first second"


def test_index_map_length_matches_normalized_text():
    norm, index_map = T.normalize_with_map(REVIEW)
    assert len(norm) == len(index_map)
    assert all(0 <= i < len(REVIEW) for i in index_map)
    assert index_map == sorted(index_map)


def test_normalization_is_idempotent():
    once = T.normalize(REVIEW)
    assert T.normalize(once) == once


def test_ratio_threshold_is_enforced():
    """A partial overlap below the threshold must not be accepted as a quote."""
    long_span = "No n-gram overlap baseline is reported. " + "and something entirely absent " * 4
    assert not T.contains(long_span, REVIEW)
    assert T.contains("No n-gram overlap baseline is reported.", REVIEW)


def test_ocr_line_break_hyphenation_does_not_defeat_a_faithful_quote():
    """Our markdown carries 'long- range' from the PDF converter; models quote 'long-range'.

    Found while verifying novelty-claim quotes: 53% of them failed on this artifact alone.
    """
    paper = ("We refer to this step as top- down keyframe planning, ensuring long- range "
             "coherence across spatio- temporal dynamics.")
    quote = ("We refer to this step as top-down keyframe planning, ensuring long-range "
             "coherence across spatio-temporal dynamics.")
    assert T.contains(quote, paper)


def test_the_hyphen_rule_does_not_make_unrelated_text_match():
    assert not T.contains("a completely different sentence about datasets",
                          "We refer to this step as top- down keyframe planning.")


def test_an_ordinary_hyphenated_word_is_still_matched_normally():
    assert T.contains("the n-gram baseline", "We add the n-gram baseline in Table 2.")
