"""The corpus loader: the reviewer-indexing trap and the missing-markdown accounting."""
from __future__ import annotations

import json

import pytest

from novelty_rag.core import corpus as C

# One paper, shaped exactly like metadata_300.json: an empty placeholder at index 0, then three
# real reviewers. The placeholder is the whole point of the first test.
PAPER = {
    "pdf_name": "505.pdf",
    "paper_id": "wIflv5cQiU",
    "paper_title": "FRAG: Filtering Noise Using Snippet-Level Query Relevance",
    "average_rating": 4.4,
    "decision": "Reject",
    "official_values": [
        {},
        {"review_id": "AAA", "summary": "s1", "strengths": "st1", "weaknesses": "w1",
         "questions": "q1", "rating": 4.0, "confidence": 4.0, "soundness": 2.0,
         "presentation": 3.0, "contribution": 2.0},
        {"review_id": "BBB", "summary": "s2", "strengths": "", "weaknesses": "w2",
         "questions": "", "rating": 6.0, "confidence": 3.0, "soundness": 3.0,
         "presentation": 3.0, "contribution": 3.0},
        {"review_id": "CCC", "summary": "s3", "strengths": "st3", "weaknesses": "w3",
         "questions": "q3", "rating": 2.0, "confidence": 5.0, "soundness": 1.0,
         "presentation": 2.0, "contribution": 1.0},
    ],
}

ACCEPTED = {
    "pdf_name": "4.pdf", "paper_id": "zyRmy0Ch9a", "paper_title": "Diffusion Bridge VI",
    "average_rating": 6.0, "decision": "Accept (Poster)",
    "official_values": [{}, {"review_id": "DDD", "summary": "s", "strengths": "",
                             "weaknesses": "", "questions": "", "rating": 8.0,
                             "confidence": 3.0, "soundness": 3.0, "presentation": 3.0,
                             "contribution": 3.0}],
}


@pytest.fixture()
def metadata(tmp_path):
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps([PAPER, ACCEPTED]), encoding="utf-8")
    return path


def test_reviewer_labels_skip_the_empty_placeholder_entry(metadata):
    """``official_values[0]`` is always ``{}``.

    Any code that enumerates positionally without dropping it shifts every reviewer by one, so
    every within-paper contrast the label layer computes is then attributed to the wrong people.
    The bug is invisible in output — the numbers look plausible — which is why it gets a test.
    """
    paper = C.load_corpus(metadata_path=metadata).by_stem("505")
    assert paper.n_reviewers == 3
    assert [r.label for r in paper.reviewers] == ["R1", "R2", "R3"]
    assert [r.review_id for r in paper.reviewers] == ["AAA", "BBB", "CCC"]
    # R1 must be the first *real* reviewer, not the placeholder.
    assert paper.reviewers[0].rating == 4.0


def test_the_ratings_in_this_corpus_are_the_even_zero_to_ten_scale(metadata):
    """Ratings are 0/2/4/6/8/10 and ``contribution`` is 1-4.

    A decisiveness rule written against a 1-10 rating scale, or one that thresholds
    ``contribution`` at 5, is silently wrong on every paper here — it would never fire.
    """
    paper = C.load_corpus(metadata_path=metadata).by_stem("505")
    assert all(r.rating in C.RATING_LEVELS for r in paper.reviewers)
    assert all(r.contribution in C.QUALITY_LEVELS for r in paper.reviewers)
    assert max(C.QUALITY_LEVELS) == 4.0
    assert C.RATING_LEVELS == (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)


def test_a_paper_with_no_markdown_is_reported_rather_than_dropped(metadata):
    """Mining reads reviews only, so all 300 papers are minable before any markdown exists.

    Dropping them would silently shrink the oracle to whatever happens to be on disk — which
    today is 8 papers of 300.
    """
    loaded = C.load_corpus(metadata_path=metadata)
    assert len(loaded) == 2
    assert set(loaded.missing_markdown) == {"505", "4"}
    assert loaded.describe()["n_with_markdown"] == 0


def test_requiring_markdown_excludes_papers_but_still_records_them(metadata, tmp_path):
    papers_dir = tmp_path / "papers"
    papers_dir.mkdir()
    (papers_dir / "505.md").write_text("# FRAG\n\n## ABSTRACT\n\nBody.\n", encoding="utf-8")

    loaded = C.load_corpus(metadata_path=metadata, papers_dir=papers_dir, require_markdown=True)
    assert loaded.stems == ("505",)
    assert loaded.missing_markdown == ("4",)


def test_asking_for_the_text_of_a_paper_without_markdown_says_what_to_do(metadata):
    paper = C.load_corpus(metadata_path=metadata).by_stem("505")
    with pytest.raises(FileNotFoundError, match="--papers-dir"):
        paper.markdown()


def test_an_unknown_stem_raises_instead_of_quietly_shrinking_the_corpus(metadata):
    """A typo in ``--ids`` must not silently produce a smaller run than was asked for."""
    with pytest.raises(KeyError, match="9999"):
        C.load_corpus(metadata_path=metadata, ids=["505", "9999"])


def test_the_decision_string_drives_acceptance_not_the_rating(metadata):
    loaded = C.load_corpus(metadata_path=metadata)
    assert loaded.by_stem("505").accepted is False
    assert loaded.by_stem("4").accepted is True


def test_quote_verification_searches_the_reviewers_own_words_without_our_headings(metadata):
    """``all_fields_text`` must not contain the field labels this code inserts.

    A quote is credited to a reviewer only if it appears in what *they* wrote. If the searched
    text contained "Weaknesses:", a model could "quote" a heading we generated and have it verify.
    """
    reviewer = C.load_corpus(metadata_path=metadata).by_stem("505").reviewers[0]
    haystack = reviewer.all_fields_text()
    assert "w1" in haystack
    assert "Weaknesses" not in haystack
    assert "Weaknesses" in reviewer.text()


def test_a_reviewer_can_be_found_by_review_id_and_a_stranger_cannot(metadata):
    """The lookup that lets validation drop arguments attributed to the wrong reviewer."""
    paper = C.load_corpus(metadata_path=metadata).by_stem("505")
    assert paper.reviewer("BBB").label == "R2"
    assert paper.reviewer("ZZZ") is None
    assert paper.review_ids() == frozenset({"AAA", "BBB", "CCC"})


def test_stems_sort_numerically_so_paper_9_precedes_paper_505(metadata, tmp_path):
    extra = tmp_path / "many.json"
    extra.write_text(json.dumps([
        {**PAPER, "pdf_name": "9.pdf"},
        {**PAPER, "pdf_name": "32.pdf"},
        {**PAPER, "pdf_name": "505.pdf"},
    ]), encoding="utf-8")
    assert C.load_corpus(metadata_path=extra).stems == ("9", "32", "505")
