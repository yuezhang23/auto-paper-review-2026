"""Corpus loading — the join that every experiment depends on."""
from __future__ import annotations

import pytest

from experiments.common import corpus as C

pytestmark = pytest.mark.skipif(
    not C.METADATA_PATH.exists() or not C.SAMPLES_DIR.is_dir(),
    reason="local corpus (review_pipeline/data) is git-ignored and not present",
)


@pytest.fixture(scope="module")
def corpus():
    return C.load_corpus()


def test_loads_the_sample_corpus(corpus):
    info = corpus.describe()
    assert info["n"] == 22
    assert info["n_accept"] == 10
    assert info["n_reject"] == 12
    assert info["n_human_reviews"] == 90


def test_every_paper_joins_to_metadata_and_markdown(corpus):
    for paper in corpus:
        assert paper.markdown_path is not None and paper.markdown_path.exists()
        assert paper.title and paper.decision
        assert paper.average_rating is not None


def test_reviewer_labels_are_dense_despite_placeholders(corpus):
    """metadata_300 carries exactly one empty {} per paper; labels must stay R1..Rn."""
    for paper in corpus:
        labels = [r.label for r in paper.human_reviews]
        assert labels == [f"R{i}" for i in range(1, len(labels) + 1)]
        assert all(r.review_id for r in paper.human_reviews)


def test_accepted_flag_matches_decision(corpus):
    for paper in corpus:
        assert paper.accepted == ("reject" not in paper.decision.lower())


def test_human_dimension_scores_present_for_all_but_one(corpus):
    with_dims = [p.stem for p in corpus if p.human_dimension_scores() is not None]
    assert len(with_dims) == 21
    assert "32" not in with_dims  # absent from human_ds.json; see the deferred-issues note
    scores = corpus.by_stem("6").human_dimension_scores()
    assert set(scores) == set(C.DIMENSIONS)
    assert all(1 <= v <= 10 for v in scores.values())


def test_body_text_drops_the_references_tail(corpus):
    paper = corpus.by_stem("505")
    full, body = paper.markdown(), paper.body_text()
    assert len(body) < len(full)
    assert "REFERENCES" not in body.upper().split("\n")[-1]


def test_abstract_is_extracted_and_bounded(corpus):
    for paper in corpus:
        abstract = paper.abstract()
        assert abstract, f"no abstract for {paper.stem}"
        assert len(abstract) < 12000


def test_filters(corpus):
    subset = C.load_corpus(ids=["6", "585"])
    assert subset.stems == ("6", "585")
    assert len(C.load_corpus(limit=3)) == 3
    assert len(C.load_corpus(require_human_dims=True)) == 21


def test_labels_are_binary(corpus):
    labels = corpus.labels()
    assert set(labels.values()) <= {0, 1}
    assert sum(labels.values()) == 10
