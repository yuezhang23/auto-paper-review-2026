"""Canonical paper identity — the merges that stop one paper counting as three."""
from __future__ import annotations

import pytest

from novelty_rag.core import ids as I


def test_an_s2_record_carrying_only_an_arxiv_doi_still_yields_an_arxiv_id():
    """Probed live against Semantic Scholar for the reviewer-named work *FineFilter*.

    The record came back with no ``externalIds.ArXiv`` key at all — only
    ``DOI: 10.48550/arXiv.2502.11811`` and a DBLP id. Extraction that reads only the ``ArXiv``
    key drops a resolvable gold and quietly shrinks the recall denominator.
    """
    cid = I.canonicalize(
        s2_paper_id="ad2c97703bad8bb996a311d3b8a19f99ba21073e",
        external_ids={"DBLP": "journals/corr/abs-2502-11811",
                      "DOI": "10.48550/arXiv.2502.11811",
                      "CorpusId": 276408885},
        title="FineFilter",
    )
    assert cid == I.CanonicalId("arxiv", "2502.11811")
    assert I.s2_lookup_key(cid) == "ARXIV:2502.11811"


@pytest.mark.parametrize("raw,expected", [
    ("arXiv:2502.11811v3", "2502.11811"),
    ("abs/2410.07698", "2410.07698"),
    ("2410.07698", "2410.07698"),
    ("cs/9901002v2", "cs/9901002"),
    ("math.GT/0309136", "math.GT/0309136"),
])
def test_a_version_suffix_never_creates_a_second_identity(raw, expected):
    """``YYMM`` is assigned at v1 and never changes — but ``v3`` and the bare id are one work.

    Treating them as two identities would let the same paper be simultaneously retrieved and
    missed, which corrupts recall in both directions at once.
    """
    assert I.normalize_arxiv(raw) == expected


def test_a_preprint_and_its_journal_version_collapse_to_one_candidate():
    """This is what makes reciprocal-rank fusion mean anything.

    The graph channel finds the arXiv preprint; relevance search finds the DOI'd version. Unless
    they merge, fusion rewards one paper for appearing in "two channels" and invents a third
    candidate that does not exist.
    """
    index = I.AliasIndex()
    preprint = index.add_record(s2_paper_id="aaa", external_ids={"ArXiv": "2410.07698"})
    published = index.add_record(
        s2_paper_id="bbb", external_ids={"DOI": "10.1145/3612345", "ArXiv": "2410.07698v2"}
    )
    assert index.resolve(preprint) == index.resolve(published)
    assert len(index) == 1
    # The representative is the highest-precedence id, so the cache key is stable no matter
    # which channel got there first.
    assert index.resolve(preprint) == I.CanonicalId("arxiv", "2410.07698")


def test_the_representative_does_not_depend_on_discovery_order():
    forward = I.AliasIndex()
    forward.merge(I.CanonicalId("s2", "sha"), I.CanonicalId("arxiv", "2410.07698"))
    backward = I.AliasIndex()
    backward.merge(I.CanonicalId("arxiv", "2410.07698"), I.CanonicalId("s2", "sha"))
    assert (forward.resolve(I.CanonicalId("s2", "sha"))
            == backward.resolve(I.CanonicalId("s2", "sha")))


def test_a_record_with_no_ids_gets_a_stable_title_identity_rather_than_being_dropped():
    """~84% of one sample paper's bibliography carries no arXiv id.

    A conference-only reference with no DOI is exactly the prior work this benchmark cares
    about, so it needs an identity it can be deduplicated under — not an exception.
    """
    a = I.canonicalize(title="Learning to Rank: From Pairwise Approach to Listwise Approach")
    b = I.canonicalize(title="learning to rank  from pairwise approach to listwise approach!")
    assert a == b
    assert a.kind == "s2" and a.value.startswith("title-")
    # It has no Semantic Scholar form, so callers must skip it rather than send a doomed request.
    assert I.s2_lookup_key(a) == ""


def test_a_record_with_neither_ids_nor_a_title_is_an_error_not_a_silent_identity():
    with pytest.raises(ValueError):
        I.canonicalize()


def test_precedence_prefers_arxiv_then_doi_then_corpus_then_the_sha():
    everything = dict(external_ids={"ArXiv": "2410.07698", "DOI": "10.1/x", "CorpusId": 7},
                      s2_paper_id="sha")
    assert I.canonicalize(**everything).kind == "arxiv"
    assert I.canonicalize(external_ids={"DOI": "10.1/x", "CorpusId": 7}).kind == "doi"
    assert I.canonicalize(external_ids={"CorpusId": 7}).kind == "corpus"
    assert I.canonicalize(s2_paper_id="sha").kind == "s2"


def test_external_id_keys_are_read_case_insensitively():
    """Callers hand us dicts from several sources; a KeyError on capitalization drops the id."""
    assert I.canonicalize(external_ids={"arxiv": "2410.07698"}).arxiv_id == "2410.07698"
    assert I.canonicalize(external_ids={"ARXIV": "2410.07698"}).arxiv_id == "2410.07698"


def test_a_doi_is_compared_case_insensitively_as_the_spec_requires():
    upper = I.canonicalize(external_ids={"DOI": "10.1145/ABC"})
    lower = I.canonicalize(external_ids={"DOI": "10.1145/abc"})
    assert upper == lower


def test_a_canonical_id_round_trips_through_its_string_key():
    cid = I.CanonicalId("arxiv", "cs/9901002")
    assert I.CanonicalId.parse(cid.key()) == cid


def test_ids_sort_totally_so_artifact_ordering_never_depends_on_a_set():
    """Every artifact sorts by ``(-score, canonical.key())``.

    Reproducibility rests on this: without a total order, ``as_completed`` arrival order reaches
    disk and an unchanged policy stops reproducing byte-identically.
    """
    unsorted = [I.CanonicalId("s2", "b"), I.CanonicalId("arxiv", "2"), I.CanonicalId("arxiv", "1")]
    assert sorted(unsorted) == [
        I.CanonicalId("arxiv", "1"), I.CanonicalId("arxiv", "2"), I.CanonicalId("s2", "b"),
    ]


def test_an_unknown_id_kind_is_rejected_at_construction():
    with pytest.raises(ValueError, match="unknown id kind"):
        I.CanonicalId("openreview", "wIflv5cQiU")
