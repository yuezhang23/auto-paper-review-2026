"""The cache: the sub-hash decomposition that makes iterations free, and the immutability that
keeps keep/discard meaningful."""
from __future__ import annotations

import pytest

from novelty_rag.core import cache as K


def test_an_artifact_records_the_policy_subhash_it_depended_on(tmp_path):
    """Change a fusion weight and no stage sub-hash moves, so cached channel output is reused and
    the iteration issues zero API calls. That decomposition is the difference between a loop that
    can afford forty iterations and one that cannot afford five.
    """
    a = K.stage_path("queries", "585", subhash="aaa111", version="query.v1", root=tmp_path)
    b = K.stage_path("queries", "585", subhash="bbb222", version="query.v1", root=tmp_path)
    assert a != b
    assert a.name == "585.query.v1.aaa111.json"


def test_a_cached_value_is_computed_once_and_then_reused(tmp_path):
    path = K.stage_path("mined", "585", root=tmp_path)
    calls = []
    compute = lambda: (calls.append(1), {"x": 1})[1]  # noqa: E731
    assert K.cached_call(path, compute) == {"x": 1}
    assert K.cached_call(path, compute) == {"x": 1}
    assert len(calls) == 1


def test_a_half_written_file_from_a_killed_run_is_recomputed_not_believed(tmp_path):
    """A truncated JSON file must not be silently treated as a result.

    The loop reads cached artifacts to decide keep or discard; a partial answer accepted as
    complete writes a permanent false verdict into the ledger.
    """
    path = K.stage_path("mined", "585", root=tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"arguments": [1, 2')
    stats = K.CacheStats()
    assert K.cached_call(path, lambda: {"ok": True}, stats=stats) == {"ok": True}
    assert stats.corrupt == 1


def test_an_empty_artifact_from_a_failed_stage_does_not_stand_in_for_a_real_one(tmp_path):
    """Matches v0's rule: a cached value is reused only when it exists *and* is truthy."""
    path = K.stage_path("mined", "585", root=tmp_path)
    K.save_cached(path, {})
    assert K.load_cached(path) is None
    K.save_cached(path, [])
    assert K.load_cached(path) is None


def test_forcing_skips_the_read_but_still_writes(tmp_path):
    path = K.stage_path("mined", "585", root=tmp_path)
    K.cached_call(path, lambda: {"v": 1})
    assert K.cached_call(path, lambda: {"v": 2}, force=True) == {"v": 2}
    assert K.load_cached(path) == {"v": 2}


def test_bumping_a_prompt_version_recomputes_instead_of_answering_with_the_old_prompt(tmp_path):
    """Without this, editing a prompt changes nothing on a warm cache and the iteration reports
    the *old* prompt's score as the new prompt's result — a silent false negative, which is the
    worst kind for a loop that writes permanent ledger rows.
    """
    path = K.stage_path("mined", "585", root=tmp_path)
    first = K.versioned_call(path, lambda: {"n": 1}, version="mine.v1")
    assert first["prompt_version"] == "mine.v1"
    again = K.versioned_call(path, lambda: {"n": 99}, version="mine.v1")
    assert again["n"] == 1                                   # cache hit
    bumped = K.versioned_call(path, lambda: {"n": 2}, version="mine.v2")
    assert bumped["n"] == 2 and bumped["prompt_version"] == "mine.v2"


def test_an_external_fact_is_never_refetched_once_stored(tmp_path):
    """Semantic Scholar re-indexes: citation counts move, abstracts appear, result order drifts.

    An *unchanged* policy re-scoring against a changed graph makes keep/discard noise rather than
    signal, so external facts are write-once.
    """
    store = K.ImmutableStore("s2/nodes", root=tmp_path)
    fetches = []
    for _ in range(3):
        store.get_or_fetch("ARXIV:2410.07698", lambda: (fetches.append(1), {"t": "x"})[1])
    assert len(fetches) == 1
    assert store.stats() == {"stage": "s2/nodes", "n_from_cache": 2, "n_fetched": 1}


def test_a_cache_cold_run_is_visibly_not_comparable_to_a_warm_one(tmp_path):
    """``n_from_cache`` / ``n_fetched`` go into the manifest so a reader can tell."""
    store = K.ImmutableStore("s2/nodes", root=tmp_path)
    store.get_or_fetch("A", lambda: {"a": 1})
    store.get_or_fetch("A", lambda: {"a": 1})
    assert store.stats()["n_fetched"] == 1
    assert store.stats()["n_from_cache"] == 1


def test_refreshing_a_node_is_possible_but_must_be_asked_for(tmp_path):
    store = K.ImmutableStore("s2/nodes", root=tmp_path)
    store.get_or_fetch("A", lambda: {"citations": 1})
    assert store.get_or_fetch("A", lambda: {"citations": 2})["citations"] == 1
    assert store.get_or_fetch("A", lambda: {"citations": 2}, refresh=True)["citations"] == 2


@pytest.mark.parametrize("key", [
    "ARXIV:2410.07698", "ARXIV:cs/9901002", "DOI:10.48550/arxiv.2502.11811",
    "CorpusId:276408885", "arxiv:2410.07698", "s2:title-abc123",
])
def test_an_id_becomes_a_filename_without_a_separator_surviving(tmp_path, key):
    path = K.ImmutableStore("s2/nodes", root=tmp_path).path_for(key)
    assert ":" not in path.name
    assert "/" not in path.name


def test_two_different_ids_never_collide_onto_one_file(tmp_path):
    """Sanitization must be injective, or one paper's record answers for another's."""
    store = K.ImmutableStore("s2/nodes", root=tmp_path)
    keys = ["ARXIV:2410.07698", "ARXIV:cs/9901002", "DOI:10.48550/arxiv.2502.11811",
            "CorpusId:276408885", "arxiv:2410.07698", "s2:title-abc123", "ARXIV_2410.07698"]
    paths = [store.path_for(k) for k in keys]
    assert len(set(paths)) == len(keys)


def test_a_markdown_artifact_round_trips_as_text_not_json(tmp_path):
    path = K.stage_path("matrix", "585", root=tmp_path, suffix=".md")
    K.save_cached(path, "# Heading\n\nBody with \"quotes\".\n")
    assert K.load_cached(path).startswith("# Heading")


def test_the_hit_ratio_is_none_before_anything_happens_rather_than_zero(tmp_path):
    """Zero would read as "nothing was cached", which is a different claim from "no lookups"."""
    assert K.CacheStats().hit_ratio is None
