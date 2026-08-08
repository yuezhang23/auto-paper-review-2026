"""Backend selection and the Tavily → identifier → metadata path. Offline, no network.

Two things here can go wrong silently, and both are what these tests are for.

**Rank order.** ``fuse()`` scores a candidate by its best rank per channel, so if this backend
returns Tavily's hits in any order but Tavily's, every channel weight in ``policy.yaml`` starts
weighting something other than what its name says. Nothing would raise; the loop would just tune
against a scrambled signal.

**Abstract provenance.** The adjudicator quotes a candidate's abstract as evidence in the graph.
Tavily's ``content`` is a truncated page extract that frequently starts mid-sentence or inside
navigation chrome, so using it as the abstract would put mangled text into the record as if it
were the paper's own words.
"""
from __future__ import annotations

import pytest

from novelty_rag.core import search as search_mod


class FakeTavily:
    """Stands in for ``TavilyClient``. Records the kwargs it was called with."""

    def __init__(self, urls=(), *, fail: bool = False) -> None:
        self.urls = list(urls)
        self.fail = fail
        self.calls: list[dict] = []

    def search(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("tavily is down")
        return {"results": [{"url": u, "title": "page title",
                             "content": "truncated navigation chrome …"} for u in self.urls]}


@pytest.fixture(autouse=True)
def isolated_metadata_cache(tmp_path, monkeypatch):
    """Point the identifier → record cache at a temp dir.

    Without this these tests read the developer's real cache, so whether ``by_arxiv`` gets called
    depends on what a previous *live* run happened to have already resolved — a test that passes or
    fails based on the contents of ``/tmp``.
    """
    from novelty_rag.core.cache import ImmutableStore

    monkeypatch.setattr(search_mod, "_METADATA_STORE",
                        ImmutableStore("paper_meta", root=tmp_path, shard=True))
    return tmp_path


@pytest.fixture()
def no_keys(monkeypatch):
    """No key of any kind in the environment, and `.env` never consulted."""
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)
    monkeypatch.delenv("NOVELTY_SEARCH_BACKEND", raising=False)
    monkeypatch.setattr(search_mod, "tavily_key", lambda: "")
    monkeypatch.setattr(search_mod, "tavily_client", lambda: None)
    return monkeypatch


@pytest.fixture()
def fake_lookup(monkeypatch):
    """``lookup.by_arxiv`` / ``by_acl`` / ``by_doi``, answering from a fixed table."""
    seen: dict[str, list] = {"arxiv": [], "acl": [], "doi": []}

    def by_arxiv_batch(ids):
        seen["arxiv"].append(list(ids))
        return {
            i: {"paperId": "", "externalIds": {"ArXiv": i}, "title": f"Paper {i}",
                "abstract": f"The real abstract of {i}.", "year": 2023,
                "publicationDate": "2023-05-01", "venue": "arXiv"}
            for i in ids if i != "9999.99999"          # this one is a miss
        }, ""

    def by_acl(acl_id):
        seen["acl"].append(acl_id)
        return {"paperId": "", "externalIds": {"ACL": acl_id}, "title": f"ACL {acl_id}",
                "abstract": "acl abstract", "year": 2023, "publicationDate": "2023-01-01",
                "venue": "ACL"}

    def by_doi(doi):
        seen["doi"].append(doi)
        return None                                    # unresolvable, to prove it is dropped

    from novelty_rag.core import lookup as lookup_mod
    monkeypatch.setattr(lookup_mod, "by_arxiv_batch", by_arxiv_batch)
    monkeypatch.setattr(lookup_mod, "by_acl", by_acl)
    monkeypatch.setattr(lookup_mod, "by_doi", by_doi)
    return seen


@pytest.fixture()
def arxiv_unreachable(monkeypatch):
    """``by_arxiv_batch`` answering the way a 429 does: nothing, plus an error."""
    calls: list[list[str]] = []

    def by_arxiv_batch(ids):
        calls.append(list(ids))
        return {}, "HTTPError: 429"

    from novelty_rag.core import lookup as lookup_mod
    monkeypatch.setattr(lookup_mod, "by_arxiv_batch", by_arxiv_batch)
    return calls


# ── the URL → record path ─────────────────────────────────────────────────────────

def test_keeps_tavilys_ranking(fake_lookup):
    """Order in equals order out. `fuse()` reads ranks, so this is the contract."""
    records = search_mod.records_for_urls([
        "https://arxiv.org/abs/2410.05229",
        "https://arxiv.org/abs/1903.02380",
        "https://arxiv.org/pdf/2404.06209v2",
    ])
    assert [r["externalIds"]["ArXiv"] for r in records] == [
        "2410.05229", "1903.02380", "2404.06209",
    ]


def test_batches_arxiv_ids_into_one_lookup(fake_lookup):
    search_mod.records_for_urls([
        "https://arxiv.org/abs/2410.05229", "https://arxiv.org/abs/1903.02380",
    ])
    assert len(fake_lookup["arxiv"]) == 1, "one batched call, not one per URL"
    assert fake_lookup["arxiv"][0] == ["2410.05229", "1903.02380"]


def test_dedupes_by_identity_at_the_best_rank(fake_lookup):
    """The same paper as abs page and PDF is one candidate, held at its first position."""
    records = search_mod.records_for_urls([
        "https://arxiv.org/abs/2410.05229",
        "https://arxiv.org/pdf/2410.05229v3",
        "https://arxiv.org/abs/1903.02380",
    ])
    assert [r["externalIds"]["ArXiv"] for r in records] == ["2410.05229", "1903.02380"]


def test_drops_urls_carrying_no_identifier(fake_lookup):
    records = search_mod.records_for_urls([
        "https://arxiv.org/list/cs.CL/recent",
        "https://example.com/blog/why-llms-memorize",
        "https://arxiv.org/abs/2410.05229",
    ])
    assert [r["externalIds"]["ArXiv"] for r in records] == ["2410.05229"]


def test_drops_an_id_that_does_not_resolve(fake_lookup):
    """A hit we cannot cash in is not a candidate. Better a smaller pool than a titleless one."""
    records = search_mod.records_for_urls([
        "https://arxiv.org/abs/9999.99999", "https://arxiv.org/abs/2410.05229",
    ])
    assert [r["externalIds"]["ArXiv"] for r in records] == ["2410.05229"]


def test_resolves_acl_ids_too(fake_lookup):
    records = search_mod.records_for_urls(["https://aclanthology.org/2023.acl-long.1"])
    assert fake_lookup["acl"] == ["2023.acl-long.1"]
    assert records[0]["title"] == "ACL 2023.acl-long.1"


def test_an_identifier_is_resolved_once_ever(fake_lookup):
    """The same id in two queries is one lookup. arXiv 429s long before a sweep ends otherwise."""
    search_mod.records_for_urls(["https://arxiv.org/abs/2410.05229"])
    records = search_mod.records_for_urls([
        "https://arxiv.org/html/2410.05229v2", "https://aclanthology.org/2023.acl-long.1",
    ])
    assert fake_lookup["arxiv"] == [["2410.05229"]], "the second call must come from cache"
    assert [r["title"] for r in records] == ["Paper 2410.05229", "ACL 2023.acl-long.1"]


def test_a_cached_miss_is_not_retried(fake_lookup):
    """A real "arXiv does not have this" is remembered. Refetching it every iteration is a leak."""
    assert search_mod.records_for_urls(["https://arxiv.org/abs/9999.99999"]) == []
    assert search_mod.records_for_urls(["https://arxiv.org/abs/9999.99999"]) == []
    assert fake_lookup["arxiv"] == [["9999.99999"]], "asked once, remembered as a miss"


def test_doi_org_rescues_a_rate_limited_arxiv(arxiv_unreachable, monkeypatch):
    """arXiv's API is the most rate-limited dependency here; its DataCite DOI is the other door."""
    from novelty_rag.core import lookup as lookup_mod
    monkeypatch.setattr(lookup_mod, "by_arxiv_via_doi", lambda i: {
        "paperId": "", "externalIds": {"ArXiv": i, "DOI": f"10.48550/arXiv.{i}"},
        "title": f"Recovered {i}", "abstract": "full abstract", "year": 2024,
        "publicationDate": "2024-10-07", "venue": "arXiv",
    })
    records = search_mod.records_for_urls(["https://arxiv.org/abs/2410.05229"])
    assert [r["title"] for r in records] == ["Recovered 2410.05229"]


def test_a_rescued_record_is_cached_so_the_fallback_is_paid_once(arxiv_unreachable, monkeypatch):
    from novelty_rag.core import lookup as lookup_mod
    calls: list[str] = []

    def via_doi(i):
        calls.append(i)
        return {"paperId": "", "externalIds": {"ArXiv": i}, "title": f"Recovered {i}",
                "abstract": "a", "year": 2024, "publicationDate": "2024-10-07", "venue": "arXiv"}

    monkeypatch.setattr(lookup_mod, "by_arxiv_via_doi", via_doi)
    search_mod.records_for_urls(["https://arxiv.org/abs/2410.05229"])
    search_mod.records_for_urls(["https://arxiv.org/pdf/2410.05229"])
    assert calls == ["2410.05229"]


def test_a_failed_lookup_is_never_cached_as_a_miss(arxiv_unreachable, monkeypatch):
    """The regression that poisoned 47 known-good papers into the cache as permanent misses.

    A batch is one request, so a single 429 returns nothing for every id in it. Writing those to a
    write-once cache makes a transient outage permanent, and no later run retries them.
    """
    from novelty_rag.core import lookup as lookup_mod
    monkeypatch.setattr(lookup_mod, "by_arxiv_via_doi", lambda i: None)

    assert search_mod.records_for_urls(["https://arxiv.org/abs/2410.05229"]) == []
    assert search_mod.records_for_urls(["https://arxiv.org/abs/2410.05229"]) == []
    assert arxiv_unreachable == [["2410.05229"], ["2410.05229"]], "must be retried, not cached"


def test_a_failed_lookup_is_counted(arxiv_unreachable, monkeypatch):
    """A thin pool caused by an outage must be visible in the manifest, not inferred."""
    from novelty_rag.core import lookup as lookup_mod
    monkeypatch.setattr(lookup_mod, "by_arxiv_via_doi", lambda i: None)

    before = search_mod.TAVILY_STATS.lookup_failures
    search_mod.records_for_urls(["https://arxiv.org/abs/2410.05229"])
    assert search_mod.TAVILY_STATS.lookup_failures == before + 1


def test_abstract_comes_from_the_registry_not_from_tavily(fake_lookup):
    """The whole reason for the second step: an abstract is quoted as evidence downstream."""
    backend = search_mod.TavilyBackend(FakeTavily(["https://arxiv.org/abs/2410.05229"]),
                                       min_interval=0.0)
    record = backend.search("memorization", limit=5)[0]
    assert record["abstract"] == "The real abstract of 2410.05229."
    assert "navigation chrome" not in record["abstract"]


def test_search_restricts_to_paper_hosts(fake_lookup):
    client = FakeTavily(["https://arxiv.org/abs/2410.05229"])
    search_mod.TavilyBackend(client, min_interval=0.0).search("q", limit=7)
    assert client.calls[0]["include_domains"] == ["arxiv.org", "aclanthology.org"]
    assert client.calls[0]["max_results"] == 7


def test_a_failed_search_returns_nothing_and_never_raises(fake_lookup):
    backend = search_mod.TavilyBackend(FakeTavily(["x"], fail=True), min_interval=0.0)
    assert backend.search("q") == []


def test_an_empty_query_costs_no_request(fake_lookup):
    client = FakeTavily(["https://arxiv.org/abs/2410.05229"])
    assert search_mod.TavilyBackend(client, min_interval=0.0).search("   ") == []
    assert client.calls == []


# ── backend selection ─────────────────────────────────────────────────────────────

def test_auto_prefers_tavily_when_a_key_exists(no_keys, monkeypatch):
    monkeypatch.setattr(search_mod, "tavily_client", lambda: FakeTavily())
    service = search_mod.SearchService()
    assert service.backend.name == "tavily"
    assert service.reason == "auto_tavily"


def test_auto_falls_back_to_s2_without_a_tavily_key(no_keys, monkeypatch):
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "sk-test")
    service = search_mod.SearchService()
    assert service.backend.name == "semantic_scholar"
    assert service.reason == "auto_s2_api_key"


def test_auto_keyless_still_trials_s2(no_keys):
    """Unchanged behaviour: keyless S2 is tried, and the rate-limit switch catches it."""
    service = search_mod.SearchService()
    assert service.backend.name == "semantic_scholar"
    assert service.reason == "keyless_trial"


def test_tavily_requested_without_a_key_degrades_and_says_so(no_keys, capsys):
    service = search_mod.SearchService(prefer="tavily")
    assert service.backend.name == "arxiv"
    assert service.reason == "tavily_requested_but_no_key"
    assert "TAVILY_API_KEY is unset" in capsys.readouterr().out


def test_an_injected_client_is_used(no_keys):
    service = search_mod.SearchService(prefer="tavily", tavily=FakeTavily())
    assert service.backend.name == "tavily"
    assert service.reason == "requested"


def test_the_env_var_pins_the_backend(no_keys, monkeypatch):
    monkeypatch.setenv("NOVELTY_SEARCH_BACKEND", "arxiv")
    assert search_mod.SearchService().backend.name == "arxiv"


def test_an_explicit_argument_beats_the_env_var(no_keys, monkeypatch):
    monkeypatch.setenv("NOVELTY_SEARCH_BACKEND", "arxiv")
    assert search_mod.SearchService(prefer="s2").backend.name == "semantic_scholar"


def test_an_unknown_backend_is_rejected(no_keys):
    with pytest.raises(ValueError, match="unknown search backend"):
        search_mod.SearchService(prefer="google")


def test_describe_names_the_backend_and_refuses_cross_backend_comparison(no_keys):
    service = search_mod.SearchService(prefer="tavily", tavily=FakeTavily())
    described = service.describe()
    assert described["backend"] == "tavily"
    assert "tavily" in described
    assert "ONLY" in described["comparable_to"]


def test_every_backend_has_a_distinct_name(no_keys):
    """`retrieve` keys the search cache on this name; a collision would mix two pools."""
    names = {
        search_mod.SearchService(prefer="tavily", tavily=FakeTavily()).backend.name,
        search_mod.SearchService(prefer="s2").backend.name,
        search_mod.SearchService(prefer="arxiv").backend.name,
    }
    assert len(names) == 3
