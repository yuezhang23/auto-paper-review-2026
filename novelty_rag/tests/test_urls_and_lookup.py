"""Identifier extraction and attribution — offline, no network.

The failure that matters here is **misattribution**, not a missed link. A review holds a dozen
URLs and names five works; hand the wrong id to the wrong name and it resolves confidently to the
wrong paper, lands in the recall denominator, and nothing downstream can detect it. So most of
these tests are about the resolver *refusing* to guess.
"""
from __future__ import annotations

import pytest

from novelty_rag.core import lookup, urls

REVIEW = """\
The idea itself is not novel. Similar approaches exist (see [1] and [2]).
Also the authors ignore Oren et al. 2023, https://openreview.net/forum?id=KS8mIvetg2 .
FineFilter is closely related.

[1] Detecting Overfitting via Adversarial Examples (https://arxiv.org/abs/1903.02380)
[2] Model Validation Using Mutated Training Labels (https://arxiv.org/pdf/1905.10201v4)
[3] Natural Questions, doi.org/10.1162/tacl_a_00276
"""


# ── extraction ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,kind,value", [
    ("https://arxiv.org/abs/2410.05229", "arxiv", "2410.05229"),
    ("https://arxiv.org/pdf/2404.06209v2", "arxiv", "2404.06209"),
    # arXiv's HTML rendering, which is what a web search actually returns.
    ("https://arxiv.org/html/2505.03019v1", "arxiv", "2505.03019"),
    ("http://arxiv.org/html/2511.04228v1", "arxiv", "2511.04228"),
    ("http://arxiv.org/pdf/2311.04850.pdf", "arxiv", "2311.04850"),
    ("arXiv:1903.02380", "arxiv", "1903.02380"),
    ("arxiv.org/abs/cs/9901002", "arxiv", "cs/9901002"),
    ("https://doi.org/10.1162/tacl_a_00276", "doi", "10.1162/tacl_a_00276"),
    ("doi: 10.1007/s11192-026-05557-6", "doi", "10.1007/s11192-026-05557-6"),
    ("https://aclanthology.org/2023.acl-long.1", "acl", "2023.acl-long.1"),
    ("https://aclanthology.org/2020.emnlp-main.550.pdf", "acl", "2020.emnlp-main.550"),
    ("https://aclanthology.org/P19-1234/", "acl", "P19-1234"),
    ("https://openreview.net/forum?id=AjXkRZIvjB", "openreview", "AjXkRZIvjB"),
    ("https://openreview.net/pdf?id=KS8mIvetg2", "openreview", "KS8mIvetg2"),
    ("CorpusID: 220265661", "corpus", "220265661"),
])
def test_every_identifier_shape_a_reviewer_writes(text, kind, value):
    refs = urls.extract(text)
    assert [(r.kind, r.value) for r in refs] == [(kind, value)]


def test_an_acl_id_keeps_its_dots():
    """A non-greedy match with a word-boundary terminator yields '2023' and looks fine."""
    assert urls.extract("aclanthology.org/2023.acl-long.1")[0].value == "2023.acl-long.1"


def test_a_link_yields_one_reference_not_three():
    """arxiv.org/abs/X matches two arXiv patterns; a DataCite DOI contains an arXiv id."""
    assert len(urls.extract("https://arxiv.org/abs/2410.05229")) == 1
    refs = urls.extract("https://doi.org/10.48550/arXiv.2410.05229")
    assert [r.kind for r in refs] == ["doi"]


def test_a_bare_number_is_never_an_arxiv_id():
    """'2410.05229' is indistinguishable from a section number or a hyperparameter, and a false
    identity is far worse than a missing one."""
    assert urls.extract("see section 2410.05229 of the appendix") == []
    assert urls.extract("we train for 2024.10 epochs") == []


def test_trailing_sentence_punctuation_is_not_part_of_the_id():
    assert urls.extract("(https://arxiv.org/abs/1903.02380).")[0].value == "1903.02380"
    assert urls.extract("see doi.org/10.1162/tacl_a_00276, which")[0].value \
        == "10.1162/tacl_a_00276"


def test_references_come_back_in_document_order():
    assert [r.kind for r in urls.extract(REVIEW)] == ["openreview", "arxiv", "arxiv", "doi"]


def test_a_ref_exposes_a_canonical_key_only_where_one_exists():
    """acl and openreview are lookup handles, not identities — the caller must resolve them."""
    assert urls.first("arxiv.org/abs/1903.02380").key == "arxiv:1903.02380"
    assert urls.first("doi.org/10.1162/tacl_a_00276").key == "doi:10.1162/tacl_a_00276"
    assert urls.first("openreview.net/forum?id=abc").key == ""
    assert urls.first("aclanthology.org/2023.acl-long.1").key == ""


# ── attribution ───────────────────────────────────────────────────────────────────

def test_an_id_inside_the_name_needs_no_attribution():
    ref, how = urls.attribute("Foo (https://arxiv.org/abs/1903.02380)", REVIEW)
    assert (how, ref.value) == ("in_name", "1903.02380")


def test_a_numbered_reference_marker_finds_its_own_entry():
    """This is how reviewers actually write reference lists, and it is exact."""
    for marker, expected in (("[1]", "1903.02380"), ("[2]", "1905.10201")):
        ref, how = urls.attribute(f"{marker} Some Title", REVIEW)
        assert (how, ref.value) == ("reference_marker", expected)


def test_the_reference_list_wins_over_an_inline_callout():
    """'[1]' appears mid-prose first and carries no URL; the entry at the end carries it."""
    ref, _ = urls.attribute("[1] Detecting Overfitting", REVIEW)
    assert ref.value == "1903.02380"


def test_a_marker_entry_does_not_bleed_into_the_next_one():
    ref, _ = urls.attribute("[2] Model Validation", REVIEW)
    assert ref.value == "1905.10201"          # not [3]'s DOI


def test_proximity_attributes_a_link_that_follows_a_name():
    ref, how = urls.attribute("Oren et al. 2023", REVIEW)
    assert (how, ref.kind, ref.value) == ("proximity", "openreview", "KS8mIvetg2")


def test_proximity_refuses_when_two_ids_are_in_range():
    """A coin flip here is a permanent wrong answer in the oracle."""
    text = "Compare against Foo, see https://arxiv.org/abs/1111.11111 and arXiv:2222.22222"
    ref, how = urls.attribute("Foo", text)
    assert (ref, how) == (None, "none")


def test_a_name_with_no_link_gets_nothing():
    ref, how = urls.attribute("FineFilter", REVIEW)
    assert (ref, how) == (None, "none")


def test_a_name_absent_from_the_text_gets_nothing():
    assert urls.attribute("Some Work Never Mentioned", REVIEW) == (None, "none")


def test_a_very_short_name_is_not_probed_by_proximity():
    """'AI' would match inside a hundred words and drag in whatever URL came next."""
    assert urls.attribute("AI", "AI is great, see https://arxiv.org/abs/1111.11111")[0] is None


# ── the miner's backfill ──────────────────────────────────────────────────────────

def test_the_miner_backfills_an_id_the_model_missed():
    from novelty_rag.bench import mine
    from novelty_rag.core.corpus import Paper, parse_reviewers

    paper = Paper(stem="1", paper_id="p", title="t", decision="Reject", accepted=False,
                  average_rating=2.0, markdown_path=None,
                  reviewers=parse_reviewers([{}, {"review_id": "r1", "summary": "",
                                                  "strengths": "", "weaknesses": REVIEW,
                                                  "questions": "", "rating": 2.0}]))
    out = mine.normalize({
        "arguments": [{"review_id": "r1", "polarity": "objection",
                       "concern_type": "similar_to_existing",
                       "quote": "The idea itself is not novel.", "explanation": "",
                       "referents": [
                           # The model returned no id for either of these.
                           {"raw_name": "[1] Detecting Overfitting via Adversarial Examples",
                            "referent_type": "prior_paper"},
                           {"raw_name": "Oren et al. 2023", "referent_type": "prior_paper"},
                           {"raw_name": "FineFilter", "referent_type": "prior_paper"},
                       ]}],
        "summary": "",
    }, paper)

    by_name = {t["raw_name"]: t for t in out["targets"]}
    assert by_name["[1] Detecting Overfitting via Adversarial Examples"]["arxiv_id_hint"] \
        == "1903.02380"
    assert by_name["Oren et al. 2023"]["external_ref"]["kind"] == "openreview"
    assert by_name["FineFilter"]["external_ref"] is None
    assert out["validation"]["id_sources"]["reference_marker"] == 1
    assert out["validation"]["id_sources"]["proximity"] == 1


def test_a_reviewers_link_overrides_a_conflicting_model_hint_and_records_it():
    """A link parsed from the literal text beats a model's report of what the text said."""
    from novelty_rag.bench import mine

    ref = mine._clean_referent(
        {"raw_name": "[1] Detecting Overfitting via Adversarial Examples",
         "referent_type": "prior_paper", "arxiv_id_hint": "9999.99999"},
        {}, REVIEW,
    )
    assert ref["arxiv_id_hint"] == "1903.02380"
    assert "9999.99999" in ref["id_conflict"]


# ── lookup dispatch ───────────────────────────────────────────────────────────────

def test_an_unknown_kind_is_reported_not_guessed():
    ref = urls.PaperRef("pubmed", "12345", 0, 0, "")
    assert lookup.resolve_ref(ref) == (None, "unknown_kind")


def test_no_ref_at_all_is_its_own_answer():
    assert lookup.resolve_ref(None) == (None, "no_ref")


def test_openreview_is_no_longer_declared_unresolvable():
    """Their API is unreachable, but an id-verified web search recovers the title."""
    assert "openreview" not in lookup.UNRESOLVABLE_KINDS


def test_an_openreview_hit_must_carry_the_exact_forum_id_in_its_url():
    """Search discovers; the identifier verifies. A title-only match would be a guess."""
    class FakeTavily:
        def search(self, **kwargs):
            return {"results": [
                {"title": "A Completely Different Paper | OpenReview",
                 "url": "https://openreview.net/forum?id=SOMEOTHER"},
                {"title": "Proving Test Set Contamination in Black-Box Language Models"
                          " | OpenReview",
                 "url": "https://openreview.net/forum?id=KS8mIvetg2"},
            ]}

    record = lookup.by_openreview("KS8mIvetg2", tavily=FakeTavily())
    assert record["title"] == "Proving Test Set Contamination in Black-Box Language Models"
    assert record["externalIds"] == {"OpenReview": "KS8mIvetg2"}


def test_an_openreview_search_with_no_id_match_returns_nothing():
    class FakeTavily:
        def search(self, **kwargs):
            return {"results": [{"title": "Unrelated FAQ | OpenReview",
                                 "url": "https://docs.openreview.net/faq"}]}

    assert lookup.by_openreview("KS8mIvetg2", tavily=FakeTavily()) is None


def test_openreview_title_noise_is_stripped():
    for raw, clean in [
        ("GSM-Symbolic | OpenReview", "GSM-Symbolic"),
        ("Revision History for GSM-Symbolic", "GSM-Symbolic"),
        ("GSM-Symbolic: Understanding the ...", "GSM-Symbolic: Understanding the"),
    ]:
        assert lookup._clean_openreview_title(raw) == clean


def test_a_forum_page_is_preferred_over_the_pdf_route():
    """PDF hits arrive shouted and truncated harder than the forum page's title."""
    class FakeTavily:
        def search(self, **kwargs):
            return {"results": [
                {"title": "GSM-SYMBOLIC: UNDERSTANDING THE LIMITA",
                 "url": "https://openreview.net/pdf?id=AjXkRZIvjB"},
                {"title": "GSM-Symbolic: Understanding the Limitations of Mathematical Reasoning",
                 "url": "https://openreview.net/forum?id=AjXkRZIvjB"},
            ]}

    record = lookup.by_openreview("AjXkRZIvjB", tavily=FakeTavily())
    assert record["title"].startswith("GSM-Symbolic: Understanding")


def test_a_markdown_link_binds_a_name_to_its_url_even_when_two_are_adjacent():
    """The real 585 case. Proximity sees both URLs in its window and correctly refuses; the
    markdown binding is explicit, so it must be tried first."""
    text = ("For example, [Oren et al. 2023](https://openreview.net/pdf?id=KS8mIvetg2) proposed "
            "a permutation test that not only detects dataset contamination, but statistically "
            "quantify the uncertainty. Similarly, [Mirzadeh et al. 2024]"
            "(https://openreview.net/forum?id=AjXkRZIvjB) perturbed the GSM-8K.")
    ref, how = urls.attribute("Oren et al. 2023", text)
    assert (how, ref.kind, ref.value) == ("markdown_link", "openreview", "KS8mIvetg2")
    ref, how = urls.attribute("Mirzadeh et al. 2024", text)
    assert (how, ref.kind, ref.value) == ("markdown_link", "openreview", "AjXkRZIvjB")


def test_a_markdown_link_matches_a_name_the_model_reworded_slightly():
    """The model drops the "[1] " prefix; the link text still has to be recognized as the name."""
    text = "[Detecting Overfitting via Adversarial Examples](https://arxiv.org/abs/1903.02380)"
    ref, how = urls.attribute("Detecting Overfitting via Adversarial Examples, Werpachowski",
                              text)
    assert (how, ref.value) == ("markdown_link", "1903.02380")


def test_a_markdown_link_for_a_different_work_is_not_stolen():
    text = "[Someone Else 2020](https://arxiv.org/abs/2000.00001) did other things."
    assert urls.attribute("Our Target Work", text) == (None, "none")
