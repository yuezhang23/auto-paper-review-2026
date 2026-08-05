"""The retrieval gate: when was the paper written, and what may therefore count as prior work.

These cover the three modules that decide what enters a candidate pool —
``modules/shared/cutoff``, ``modules/shared/titlematch``, ``modules/shared/baselines`` — and
they exist because every failure they describe was silent. Retrieval returning a paper from the
future, or the eval reporting a self-retrieval the pipeline believed it removed, produces
plausible output and a wrong answer; nothing throws.
"""
from __future__ import annotations

import pytest

from review_pipeline.modules.shared import baselines as B
from review_pipeline.modules.shared import cutoff as C
from review_pipeline.modules.shared import titlematch as T


# ── the cutoff resolver ───────────────────────────────────────────────────────────────
def test_arxiv_id_month_puts_old_style_ids_in_the_right_century():
    """``hep-th/9901001`` is January 1999. Reading it as 2099 would exclude every pre-2000
    paper as 'published in the future' — which is what a naive ``yy*12+mm`` does."""
    assert C.arxiv_id_month("hep-th/9901001") < C.arxiv_id_month("0704.0001")
    assert C.arxiv_id_month("0704.0001") < C.arxiv_id_month("2410.07698")
    assert C.arxiv_id_month("2410.07698") < C.arxiv_id_month("2604.13997")


def test_an_unresolvable_cutoff_fails_open():
    """No evidence means no filtering, never a guess. An over-strict cutoff hides real prior
    work and nothing downstream can tell that it happened."""
    resolved = C.resolve_cutoff()
    assert not resolved.enforced
    assert resolved.excludes_arxiv_id("2604.13997") is False
    assert resolved.excludes_published("2099-01-01") is False


def test_the_paper_s_own_arxiv_date_beats_the_venue_table():
    resolved = C.resolve_cutoff(paper_metadata={"published": "2025-06-01"}, venue="ICLR")
    assert (resolved.date, resolved.source) == ("2025-06-01", "arxiv_metadata")


def test_an_explicit_date_beats_everything_inferred():
    resolved = C.resolve_cutoff(explicit_date="2024-01-01",
                                paper_metadata={"published": "2025-06-01"}, venue="ICLR")
    assert (resolved.date, resolved.source) == ("2024-01-01", "explicit")


def test_a_recorded_cutoff_is_replayed_verbatim():
    """The pipeline and the novelty gate must not disagree about one paper's date. Whoever
    resolves it first persists it; everyone else replays."""
    resolved = C.resolve_cutoff(recorded={"date": "2023-03-03", "source": "arxiv_metadata",
                                          "confidence": "high"}, venue="ICLR")
    assert (resolved.date, resolved.source) == ("2023-03-03", "arxiv_metadata")


def test_the_bibliography_may_loosen_a_venue_cutoff_but_never_tighten_it():
    """The newest work a paper cites proves it is *at least* that new — a lower bound, biased
    low. Measured against ICLR-2026 the floor lands up to 19 months early, so allowing it to
    tighten would move a year of genuine prior work into ``excluded_later``, silently."""
    old_refs = [f"24{m:02d}.0000{i}" for i, m in enumerate([1, 2, 3, 4, 5, 6, 7, 8], 1)]
    loosened = C.resolve_cutoff(reference_arxiv_ids=old_refs, venue="ICLR")
    assert loosened.date == C.VENUE_CUTOFF["ICLR"], "an early bibliography must not tighten"

    new_refs = [f"26{m:02d}.0000{i}" for i, m in enumerate([1, 2, 3, 4, 5, 6, 7, 8], 1)]
    loosened = C.resolve_cutoff(reference_arxiv_ids=new_refs, venue="ICLR")
    assert loosened.date > C.VENUE_CUTOFF["ICLR"], "a late bibliography must loosen"


def test_one_outlier_reference_does_not_move_the_cutoff():
    """Paper 9 cites ``arXiv:2512.12622`` four months clear of its next-newest reference — an
    OCR digit error. One trim beats a percentile, which would also discard real signal."""
    refs = [f"25{m:02d}.0000{i}" for i, m in enumerate([1, 2, 3, 4, 5, 6, 7, 8], 1)] + \
           ["2512.12622"]
    floor, evidence = C.bibliography_floor(refs)
    assert evidence["trimmed_yymm"] == "2512"
    assert evidence["floor_yymm"] == "2508"


def test_too_few_references_is_not_a_clock():
    floor, evidence = C.bibliography_floor(["2401.00001", "2402.00002"])
    assert floor is None and evidence["reason"] == "too_few_ids"


def test_an_undated_candidate_survives_the_gate():
    """Same contract the novelty pool already used: excluding on missing metadata would drop
    old work whose date merely failed to resolve, which is the worse error."""
    resolved = C.resolve_cutoff(explicit_date="2025-10-08")
    assert resolved.excludes_published("") is False
    kept, later = C.partition_metadata({"a": {"published": ""}, "b": {"published": "2026-04-01"}},
                                       resolved)
    assert set(kept) == {"a"} and [r["arxiv_id"] for r in later] == ["b"]


def test_the_measured_leaks_are_excluded_and_real_prior_work_is_not():
    """The 15 post-submission retrievals measured on the eval corpus, by id alone."""
    resolved = C.resolve_cutoff(explicit_date="2025-10-08")
    leaks = ["2604.13997", "2603.03903", "2606.12485", "2602.14095", "2511.16839"]
    keeps = ["2410.07698", "2107.03502", "2006.11239", "1711.04623", "hep-th/9901001"]
    assert all(resolved.excludes_arxiv_id(i) for i in leaks)
    assert not any(resolved.excludes_arxiv_id(i) for i in keeps)


# ── title matching ────────────────────────────────────────────────────────────────────
def test_same_title_is_symmetric_under_truncation():
    """A search result's title is often truncated. Coverage is directional, so without always
    making the shorter string the needle the answer would depend on argument order."""
    full = "Enhancing Zeroth-order Fine-tuning for Language Models with Low-rank Gradients"
    short = "Enhancing Zeroth-order Fine-tuning for Language Models with Low-rank"
    assert T.same_title(full, short) is T.same_title(short, full) is True


def test_same_title_absorbs_ocr_hyphenation_and_punctuation():
    assert T.same_title("Long- Context Tuning for Video Generation",
                        "Long-Context Tuning for Video Generation")


def test_same_title_rejects_different_works():
    assert not T.same_title("Flow Matching for Generative Modeling",
                            "Denoising Diffusion Probabilistic Models")


def test_a_short_title_must_match_exactly():
    """Below the comparable length, coverage finds spurious overlap between unrelated strings."""
    assert T.same_title("BEIR", "BEIR")
    assert not T.same_title("BEIR", "BERT")


# ── baseline name matching ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("name,title", [
    ("LCT", "Long Context Tuning for Video Generation"),
    ("IC-LoRA", "In-Context LoRA for Diffusion Transformers"),
    # Prefix blends: the shape plain initials cannot reach. Both are works a reviewer named
    # when arguing a paper was not novel, and retrieval could not recognize either.
    ("LoZO", "Enhancing Zeroth-order Fine-tuning for Language Models with Low-rank Gradients"),
    ("SubZero", "Zeroth-Order Fine-Tuning of LLMs in Random Subspaces"),
    ("TSDiff", "Self-Guiding Diffusion Models for Probabilistic Time Series Forecasting"),
])
def test_a_paper_is_found_under_the_name_others_cite_it_by(name, title):
    assert B.matches_name(name, title)


def test_a_name_too_short_to_be_distinctive_is_not_matched():
    assert not B.matches_name("GP", "Gaussian Processes for Machine Learning")


def test_prefix_blend_needs_at_least_one_real_prefix():
    """An all-initials reading is ``title_acronyms``'s job; allowing it here would duplicate
    that with looser bounds and buy only false positives."""
    assert not B.prefix_blend("abcd", "Attention Beats Convolution Deeply")


def test_mark_baselines_flags_and_counts():
    candidates = [{"title": "Zeroth-Order Fine-Tuning of LLMs in Random Subspaces",
                   "abstract": ""},
                  {"title": "Denoising Diffusion Probabilistic Models", "abstract": ""}]
    assert B.mark_baselines(candidates, ["SubZero"]) == 1
    assert candidates[0]["is_baseline"] and candidates[0]["baseline_match"] == "SubZero"
    assert not candidates[1]["is_baseline"]
