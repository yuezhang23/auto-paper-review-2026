"""The novelty gate, against DeepReviewer 2.0's released contract (see REFERENCE.md)."""
from __future__ import annotations

import pytest

from experiments.p01_e2_novelty_gate import check as C
from experiments.p01_e2_novelty_gate import evidence as EV
from experiments.p01_e2_novelty_gate import gate as G
from experiments.p01_e2_novelty_gate import matrix as MX
from experiments.p01_e2_novelty_gate import setting as ST

CLAIMS = {
    "stem": "1",
    "n_claims": 3,
    "claims": [
        {"claim_id": "C01", "claim": "first router for X", "setting": "vision",
         "core_mechanism": "entropy routing", "quote": "q1", "quote_verified": True},
        {"claim_id": "C02", "claim": "better than Y", "setting": "vision",
         "core_mechanism": "distillation", "quote": "q2", "quote_verified": True},
        {"claim_id": "C03", "claim": "new bound", "setting": "theory",
         "core_mechanism": "a bound", "quote": "q3", "quote_verified": True},
    ],
}
POOL = {"candidates": [
    {"candidate_id": "P01", "arxiv_id": "1", "title": "T", "abstract": "A",
     "source": "cited", "published": "2024-01-01"},
    {"candidate_id": "P02", "arxiv_id": "2", "title": "U", "abstract": "B",
     "source": "retrieved", "published": "2024-06-01"},
]}


def _cmp(cid="P01", *, task="yes", data="yes", metric="yes", covers=True):
    return {"candidate_id": cid, "candidate_quote": "q", "does_what": "d",
            "task_match": task, "dataset_match": data, "metric_match": metric,
            "covers_core_mechanism": covers}


def _raw(verdicts, adequacy="adequate", background=()):
    return {"verdicts": verdicts, "pool_adequacy": adequacy,
            "background_only": list(background)}


def _v(cid, verdict, comparisons=(), **kw):
    base = {"claim_id": cid, "verdict": verdict, "comparisons": list(comparisons),
            "reasoning": "r", "residual_novelty": "", "confidence": "high",
            "required_repositioning": ""}
    base.update(kw)
    return base


# ── the conservative default: the rule the first version inverted ─────────────────

def test_supported_requires_comparable_work_to_have_been_examined():
    """DeepReviewer: 'if evidence gate is not met, do not output supported'.

    The original implementation repaired unsupported verdicts *toward* novel, which turned
    an empty pool into a novel paper and flattened the measure.
    """
    out = G.validate_verdicts(_raw([_v("C01", "supported", [])]), CLAIMS, POOL, "1")
    assert out["verdicts"][0]["verdict"] == "unclear"
    assert out["repairs"]["downgraded_supported_no_evidence"] == 1


def test_supported_stands_when_comparable_work_was_examined_and_does_not_cover():
    out = G.validate_verdicts(_raw([_v("C01", "supported", [_cmp(covers=False)])]), CLAIMS, POOL, "1")
    assert out["verdicts"][0]["verdict"] == "supported"
    assert out["repairs"]["downgraded_supported_no_evidence"] == 0


def test_the_task_must_positively_match():
    assert G._comparable(_cmp())
    assert not G._comparable(_cmp(task="no"))
    assert not G._comparable(_cmp(task="unknown")), "a guessed task is not a matched setting"


def test_a_positive_mismatch_on_dataset_or_metric_blocks_comparability():
    for miss in ("data", "metric"):
        assert not G._comparable(_cmp(**{miss: "no"})), miss


def test_an_unknown_dataset_or_metric_does_not_block():
    """We show the judge abstracts, which rarely name a benchmark. Requiring three 'yes'es
    made the gate unsatisfiable — the trial corpus came back 100% unclear."""
    assert G._comparable(_cmp(data="unknown", metric="unknown"))


def test_the_basis_records_whether_the_gate_was_fully_or_partly_confirmed():
    """So a verdict resting on unconfirmed criteria is never equated with a confirmed one."""
    assert G.gate_basis(_cmp()) == "full"
    assert G.gate_basis(_cmp(data="unknown")) == "partial"


def test_a_verdict_carries_the_basis_of_its_strongest_evidence():
    full = G.validate_verdicts(_raw([_v("C01", "substantially_overlapped", [_cmp()])]),
                       CLAIMS, POOL, "1")
    assert full["verdicts"][0]["gate_basis"] == "full"
    partial = G.validate_verdicts(_raw([_v("C01", "substantially_overlapped",
                                   [_cmp(metric="unknown")])]), CLAIMS, POOL, "1")
    assert partial["verdicts"][0]["gate_basis"] == "partial"


def test_supported_is_not_licensed_by_a_candidate_that_missed_the_gate():
    out = G.validate_verdicts(_raw([_v("C01", "supported", [_cmp(metric="no")])]), CLAIMS, POOL, "1")
    assert out["verdicts"][0]["verdict"] == "unclear"


def test_an_overlap_verdict_needs_a_comparable_candidate_that_covers_the_mechanism():
    out = G.validate_verdicts(_raw([_v("C01", "substantially_overlapped", [])]), CLAIMS, POOL, "1")
    assert out["verdicts"][0]["verdict"] == "unclear"
    assert out["repairs"]["downgraded_unsupported_overlap"] == 1


def test_an_overlap_verdict_stands_on_a_covering_comparable_candidate():
    out = G.validate_verdicts(_raw([_v("C01", "substantially_overlapped", [_cmp()])]),
                      CLAIMS, POOL, "1")
    assert out["verdicts"][0]["verdict"] == "substantially_overlapped"
    assert out["verdicts"][0]["evidence_ids"] == ["P01"]


def test_partially_overlapping_requires_a_named_residual_axis():
    """The tag is defined as 'explicit overlap + explicit residual novelty'."""
    out = G.validate_verdicts(_raw([_v("C01", "partially_overlapping", [_cmp()])]), CLAIMS, POOL, "1")
    assert out["verdicts"][0]["verdict"] == "substantially_overlapped"
    assert out["repairs"]["downgraded_partial_no_residual"] == 1

    ok = G.validate_verdicts(_raw([_v("C01", "partially_overlapping", [_cmp()],
                              residual_novelty="works online")]), CLAIMS, POOL, "1")
    assert ok["verdicts"][0]["verdict"] == "partially_overlapping"


@pytest.mark.parametrize("claimed", ["supported", "partially_overlapping",
                                     "substantially_overlapped", "unclear"])
@pytest.mark.parametrize("comparisons", [
    [],                              # nothing weighed
    [_cmp(task="no")],               # weighed, but failed the gate
    [_cmp(task="unknown")],
    [_cmp(metric="no")],
])
def test_no_input_without_comparable_evidence_can_produce_supported(claimed, comparisons):
    """The invariant behind the whole policy, over every way of failing the evidence gate.

    Whatever the judge says, `supported` is only reachable when a directly comparable
    candidate was actually examined. This is the assertion the first implementation would
    have failed.
    """
    out = G.validate_verdicts(_raw([_v("C01", claimed, comparisons)]), CLAIMS, POOL, "1")
    assert out["verdicts"][0]["verdict"] != "supported"


# ── validation hygiene ────────────────────────────────────────────────────────────

def test_a_missing_verdict_becomes_unclear_not_supported():
    out = G.validate_verdicts(_raw([_v("C01", "supported", [_cmp()])]), CLAIMS, POOL, "1")
    assert [v["claim_id"] for v in out["verdicts"]] == ["C01", "C02", "C03"]
    assert {v["verdict"] for v in out["verdicts"][1:]} == {"unclear"}
    assert out["repairs"]["missing"] == 2


def test_a_hallucinated_candidate_is_dropped_and_cannot_carry_a_verdict():
    out = G.validate_verdicts(_raw([_v("C01", "substantially_overlapped", [_cmp("P99")])]),
                      CLAIMS, POOL, "1")
    assert out["repairs"]["hallucinated_candidate"] == 1
    assert out["verdicts"][0]["verdict"] == "unclear"


def test_unknown_and_duplicate_claim_ids_are_dropped_and_counted():
    out = G.validate_verdicts(_raw([
        _v("C01", "supported", [_cmp(covers=False)]),
        _v("C01", "substantially_overlapped", [_cmp()]),
        _v("C99", "supported", [_cmp(covers=False)]),
    ]), CLAIMS, POOL, "1")
    assert out["repairs"]["duplicate"] == 1
    assert out["repairs"]["unknown_claim_id"] == 1
    assert out["verdicts"][0]["verdict"] == "supported", "first verdict wins"


def test_an_invalid_verdict_becomes_unclear():
    out = G.validate_verdicts(_raw([_v("C01", "probably fine", [_cmp()])]), CLAIMS, POOL, "1")
    assert out["verdicts"][0]["verdict"] == "unclear"
    assert out["repairs"]["invalid_verdict"] == 1


def test_background_only_entries_must_name_a_real_candidate():
    out = G.validate_verdicts(_raw([_v("C01", "supported", [_cmp(covers=False)])],
                           background=[{"candidate_id": "P02", "why_not_comparable": "x"},
                                       {"candidate_id": "P99", "why_not_comparable": "y"}]),
                      CLAIMS, POOL, "1")
    assert [b["candidate_id"] for b in out["background_only"]] == ["P02"]


# ── support arithmetic ────────────────────────────────────────────────────────────

def test_unclear_is_excluded_from_both_numerator_and_denominator():
    """It is a statement about our pool, not about the paper."""
    verdicts = G.validate_verdicts(_raw([
        _v("C01", "supported", [_cmp(covers=False)]),
        _v("C02", "substantially_overlapped", [_cmp()]),
        _v("C03", "unclear", []),
    ]), CLAIMS, POOL, "1")
    s = G.support(CLAIMS, verdicts)
    assert s["n_decided"] == 2
    assert s["novelty_support"] == pytest.approx(0.5)
    assert s["n_unclear"] == 1 and s["unclear_rate"] == pytest.approx(1 / 3)


def test_a_partially_overlapping_claim_counts_half():
    verdicts = G.validate_verdicts(_raw([
        _v("C01", "supported", [_cmp(covers=False)]),
        _v("C02", "partially_overlapping", [_cmp()], residual_novelty="online"),
        _v("C03", "substantially_overlapped", [_cmp()]),
    ]), CLAIMS, POOL, "1")
    s = G.support(CLAIMS, verdicts)
    assert s["novelty_support"] == pytest.approx((1 + 0.5) / 3)
    assert s["overlap_rate"] == pytest.approx(1 / 3)


def test_a_paper_with_nothing_decided_has_no_support_value_and_is_not_assessable():
    """The degenerate case the first version scored 1.0."""
    verdicts = G.validate_verdicts(_raw([]), CLAIMS, POOL, "1")
    s = G.support(CLAIMS, verdicts)
    assert s["novelty_support"] is None
    assert s["assessable"] is False
    assert s["n_unclear"] == 3


def test_a_paper_with_no_claims_yields_no_support():
    assert G.support({"n_claims": 0, "claims": []},
                     {"verdicts": []})["novelty_support"] is None


# ── publication-date filter ───────────────────────────────────────────────────────

def test_work_published_after_the_target_cannot_anticipate_it(monkeypatch):
    monkeypatch.setattr(EV, "retrieved_neighbours", lambda stem: [])
    monkeypatch.setattr(EV, "cited_references", lambda paper: [
        {"arxiv_id": "old", "title": "Old", "abstract": "", "source": "cited",
         "published": "2024-01-01"},
        {"arxiv_id": "new", "title": "New", "abstract": "", "source": "cited",
         "published": "2026-03-01"},
    ])

    class P:
        stem = "1"
    pool = EV.build_pool(P())
    assert [c["arxiv_id"] for c in pool["candidates"]] == ["old"]
    assert pool["n_excluded_later"] == 1
    assert pool["excluded_later"][0]["title"] == "New"


def test_an_undated_candidate_is_kept_rather_than_silently_dropped(monkeypatch):
    """Excluding on missing metadata would lose old work whose date failed to resolve."""
    monkeypatch.setattr(EV, "retrieved_neighbours", lambda stem: [])
    monkeypatch.setattr(EV, "cited_references", lambda paper: [
        {"arxiv_id": "x", "title": "X", "abstract": "", "source": "cited", "published": ""}])

    class P:
        stem = "1"
    pool = EV.build_pool(P())
    assert pool["n_kept"] == 1 and pool["n_undated"] == 1


# ── baseline priority ─────────────────────────────────────────────────────────────

def test_baselines_the_paper_runs_against_lead_the_pool(monkeypatch):
    """Their setting is matched by construction — the hardest gate criterion to establish."""
    monkeypatch.setattr(EV, "retrieved_neighbours", lambda stem: [
        {"arxiv_id": f"r{i}", "title": f"Retrieved {i}", "abstract": "", "source": "retrieved",
         "published": "2024-01-01"} for i in range(3)])
    monkeypatch.setattr(EV, "cited_references", lambda paper: [
        {"arxiv_id": "b", "title": "MovieDreamer: long video generation", "abstract": "",
         "source": "cited", "published": "2024-01-01"}] + [
        {"arxiv_id": f"c{i}", "title": f"Cited {i}", "abstract": "", "source": "cited",
         "published": "2024-01-01"} for i in range(5)])

    class P:
        stem = "1"
    pool = EV.build_pool(P(), baseline_keys=["moviedreamer"], max_candidates=4)
    assert pool["candidates"][0]["arxiv_id"] == "b"
    assert pool["candidates"][0]["is_baseline"] is True
    assert pool["n_baselines"] == 1
    # Retrieval still outranks ordinary citations for the remaining slots.
    assert [c["source"] for c in pool["candidates"][1:]] == ["retrieved"] * 3


def test_a_baseline_cited_by_an_acronym_its_title_spells_out_is_matched():
    """The real failure mode: this corpus cites LCT and IC-LoRA, and neither string appears
    in the title of the work it names. Literal matching found 0 of 4 baselines."""
    candidates = [
        {"title": "Long Context Tuning for Video Generation", "abstract": ""},
        {"title": "In-Context LoRA for Diffusion Transformers", "abstract": ""},
        {"title": "LLaMA: Open and Efficient Foundation Language Models", "abstract": ""},
        {"title": "VideoTetris: Towards Compositional Text-to-Video Generation",
         "abstract": ""},
    ]
    assert EV.mark_baselines(candidates, ["LCT", "IC-LoRA"]) == 2
    assert [c["is_baseline"] for c in candidates] == [True, True, False, False]


def test_a_leading_stopword_still_contributes_its_initial():
    """'In-Context LoRA' is IC-LoRA, not C-LoRA."""
    assert "iclora" in EV.title_acronyms("In-Context LoRA for Diffusion Transformers")


def test_acronym_matching_does_not_fire_on_an_unrelated_title():
    candidates = [{"title": "Scalable Extraction of Training Data", "abstract": ""}]
    assert EV.mark_baselines(candidates, ["LCT", "SGD"]) == 0


def test_a_short_key_is_word_bounded_not_substring_matched():
    candidates = [{"title": "Collecting data at scale", "abstract": ""}]
    assert EV.mark_baselines(candidates, ["LCT"]) == 0


def test_baseline_keys_include_both_the_system_name_and_the_author_year():
    keys = ST.baseline_keys({"baselines": [
        {"name": "MovieDreamer", "citation": "(Zhao et al., 2024)", "role": "compared_against"},
        {"name": "Ours-ablation", "citation": "", "role": "ablation_of_ours"},
    ]})
    assert "moviedreamer" in keys
    assert "zhao 2024" in keys
    assert not any("ablation" in k for k in keys), "ablations are not prior work"


def test_a_baseline_that_cannot_be_located_costs_only_its_priority_slot(monkeypatch):
    monkeypatch.setattr(EV, "retrieved_neighbours", lambda stem: [])
    monkeypatch.setattr(EV, "cited_references", lambda paper: [
        {"arxiv_id": "c", "title": "Unrelated", "abstract": "", "source": "cited",
         "published": "2024-01-01"}])

    class P:
        stem = "1"
    pool = EV.build_pool(P(), baseline_keys=["nowhere-to-be-found"])
    assert pool["n_kept"] == 1 and pool["n_baselines"] == 0
    assert pool["n_baselines_sought"] == 1


# ── the matrix ────────────────────────────────────────────────────────────────────

def _payload():
    verdicts = G.validate_verdicts(_raw([
        _v("C01", "substantially_overlapped", [_cmp()]),
        _v("C02", "supported", [_cmp("P02", covers=False)]),
        _v("C03", "unclear", []),
    ], background=[{"candidate_id": "P02", "why_not_comparable": "different task"}]),
        CLAIMS, POOL, "1")
    return {"stem": "1", "title": "A paper", "setting": {"task": "t", "datasets": ["D"],
            "primary_metric": "F1", "compared_against": ["MovieDreamer"]},
            "pool": {"n_kept": 2, "n_total": 2, "cutoff": "2025-10-08", "n_baselines": 1,
                     "n_baselines_found": 1, "n_baselines_sought": 1},
            "candidates": POOL["candidates"], "excluded_later": [],
            "claims": CLAIMS, "verdicts": verdicts, "support": G.support(CLAIMS, verdicts)}


def test_the_matrix_quotes_both_sides_of_every_verdict():
    out = MX.render_paper(_payload())
    assert "q1" in out, "the claim's own words"
    assert "> q" in out, "the candidate's quoted content"
    assert "task ✓ · data ✓ · metric ✓" in out, "the three gate criteria, per candidate"
    for tag in ("supported", "substantially overlapped", "unclear"):
        assert tag in out


def test_the_matrix_explains_an_unclear_verdict_rather_than_leaving_it_bare():
    out = MX.render_paper(_payload())
    assert "why the verdict is `unclear` rather than `supported`" in out


def test_the_matrix_separates_background_context_from_evidence():
    out = MX.render_paper(_payload())
    assert "Background context" in out and "different task" in out


def test_the_matrix_is_deterministic():
    payload = _payload()
    assert MX.render_paper(payload) == MX.render_paper(payload)


# ── the originality check ─────────────────────────────────────────────────────────

def test_over_and_under_credited_papers_are_named():
    scores = {"a": {"originality": 9}, "b": {"originality": 3}, "c": {"originality": 6}}
    support = {"a": 0.1, "b": 1.0, "c": 0.5}
    result = C.check_arm("x", scores, support, ["a", "b", "c"], n_boot=50)
    assert result["overcredit_papers"] == ["a"]
    assert result["undercredit_papers"] == ["b"]
    assert result["n"] == 3


def test_an_unassessable_paper_is_excluded_and_counted():
    """No evidence means nothing for a score to agree with — not agreement."""
    scores = {"a": {"originality": 9}, "b": {"originality": 3}}
    support = {"a": 0.1, "b": None}
    result = C.check_arm("x", scores, support, ["a", "b"], n_boot=50)
    assert result["n"] == 1
    assert result["n_unassessable"] == 1


def test_the_human_gap_needs_enough_shared_papers_to_mean_anything():
    scores = {"a": {"originality": 9}}
    assert C.gap_vs_human(scores, scores, {"a": 0.5}, ["a"]) is None
