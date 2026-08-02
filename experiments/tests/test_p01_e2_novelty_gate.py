"""The novelty gate: verdict validation, support arithmetic, and the originality check."""
from __future__ import annotations

import pytest

from experiments.p01_e2_novelty_gate import check as C
from experiments.p01_e2_novelty_gate import evidence as EV
from experiments.p01_e2_novelty_gate import gate as G

CLAIMS = {
    "stem": "1",
    "n_claims": 3,
    "claims": [
        {"claim_id": "C01", "claim": "first router for X", "setting": "vision"},
        {"claim_id": "C02", "claim": "better than Y", "setting": "vision"},
        {"claim_id": "C03", "claim": "new bound", "setting": "theory"},
    ],
}
POOL = {"candidates": [{"candidate_id": "P01", "arxiv_id": "1", "title": "T", "abstract": "A",
                        "source": "cited"},
                       {"candidate_id": "P02", "arxiv_id": "2", "title": "U", "abstract": "B",
                        "source": "retrieved"}]}


def _raw(verdicts, adequacy="adequate"):
    return {"verdicts": verdicts, "pool_adequacy": adequacy}


# ── verdict validation ────────────────────────────────────────────────────────────

def test_every_claim_gets_a_verdict_even_when_the_judge_skips_one():
    out = G._validate(_raw([{"claim_id": "C01", "verdict": "novel", "matched_ids": []}]),
                      CLAIMS, POOL, "1")
    assert [v["claim_id"] for v in out["verdicts"]] == ["C01", "C02", "C03"]
    assert out["repairs"]["missing"] == 2
    assert {v["verdict"] for v in out["verdicts"][1:]} == {"unjudged"}


def test_an_unjudged_claim_is_excluded_from_the_denominator():
    """It is neither evidence for novelty nor against it."""
    verdicts = G._validate(_raw([{"claim_id": "C01", "verdict": "novel", "matched_ids": []}]),
                           CLAIMS, POOL, "1")
    support = G.support(CLAIMS, verdicts)
    assert support["n_judged"] == 1
    assert support["novelty_support"] == 1.0


def test_a_verdict_naming_a_candidate_that_does_not_exist_is_not_evidence():
    """A hallucinated citation must not be allowed to count against the paper."""
    out = G._validate(_raw([{"claim_id": "C01", "verdict": "anticipated",
                             "matched_ids": ["P99"]}]), CLAIMS, POOL, "1")
    assert out["verdicts"][0]["verdict"] == "novel"
    assert out["repairs"]["hallucinated_candidate"] >= 1


def test_an_anticipated_verdict_with_nothing_to_point_at_is_downgraded():
    out = G._validate(_raw([{"claim_id": "C01", "verdict": "anticipated",
                             "matched_ids": []}]), CLAIMS, POOL, "1")
    assert out["verdicts"][0]["verdict"] == "novel"


def test_a_real_candidate_id_survives():
    out = G._validate(_raw([{"claim_id": "C01", "verdict": "anticipated",
                             "matched_ids": ["P02"], "evidence": "x"}]), CLAIMS, POOL, "1")
    assert out["verdicts"][0]["verdict"] == "anticipated"
    assert out["verdicts"][0]["matched_ids"] == ["P02"]
    assert out["repairs"]["hallucinated_candidate"] == 0


def test_unknown_and_duplicate_claim_ids_are_dropped_and_counted():
    out = G._validate(_raw([
        {"claim_id": "C01", "verdict": "novel", "matched_ids": []},
        {"claim_id": "C01", "verdict": "anticipated", "matched_ids": ["P01"]},
        {"claim_id": "C99", "verdict": "novel", "matched_ids": []},
    ]), CLAIMS, POOL, "1")
    assert out["repairs"]["duplicate"] == 1
    assert out["repairs"]["unknown_claim_id"] == 1
    assert out["verdicts"][0]["verdict"] == "novel", "first verdict wins"


def test_an_invalid_verdict_falls_back_in_the_papers_favour():
    out = G._validate(_raw([{"claim_id": "C01", "verdict": "probably fine",
                             "matched_ids": []}]), CLAIMS, POOL, "1")
    assert out["verdicts"][0]["verdict"] == "novel"
    assert out["repairs"]["invalid_verdict"] == 1


# ── support ───────────────────────────────────────────────────────────────────────

def test_a_narrowed_claim_counts_half():
    verdicts = G._validate(_raw([
        {"claim_id": "C01", "verdict": "novel", "matched_ids": []},
        {"claim_id": "C02", "verdict": "narrowed", "matched_ids": ["P01"]},
        {"claim_id": "C03", "verdict": "anticipated", "matched_ids": ["P01"]},
    ]), CLAIMS, POOL, "1")
    support = G.support(CLAIMS, verdicts)
    assert support["novelty_support"] == pytest.approx((1 + 0.5) / 3)
    assert support["anticipated_rate"] == pytest.approx(1 / 3)


def test_a_paper_with_no_claims_yields_no_support_rather_than_zero():
    empty = {"stem": "1", "n_claims": 0, "claims": []}
    verdicts = G.adjudicate.__wrapped__ if False else {"verdicts": []}
    assert G.support(empty, verdicts)["novelty_support"] is None


# ── candidate pool ────────────────────────────────────────────────────────────────

def test_retrieved_work_outranks_cited_work_when_the_cap_bites(monkeypatch):
    """Retrieval is the only source that can surface an overlap the authors missed."""
    monkeypatch.setattr(EV, "retrieved_neighbours", lambda stem: [
        {"arxiv_id": f"r{i}", "title": f"R{i}", "abstract": "", "source": "retrieved"}
        for i in range(3)])
    monkeypatch.setattr(EV, "cited_references", lambda paper: [
        {"arxiv_id": f"c{i}", "title": f"C{i}", "abstract": "", "source": "cited"}
        for i in range(10)])

    class FakePaper:
        stem = "1"
    pool = EV.build_pool(FakePaper(), max_candidates=5)
    assert [c["source"] for c in pool["candidates"][:3]] == ["retrieved"] * 3
    assert pool["truncated"] and pool["n_kept"] == 5 and pool["n_total"] == 13


def test_a_work_cited_and_retrieved_is_listed_once(monkeypatch):
    monkeypatch.setattr(EV, "retrieved_neighbours", lambda stem: [
        {"arxiv_id": "x", "title": "X", "abstract": "", "source": "retrieved"}])
    monkeypatch.setattr(EV, "cited_references", lambda paper: [
        {"arxiv_id": "x", "title": "X", "abstract": "", "source": "cited"}])

    class FakePaper:
        stem = "1"
    pool = EV.build_pool(FakePaper())
    assert pool["n_kept"] == 1 and pool["candidates"][0]["source"] == "retrieved"


def test_candidate_ids_are_assigned_by_us_and_are_sequential(monkeypatch):
    monkeypatch.setattr(EV, "retrieved_neighbours", lambda stem: [])
    monkeypatch.setattr(EV, "cited_references", lambda paper: [
        {"arxiv_id": str(i), "title": f"T{i}", "abstract": "", "source": "cited"}
        for i in range(3)])

    class FakePaper:
        stem = "1"
    pool = EV.build_pool(FakePaper())
    assert [c["candidate_id"] for c in pool["candidates"]] == ["P01", "P02", "P03"]
    assert EV.candidate_ids(pool) == {"P01", "P02", "P03"}


def test_an_empty_pool_says_so_rather_than_rendering_nothing():
    assert "no candidate prior work" in EV.format_candidates({"candidates": []})


# ── the originality check ─────────────────────────────────────────────────────────

def test_over_and_under_credited_papers_are_named():
    scores = {"a": {"originality": 9}, "b": {"originality": 3}, "c": {"originality": 6}}
    support = {"a": 0.1, "b": 1.0, "c": 0.5}
    result = C.check_arm("x", scores, support, ["a", "b", "c"], n_boot=50)
    assert result["overcredit_papers"] == ["a"]
    assert result["undercredit_papers"] == ["b"]
    assert result["n"] == 3


def test_a_paper_missing_either_side_is_dropped_not_defaulted():
    scores = {"a": {"originality": 9}, "b": {}}
    support = {"a": 0.1, "b": 0.5, "c": 0.9}
    result = C.check_arm("x", scores, support, ["a", "b", "c"], n_boot=50)
    assert result["n"] == 1


def test_the_human_gap_needs_enough_shared_papers_to_mean_anything():
    scores = {"a": {"originality": 9}}
    assert C.gap_vs_human(scores, scores, {"a": 0.5}, ["a"]) is None
