"""The executable half of ``bench/``, tested offline: no network, no API key, no model.

Every test here is about a failure that produces *numbers* rather than an exception. A miner
that drops half its output, a citation probe that fires on the wrong region, an admissibility
rule that lets an unresolved name into the denominator — none of them raise, and all of them
move the headline metric in the flattering direction.
"""
from __future__ import annotations

import json

import pytest

from novelty_rag.bench import FROZEN, citations, firewall, goldset, label, metrics, mine, temporal
from novelty_rag.core.corpus import Paper, parse_reviewers


# ── fixtures ──────────────────────────────────────────────────────────────────────

def _paper(**overrides) -> Paper:
    official = overrides.pop("official_values", [
        {},
        {"review_id": "r1", "summary": "A method.", "strengths": "Clear.",
         "weaknesses": "The idea is not new; FineFilter already does this.",
         "questions": "", "rating": 2.0, "confidence": 4.0,
         "soundness": 2.0, "presentation": 3.0, "contribution": 2.0},
        {"review_id": "r2", "summary": "A method.", "strengths": "Nice results.",
         "weaknesses": "Experiments are thin.", "questions": "", "rating": 6.0,
         "confidence": 3.0, "soundness": 3.0, "presentation": 3.0, "contribution": 3.0},
    ])
    defaults = dict(
        stem="999", paper_id="abc123", title="A Paper", decision="Reject",
        accepted=False, average_rating=4.0, markdown_path=None,
        reviewers=parse_reviewers(official),
    )
    defaults.update(overrides)
    return Paper(**defaults)


PAPER_MD = """# Retrieval With Filters

## Abstract
We propose a filtering method.

## Introduction
Prior work such as SCMRAG explored related directions.

## Method
Our filter is new.

## References

Alice Author. FineFilter: a filtering approach. NeurIPS, 2024.

Bob Builder. Another Paper Entirely. ICML, 2023. arXiv:2301.00001

Carol Coder. A Third Work With A Long Distinctive Title. ICLR, 2023.

Dan Dev. Fourth Reference Here. NeurIPS, 2022.

Eve Eng. Fifth Reference Text. ICML, 2022.

Frank F. Sixth Reference Text. ICLR, 2022.

Grace G. Seventh Reference Text. NeurIPS, 2021.

Heidi H. Eighth Reference Text. ICML, 2021.
"""


# ── mine.normalize — the trust boundary ───────────────────────────────────────────

def test_ids_are_assigned_by_us_not_by_the_model():
    """A model that mints ids produces duplicates and dangling cross-references."""
    paper = _paper()
    out = mine.normalize({
        "arguments": [
            {"review_id": "r1", "polarity": "objection", "concern_type": "similar_to_existing",
             "quote": "The idea is not new", "explanation": "x",
             "referents": [{"raw_name": "FineFilter", "referent_type": "prior_paper"}]},
            {"review_id": "r2", "polarity": "neutral_mention", "concern_type": "lack_of_novelty",
             "quote": "Experiments are thin", "explanation": "y", "referents": []},
        ],
        "summary": "s",
    }, paper)
    assert [a["argument_id"] for a in out["arguments"]] == ["A01", "A02"]
    assert [t["target_id"] for t in out["targets"]] == ["G01"]
    assert out["arguments"][0]["target_ids"] == ["G01"]


def test_an_argument_attributed_to_a_nonexistent_reviewer_is_dropped_and_counted():
    out = mine.normalize({
        "arguments": [{"review_id": "ghost", "polarity": "objection",
                       "concern_type": "lack_of_novelty", "quote": "q", "explanation": "",
                       "referents": []}],
        "summary": "",
    }, _paper())
    assert out["arguments"] == []
    assert out["validation"]["dropped"]["bad_review_id"] == 1


def test_a_paraphrased_quote_is_kept_but_marked_unverified():
    """The oracle is what reviewers said. A paraphrase is what the miner said."""
    out = mine.normalize({
        "arguments": [
            {"review_id": "r1", "polarity": "objection", "concern_type": "similar_to_existing",
             "quote": "The idea is not new; FineFilter already does this.",
             "explanation": "", "referents": []},
            {"review_id": "r1", "polarity": "objection", "concern_type": "lack_of_novelty",
             "quote": "the authors have invented nothing whatsoever",
             "explanation": "", "referents": []},
        ],
        "summary": "",
    }, _paper())
    assert [a["quote_verified"] for a in out["arguments"]] == [True, False]
    assert out["validation"]["quote_verified_rate"] == pytest.approx(0.5)


def test_one_work_named_by_two_reviewers_is_one_target():
    """Otherwise a popular objection counts twice in the recall denominator."""
    out = mine.normalize({
        "arguments": [
            {"review_id": "r1", "polarity": "objection", "concern_type": "similar_to_existing",
             "quote": "not new", "explanation": "",
             "referents": [{"raw_name": "FineFilter", "referent_type": "prior_paper"}]},
            {"review_id": "r2", "polarity": "objection", "concern_type": "similar_to_existing",
             "quote": "thin", "explanation": "",
             "referents": [{"raw_name": "fine filter", "referent_type": "prior_paper"}]},
        ],
        "summary": "",
    }, _paper())
    assert len(out["targets"]) == 1
    assert out["targets"][0]["source_arguments"] == ["A01", "A02"]


def test_the_role_is_derived_from_the_type_never_read_from_the_model():
    """A benchmark named in a novelty argument is not a retrieval target."""
    out = mine.normalize({
        "arguments": [{"review_id": "r1", "polarity": "objection",
                       "concern_type": "similar_to_existing", "quote": "not new",
                       "explanation": "", "referents": [
                           {"raw_name": "ListNet", "referent_type": "prior_paper"},
                           {"raw_name": "BEIR", "referent_type": "dataset_or_benchmark"},
                           {"raw_name": "meta-learning", "referent_type": "research_area"},
                       ]}],
        "summary": "",
    }, _paper())
    assert [t["role"] for t in out["targets"]] == [
        "retrieval_target", "comparability_input", "context_only",
    ]


def test_an_invented_referent_type_degrades_rather_than_crashing():
    out = mine.normalize({
        "arguments": [{"review_id": "r1", "polarity": "objection",
                       "concern_type": "lack_of_novelty", "quote": "not new",
                       "explanation": "", "referents": [
                           {"raw_name": "Thing", "referent_type": "a_seventh_kind"}]}],
        "summary": "",
    }, _paper())
    assert out["targets"][0]["role"] == "context_only"
    assert out["validation"]["dropped"]["invented_referent_type"] == 1


# ── label ─────────────────────────────────────────────────────────────────────────

def test_only_verified_arguments_stratify_a_paper():
    """Otherwise miner error decides which cell of the benchmark a paper lands in."""
    paper = _paper()
    mined = {"arguments": [{"review_id": "r1", "polarity": "objection",
                            "quote": "q", "quote_verified": False}]}
    assert label.label_paper(paper, mined)["stratum"] == "CTRL_REJECT"


def test_an_accepted_paper_with_an_objection_is_overruled_not_decisive():
    """The most informative cell in the corpus: the committee heard it and accepted anyway."""
    paper = _paper(accepted=True, decision="Accept (Poster)")
    mined = {"arguments": [{"review_id": "r1", "polarity": "objection",
                            "quote": "q", "quote_verified": True}]}
    out = label.label_paper(paper, mined)
    assert out["decisiveness"]["tier"] == "overruled"
    assert out["stratum"] == "NEG_OVERRULED"


def test_decisiveness_uses_the_within_paper_rating_contrast():
    """r1 objected and rated 2.0; r2 did not and rated 6.0 — a two-step gap."""
    mined = {"arguments": [{"review_id": "r1", "polarity": "objection",
                            "quote": "q", "quote_verified": True}]}
    out = label.label_paper(_paper(), mined)
    assert out["decisiveness"]["gap"] == pytest.approx(-4.0)
    assert out["decisiveness"]["tier"] == "decisive"
    assert out["stratum"] == "NEG_DECISIVE"


def test_consensus_counts_the_whole_committee_not_just_those_who_spoke():
    assert label.consensus_tier(2, 6) == "plural"
    assert label.consensus_tier(4, 6) == "majority"
    assert label.consensus_tier(1, 6) == "solo"
    assert label.consensus_tier(0, 6) == "none"


def test_the_split_is_stable_as_the_corpus_grows():
    """Hashed, not stored: adding papers must not reshuffle a set the loop trains against."""
    first = {s: label.split_for(s) for s in ("505", "532", "546", "558", "585")}
    assert first == {s: label.split_for(s) for s in first}
    assert set(first.values()) <= {"dev", "test"}


# ── citations — the three-way split ───────────────────────────────────────────────

@pytest.fixture(scope="module")
def parts():
    return citations.paper_parts(PAPER_MD)


def test_the_bibliography_is_separated_from_the_body(parts):
    assert "FineFilter" in parts["references_text"]
    assert "FineFilter" not in parts["body"]
    assert parts["reference_arxiv_ids"] == ["2301.00001"]
    assert citations.reference_quality(parts) == "good"


def test_a_work_the_paper_discusses_is_named_in_body_and_therefore_void(parts):
    """Paper 505's case: retrieval cannot be scored when the answer is in the input."""
    status, evidence = citations.classify(
        {"raw_name": "SCMRAG"}, {"title": "", "arxiv_id": ""}, parts)
    assert status == "named_in_body"
    assert evidence["probes"][0]["region"] == "body"


def test_a_work_only_in_the_bibliography_is_cited_only(parts):
    status, _ = citations.classify(
        {"raw_name": "FineFilter"}, {"title": "", "arxiv_id": ""}, parts)
    assert status == "cited_only"


def test_a_work_nowhere_in_the_paper_is_absent(parts):
    status, _ = citations.classify(
        {"raw_name": "LoZO"}, {"title": "Low-rank Zeroth-Order Optimization", "arxiv_id": ""},
        parts)
    assert status == "absent"


def test_a_paper_with_no_parseable_bibliography_yields_unknown_not_absent():
    """A mangled reference section must not inflate the stratum the headline is computed over."""
    bare = citations.paper_parts("# Title\n\n## Introduction\n\nNo references here.\n")
    assert citations.reference_quality(bare) == "absent"
    status, _ = citations.classify(
        {"raw_name": "LoZO"}, {"title": "Something Else Entirely Here"}, bare)
    assert status == "unknown"


def test_a_short_name_is_never_probed_by_name(parts):
    """'SAM' would fire on hundreds of spans, and a false named_in_body deletes a gold."""
    status, _ = citations.classify({"raw_name": "AI"}, {"title": "", "arxiv_id": ""}, parts)
    assert status == "absent"


def test_an_arxiv_id_in_the_bibliography_is_matched(parts):
    status, evidence = citations.classify(
        {"raw_name": "zzz"}, {"title": "", "arxiv_id": "2301.00001"}, parts)
    assert status == "cited_only"
    assert evidence["probes"][-1]["matched_by"] == "arxiv_id"


# ── temporal ──────────────────────────────────────────────────────────────────────

def test_work_published_after_the_submission_is_concurrent_not_eligible():
    cutoff = temporal.resolve_for_paper(reference_arxiv_ids=["2301.00001"] * 10)
    assert cutoff.enforced
    later, _ = temporal.classify({"arxiv_id": "2604.09999"}, cutoff)
    earlier, _ = temporal.classify({"arxiv_id": "2301.00001"}, cutoff)
    assert (later, earlier) == ("concurrent", "eligible")


def test_a_work_with_no_date_is_unknown_never_guessed():
    cutoff = temporal.resolve_for_paper(reference_arxiv_ids=["2301.00001"] * 10)
    status, evidence = temporal.classify({"arxiv_id": "", "published": ""}, cutoff)
    assert status == "unknown"
    assert evidence["probe"] == "no_date"


# ── goldset admissibility ─────────────────────────────────────────────────────────

def _target(**over) -> dict:
    base = {
        "target_id": "G01", "raw_name": "LoZO", "referent_type": "prior_paper",
        "role": "retrieval_target", "composition_group": None, "arxiv_id_hint": "",
        "resolution": {"status": "resolved", "canonical_key": "arxiv:2401.00001",
                       "arxiv_id": "2401.00001", "title": "Low-rank Zeroth-Order",
                       "published": "2024-01-01", "reason": "", "method": "title_search",
                       "confidence": "high"},
        "citation_status": "absent", "citation_evidence": {}, "temporal": "eligible",
        "source_arguments": ["A01"],
    }
    base.update(over)
    return base


def _record(**over) -> dict:
    base = {
        "stem": "999", "paper_id": "p", "title": "A Paper", "decision": "Reject",
        "accepted": False, "average_rating": 4.0, "n_reviewers": 2, "n_objecting": 1,
        "n_praising": 0, "stratum": "NEG_DECISIVE", "consensus_tier": "solo",
        "decisiveness": {}, "arguments": [
            {"argument_id": "A01", "review_id": "r1", "reviewer_label": "R1",
             "polarity": "objection", "concern_type": "similar_to_existing",
             "quote": "not new", "quote_verified": True, "quote_offsets": None,
             "explanation": "", "target_ids": ["G01"]},
        ],
        "targets": [_target()], "reference_quality": "good", "revision_flags": [],
        "matched_control": None, "split": "dev", "slice": "corpus", "has_markdown": True,
    }
    base.update(over)
    base["admissibility"] = goldset.admissibility(base)
    return base


@pytest.mark.parametrize("field,value,reason_prefix", [
    ("role", "comparability_input", "not_a_paper"),
    ("temporal", "concurrent", "temporal"),
    ("citation_status", "named_in_body", "citation"),
])
def test_each_admissibility_condition_excludes_and_says_why(field, value, reason_prefix):
    """Each of these excluded silently would flatter the retriever."""
    record = _record(targets=[_target(**{field: value})])
    assert not record["admissibility"]["admitted"]
    assert any(k.startswith(reason_prefix)
               for k in record["admissibility"]["excluded_targets"])


def test_an_unresolved_name_never_enters_the_denominator():
    record = _record(targets=[_target(resolution={"status": "unresolved",
                                                  "reason": "no_search_hit",
                                                  "canonical_key": "", "arxiv_id": "",
                                                  "title": ""})])
    assert not record["admissibility"]["admitted"]
    assert record["admissibility"]["drop_reason"] == "unresolved:no_search_hit"


def test_a_paper_with_one_genuine_scoop_is_admitted():
    record = _record()
    assert record["admissibility"] == {
        "admitted": True, "n_retrieval_targets": 1, "n_scoop_targets": 1,
        "excluded_targets": {}, "drop_reason": "",
    }


def test_cited_only_counts_for_retrieval_but_not_for_the_headline():
    record = _record(targets=[_target(citation_status="cited_only")])
    assert record["admissibility"]["n_retrieval_targets"] == 1
    assert record["admissibility"]["n_scoop_targets"] == 0


def test_the_public_projection_leaks_nothing_but_four_fields(tmp_path):
    """A system that knows a paper has three golds knows to keep digging on that paper."""
    path = goldset.write_public({"999": _record()}, path=tmp_path / "public.json")
    payload = json.loads(path.read_text())
    assert set(payload["papers"][0]) == {"stem", "title", "has_markdown", "split"}
    blob = path.read_text()
    assert "LoZO" not in blob and "NEG_DECISIVE" not in blob and "not new" not in blob


def test_the_audit_records_every_dropped_paper_with_its_reason(tmp_path):
    dropped = _record(stem="998", targets=[_target(temporal="concurrent")])
    path = goldset.write_audit({"999": _record(), "998": dropped}, path=tmp_path / "audit.json")
    payload = json.loads(path.read_text())
    assert payload["n_admitted"] == 1 and payload["n_dropped"] == 1
    assert "998" in payload["dropped"]


# ── firewall ──────────────────────────────────────────────────────────────────────

def test_a_prompt_carrying_a_gold_title_quarantines_the_paper():
    fw = firewall.Firewall({"999": _record()})
    assert fw.inspect("999", "Consider Low-rank Zeroth-Order optimization", where="query")
    assert fw.quarantined == {"999"}
    with pytest.raises(RuntimeError, match="contamination firewall"):
        firewall.assert_clean(fw.report())


def test_a_prompt_carrying_a_reviewer_quote_is_caught():
    record = _record(arguments=[{
        "argument_id": "A01", "review_id": "r1", "reviewer_label": "R1",
        "polarity": "objection", "concern_type": "similar_to_existing",
        "quote": "the contribution is entirely incremental", "quote_verified": True,
        "quote_offsets": None, "explanation": "", "target_ids": ["G01"]}])
    fw = firewall.Firewall({"999": record})
    hits = fw.inspect("999", "A reviewer said the contribution is entirely incremental.")
    assert [h["kind"] for h in hits] == ["reviewer_quote"]


def test_an_ordinary_prompt_passes_and_stays_scoreable():
    fw = firewall.Firewall({"999": _record()})
    assert fw.inspect("999", "Find prior work on retrieval filtering for RAG.") == []
    assert fw.clean("999")
    firewall.assert_clean(fw.report())


def test_needles_ignore_quarantined_targets_so_the_scan_does_not_cry_wolf():
    """A named_in_body gold legitimately appears in the paper the system reads."""
    record = _record(targets=[_target(citation_status="named_in_body")])
    assert firewall.needles_for(record)["gold_title"] == []


# ── metrics ───────────────────────────────────────────────────────────────────────

def _result(keys, edges=()):
    return {
        "ranked": [{"canonical_key": k, "arxiv_id": k.split(":")[-1], "title": "",
                    "channels": ["per_claim"], "rank": i + 1} for i, k in enumerate(keys)],
        "edges": list(edges),
    }


def test_recall_counts_a_hit_by_canonical_key():
    records = {"999": _record()}
    summary = metrics.summarize(records, {"999": _result(["arxiv:2401.00001"])})
    assert summary["recall_absent_at_20"]["value"] == pytest.approx(1.0)
    assert summary["per_paper"][0]["n_scoop_hit"] == 1


def test_a_gold_below_the_cutoff_is_a_miss():
    records = {"999": _record()}
    filler = [f"arxiv:9999.{i:05d}" for i in range(25)]
    summary = metrics.summarize(records, {"999": _result(filler + ["arxiv:2401.00001"])})
    assert summary["recall_absent_at_20"]["value"] == pytest.approx(0.0)
    assert summary["recall_absent_at_40"]["value"] == pytest.approx(1.0)


def test_recall_is_a_macro_mean_so_one_rich_paper_cannot_outvote_the_rest():
    rich = _record(stem="1", targets=[
        _target(target_id=f"G{i:02d}", resolution={
            "status": "resolved", "canonical_key": f"arxiv:2401.{i:05d}",
            "arxiv_id": f"2401.{i:05d}", "title": "", "published": "2024-01-01"})
        for i in range(8)
    ])
    poor = _record(stem="2")
    records = {"1": rich, "2": poor}
    results = {"1": _result([f"arxiv:2401.{i:05d}" for i in range(8)]), "2": _result([])}
    # Micro-averaging would give 8/9 = 0.89; the macro mean is (1.0 + 0.0)/2.
    assert metrics.summarize(records, results)["recall_absent_at_20"]["value"] \
        == pytest.approx(0.5)


def test_edge_precision_only_credits_asserted_anticipation():
    records = {"999": _record()}
    result = _result(["arxiv:2401.00001", "arxiv:9999.00001"], edges=[
        {"claim_id": "C1", "target": "arxiv:2401.00001", "type": "anticipated_by"},
        {"claim_id": "C1", "target": "arxiv:9999.00001", "type": "anticipated_by"},
        {"claim_id": "C1", "target": "arxiv:8888.00001", "type": "partially_overlaps"},
    ])
    summary = metrics.summarize(records, {"999": result})
    assert summary["edge_precision"]["value"] == pytest.approx(0.5)


def test_argument_recall_needs_the_edge_not_just_the_retrieval():
    """Returning the work without saying it anticipates anything is not making the argument."""
    records = {"999": _record()}
    retrieved_only = metrics.argument_recall(records, {"999": _result(["arxiv:2401.00001"])})
    with_edge = metrics.argument_recall(records, {"999": _result(
        ["arxiv:2401.00001"],
        edges=[{"claim_id": "C1", "target": "arxiv:2401.00001", "type": "anticipated_by"}],
    )})
    assert retrieved_only["value"] == pytest.approx(0.0)
    assert with_edge["value"] == pytest.approx(1.0)


def test_channel_contribution_credits_every_channel_that_found_a_hit():
    records = {"999": _record()}
    result = {"ranked": [{"canonical_key": "arxiv:2401.00001", "arxiv_id": "2401.00001",
                          "title": "", "channels": ["hyde", "per_claim"], "rank": 1}],
              "edges": []}
    assert metrics.channel_contribution(records, {"999": result}) == {"hyde": 1, "per_claim": 1}


def test_the_paired_delta_uses_only_papers_present_in_both_runs():
    """A crashed paper must not be able to look like an improvement."""
    records = {"999": _record(), "998": _record(stem="998")}
    good = metrics.summarize(records, {"999": _result(["arxiv:2401.00001"]),
                                       "998": _result(["arxiv:2401.00001"])})
    bad = metrics.summarize(records, {"999": _result([]), "998": _result([])})
    delta = metrics.paired_delta(good, bad)
    assert delta["value"] == pytest.approx(1.0)
    assert delta["n"] == 2


def test_the_headline_metric_is_looked_up_by_name():
    summary = metrics.summarize({"999": _record()}, {"999": _result(["arxiv:2401.00001"])})
    assert summary["headline_metric"] == "recall_absent_at_20"
    assert metrics.headline(summary) is summary["recall_absent_at_20"]


# ── FROZEN ────────────────────────────────────────────────────────────────────────

def test_the_frozen_manifest_matches_what_is_on_disk():
    """A hash drifting silently while a loop runs makes every earlier ledger row incomparable."""
    assert FROZEN.verify() == []


def test_every_executable_bench_module_is_listed_as_frozen():
    """A new scoring rule that nobody pinned is a new scoring rule nobody can detect changing."""
    on_disk = {
        p.name for p in FROZEN.BENCH_DIR.glob("*.py")
        if p.name not in {"FROZEN.py", "run.py"}
    }
    assert on_disk == set(FROZEN.FROZEN_FILES)
