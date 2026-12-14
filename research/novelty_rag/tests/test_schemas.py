"""The gold-set vocabularies: what the model is allowed to decide, and what it is not."""
from __future__ import annotations

import json

from novelty_rag.bench import K_VALUES, HEADLINE_METRIC
from novelty_rag.bench import schemas as SC


def test_every_referent_type_has_exactly_one_role():
    assert set(SC.ROLE_BY_TYPE) == set(SC.REFERENT_TYPES)
    assert set(SC.ROLE_BY_TYPE.values()) <= set(SC.ROLES)


def test_the_role_of_a_referent_is_derived_and_never_taken_from_the_model():
    """A model asked "is this a retrieval target?" answers to please the question.

    Asked "is this a paper, a benchmark, or a research area?" it answers a question about the
    world. So the schema requests a *type* and this table supplies the *role*, which is why the
    role can be trusted at all.
    """
    blob = json.dumps(SC.MINE_TOOL)
    for leaked in ('"role"', "retrieval_target", "comparability_input", "context_only"):
        assert leaked not in blob, f"MINE_TOOL exposes {leaked} to the model"
    assert SC.role_for("prior_paper") == "retrieval_target"


def test_a_named_benchmark_is_a_comparability_input_and_not_a_retrieval_target():
    """Paper 532's reviewer named ListNet, ListMLE and RocketQA alongside BEIR and MTEB.

    Scoring recall over all five would put two items in the denominator that no retriever could
    ever "find", because they are not papers being claimed as prior art.
    """
    assert SC.role_for("prior_paper") == "retrieval_target"
    assert SC.role_for("dataset_or_benchmark") == "comparability_input"
    assert SC.role_for("metric") == "comparability_input"
    assert SC.role_for("model_or_toolkit") == "context_only"


def test_an_invented_referent_type_costs_one_referent_not_the_whole_run():
    """Degrading beats raising: a model inventing a seventh type should not crash a 300-paper
    mining pass. The miner's validator counts the occurrence so it stays visible.
    """
    assert SC.role_for("quantum_widget") == "context_only"


def test_the_model_is_never_asked_to_mint_an_id():
    """Ids are assigned by our code so a cross-reference is checkable.

    A model asked to mint ids produces duplicates, skips numbers, and references ids it never
    defined — and then a validator cannot tell a real reference from a hallucinated one.
    """
    blob = json.dumps(SC.MINE_TOOL)
    for leaked in ("argument_id", "target_id"):
        assert leaked not in blob


def test_the_model_is_never_asked_for_a_stratum_or_for_decisiveness():
    """Both are derived from ratings and the decision, deterministically and for free.

    Asking the model would make the label a function of the prompt rather than of the committee.
    """
    blob = json.dumps(SC.MINE_TOOL)
    for leaked in ("stratum", "decisive", "consensus", "NEG_", "CTRL_"):
        assert leaked not in blob


def test_the_mining_schema_tells_the_model_an_empty_answer_is_valid():
    """Most papers are never faulted on novelty. A schema that implies otherwise invents
    arguments, and the invented ones land in the control group — destroying the only cell that
    can measure false positives.
    """
    description = SC.MINE_TOOL["function"]["parameters"]["properties"]["arguments"]["description"]
    assert "empty list is a valid" in description.lower()


def test_an_arxiv_id_from_the_model_is_named_a_hint():
    """An unverified LLM-supplied id is worse than no id: it points recall confidently at the
    wrong paper and the miss is invisible. The field name says so.
    """
    referent = (SC.MINE_TOOL["function"]["parameters"]["properties"]["arguments"]["items"]
                ["properties"]["referents"]["items"]["properties"])
    assert "arxiv_id_hint" in referent
    assert "arxiv_id" not in referent
    assert "guess" in referent["arxiv_id_hint"]["description"].lower()


def test_a_composition_claim_can_group_its_components():
    """"This is just X plus Y" is the reviewer's actual argument, so it is scored conjunctively.
    Partial credit would misrepresent the claim.
    """
    referent = (SC.MINE_TOOL["function"]["parameters"]["properties"]["arguments"]["items"]
                ["properties"]["referents"]["items"]["properties"])
    assert "composition_group" in referent
    assert "incremental_composition" in SC.CONCERN_TYPES


def test_a_retrieval_target_must_clear_all_four_conditions():
    """Each condition excluded silently would bias the metric in the flattering direction."""
    base = dict(
        target_id="G01", raw_name="SIM-RAG", referent_type="prior_paper",
        role="retrieval_target",
        resolution=SC.Resolution(status="resolved", canonical_key="arxiv:2505.01234"),
        citation_status="absent", temporal="eligible",
    )
    assert SC.GoldTarget(**base).is_retrieval_target
    assert not SC.GoldTarget(**{**base, "role": "comparability_input"}).is_retrieval_target
    assert not SC.GoldTarget(**{**base, "resolution": SC.Resolution()}).is_retrieval_target
    assert not SC.GoldTarget(**{**base, "temporal": "concurrent"}).is_retrieval_target
    assert not SC.GoldTarget(**{**base, "citation_status": "named_in_body"}).is_retrieval_target
    assert not SC.GoldTarget(**{**base, "citation_status": "unknown"}).is_retrieval_target


def test_a_gold_the_paper_discusses_by_name_is_quarantined_from_retrieval_entirely():
    """Paper 505's markdown mentions FineFilter ten times, in an appendix added in response to
    the reviewer who demanded it. Retrieval there is void: the answer is in the input.
    """
    target = SC.GoldTarget(
        target_id="G01", raw_name="FineFilter", referent_type="prior_paper",
        role="retrieval_target",
        resolution=SC.Resolution(status="resolved", canonical_key="arxiv:2502.11811"),
        citation_status="named_in_body", temporal="eligible",
    )
    assert not target.is_retrieval_target
    assert not target.is_scoop_candidate


def test_only_an_uncited_gold_counts_as_a_scoop():
    """Recall on cited golds measures bibliography parsing, which is deterministic and already
    solved. Pooling the two would make the headline improvable without improving retrieval.
    """
    base = dict(
        target_id="G01", raw_name="X", referent_type="prior_paper", role="retrieval_target",
        resolution=SC.Resolution(status="resolved", canonical_key="arxiv:1"),
        temporal="eligible",
    )
    assert SC.GoldTarget(**{**base, "citation_status": "absent"}).is_scoop_candidate
    cited = SC.GoldTarget(**{**base, "citation_status": "cited_only"})
    assert cited.is_retrieval_target and not cited.is_scoop_candidate


def test_an_unverifiable_quote_never_becomes_an_oracle():
    """The oracle is *what reviewers said*. A paraphrase is the miner's words, not theirs — kept
    and reported as a quality signal, but excluded from the label set.
    """
    verified = SC.GoldArgument(
        argument_id="A01", review_id="AAA", reviewer_label="R1", polarity="objection",
        concern_type="similar_to_existing", quote="really said this", quote_verified=True,
        quote_offsets=(0, 15), explanation="",
    )
    paraphrased = SC.GoldArgument(**{**verified.__dict__, "argument_id": "A02",
                                    "quote_verified": False, "quote_offsets": None})
    record = _record(arguments=(verified, paraphrased))
    assert len(record.arguments) == 2
    assert record.verified_arguments() == (verified,)


def test_an_accepted_paper_with_a_novelty_objection_is_neither_a_negative_control_nor_ignored():
    """``NEG_OVERRULED`` is the most informative cell: the committee heard the objection and
    accepted anyway. Pooling it with ``NEG_DECISIVE`` would hide that a system flagging overlap
    there agrees with a reviewer who lost the argument.
    """
    assert "NEG_OVERRULED" in SC.NEGATIVE_STRATA
    assert "NEG_OVERRULED" not in SC.CONTROL_STRATA
    assert _record(stratum="NEG_OVERRULED").is_negative
    assert not _record(stratum="NEG_OVERRULED").is_control


def test_every_stratum_is_either_negative_control_or_the_positive_direction():
    """No stratum may fall through the classification unnoticed."""
    positive = {"POS_STRENGTH"}
    assert set(SC.STRATA) == SC.NEGATIVE_STRATA | SC.CONTROL_STRATA | positive


def test_the_headline_k_is_frozen_and_cannot_be_reached_by_enlarging_the_pool():
    """``recall@k`` reads only the top k of the fused ranking, so as long as the pool is at least
    k deep the cap cannot influence it. ``K_VALUES`` living in the frozen ``bench/`` is what makes
    that a property rather than a convention.
    """
    assert K_VALUES == (20, 40)
    assert HEADLINE_METRIC == "recall_absent_at_20"
    assert str(max(K_VALUES)) in HEADLINE_METRIC or "20" in HEADLINE_METRIC


def test_every_unresolved_target_can_say_why():
    assert "not_attempted" in SC.UNRESOLVED_REASONS
    assert "id_title_conflict" in SC.UNRESOLVED_REASONS
    assert SC.Resolution().reason == "not_attempted"
    assert not SC.Resolution().is_resolved
    # "resolved" without something to point at is not resolved.
    assert not SC.Resolution(status="resolved").is_resolved


def _record(**overrides) -> SC.GoldRecord:
    base = dict(
        stem="505", paper_id="wIflv5cQiU", title="FRAG", decision="Reject", accepted=False,
        average_rating=4.4, n_reviewers=3, n_objecting=1, n_praising=0,
        stratum="NEG_DECISIVE", consensus_tier="solo", decisiveness={},
    )
    base.update(overrides)
    return SC.GoldRecord(**base)
