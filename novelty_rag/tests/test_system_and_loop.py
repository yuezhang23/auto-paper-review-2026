"""The tunable half and the driver, tested offline: no network, no API key, no model.

The failures worth catching here are the ones that produce a *plausible* graph or a *plausible*
ledger. An edge drawn from an ``unclear`` verdict, a fusion that double-counts a preprint and its
journal version, an accept rule reading a point estimate instead of an interval — none of them
raise, and each one quietly turns the loop into a random walk that reports progress.
"""
from __future__ import annotations

import pytest

from novelty_rag.bench import metrics
from novelty_rag.core.corpus import Paper, parse_reviewers
from novelty_rag.loop import ledger as ledger_mod
from novelty_rag.loop import propose, scorecard
from novelty_rag.system import adjudicate, contract, graph as graph_mod, policy as policy_mod
from novelty_rag.system import retrieve


# ── policy ────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def base_policy():
    return policy_mod.load()


def test_the_shipped_policy_is_valid(base_policy):
    assert policy_mod.validate(base_policy) == []
    assert [c.name for c in base_policy.enabled_channels] == ["abstract", "per_claim", "title"]


def test_retuning_fusion_moves_no_subhash_so_the_next_iteration_is_free(base_policy):
    """This is the entire cost model. If it breaks, 40 iterations become unaffordable."""
    retuned = policy_mod.mutate(base_policy, {"fusion.k": 30, "channels.title.weight": 0.5,
                                              "final_cap": 60})
    assert retuned.query_subhash == base_policy.query_subhash
    assert retuned.channels_subhash == base_policy.channels_subhash
    assert retuned.judge_subhash == base_policy.judge_subhash
    assert retuned.policy_hash != base_policy.policy_hash   # still a distinct configuration


@pytest.mark.parametrize("change,moves", [
    ({"channels.hyde.enabled": True}, "channels_subhash"),
    ({"channels.abstract.n_queries": 5}, "channels_subhash"),
    ({"expansion.citation_hops": 1}, "channels_subhash"),
    ({"judge.max_claims": 2}, "judge_subhash"),
])
def test_a_change_that_costs_calls_invalidates_the_right_cache(base_policy, change, moves):
    mutated = policy_mod.mutate(base_policy, change)
    assert getattr(mutated, moves) != getattr(base_policy, moves)


def test_the_cap_cannot_be_lowered_below_the_benchmarks_k(base_policy):
    """Otherwise recall@40 becomes 'recall at whatever the pool held'."""
    assert policy_mod.validate(policy_mod.mutate(base_policy, {"final_cap": 20}))
    assert policy_mod.validate(policy_mod.mutate(base_policy, {"final_cap": 200}))
    assert policy_mod.validate(policy_mod.mutate(base_policy, {"final_cap": 60})) == []


def test_a_benchmark_constant_cannot_be_smuggled_into_the_policy(base_policy):
    for change in ({"fusion.seed": 7}, {"judge.k_values": [5]}, {"expansion.n_bootstrap": 10}):
        assert policy_mod.validate(policy_mod.mutate(base_policy, change))


def test_a_policy_naming_a_channel_that_does_not_exist_is_rejected(base_policy):
    """A half-landed hatch idea would otherwise silently score as the baseline."""
    assert policy_mod.validate(policy_mod.mutate(base_policy, {"channels.imaginary.enabled": True}))


def test_a_policy_with_no_enabled_channel_is_rejected(base_policy):
    off = policy_mod.mutate(base_policy, {
        "channels.title.enabled": False, "channels.abstract.enabled": False,
        "channels.per_claim.enabled": False,
    })
    assert any("no channel is enabled" in p for p in policy_mod.validate(off))


def test_load_raises_rather_than_repairing_an_invalid_policy(tmp_path, base_policy):
    """A silently repaired policy makes the ledger a record of something never run."""
    bad = tmp_path / "policy.yaml"
    policy_mod.dump(policy_mod.mutate(base_policy, {"final_cap": 5}), bad)
    with pytest.raises(ValueError, match="not a valid policy"):
        policy_mod.load(bad)


# ── the vendored contract ─────────────────────────────────────────────────────────

def test_the_vendored_contract_has_not_drifted_from_its_source():
    """Diff the vendored contract against its upstream — **when that upstream is present**.

    ``experiments/`` is an optional neighbour, not a dependency. It is reached by name at runtime
    and this test *skips* when it is absent, so ``novelty_rag/`` can be lifted out of this repo and
    its suite still passes in full. Inside this repo the guard still fires, which is the point: the
    contract was generated mechanically from p01_e2 and silent drift would make it a fork.
    """
    upstream_gate = pytest.importorskip(
        "experiments.p01_e2_novelty_gate.gate",
        reason="experiments/ is an optional neighbour; nothing here depends on it",
    )
    upstream_schemas = pytest.importorskip("experiments.p01_e2_novelty_gate.schemas")

    assert contract.CLAIMS_SYSTEM == upstream_gate.CLAIMS_SYSTEM
    assert contract.ADJUDICATE_SYSTEM == upstream_gate.ADJUDICATE_SYSTEM
    assert contract.CLAIMS_USER == upstream_gate.CLAIMS_USER
    assert contract.ADJUDICATE_USER == upstream_gate.ADJUDICATE_USER
    assert contract.CLAIMS_TOOL == upstream_schemas.CLAIMS_TOOL
    assert contract.ADJUDICATE_TOOL == upstream_schemas.ADJUDICATE_TOOL
    assert contract.VERDICTS == upstream_schemas.VERDICTS
    assert contract.DECIDED == upstream_schemas.DECIDED
    assert contract.CLAIM_CONTEXT_CHARS == upstream_gate.CLAIM_CONTEXT_CHARS


def test_importing_the_contract_does_not_read_the_file():
    """`--dry-run` claims to be free; that claim decays one module-level read at a time."""
    import importlib

    import novelty_rag.system.contract as mod

    mod.payload.cache_clear()
    importlib.reload(mod)
    assert mod.payload.cache_info().currsize == 0
    _ = mod.VERDICTS
    assert mod.payload.cache_info().currsize == 1


# ── adjudication: the conservative repair policy ──────────────────────────────────

_CLAIMS = {"claims": [{"claim_id": "C01", "claim": "x", "core_mechanism": "m", "setting": "s"}]}
_CANDIDATES = [{"candidate_id": "P01", "canonical_key": "arxiv:1", "title": "A"},
               {"candidate_id": "P02", "canonical_key": "arxiv:2", "title": "B"}]


def _verdict(**over):
    base = {"claim_id": "C01", "verdict": "supported", "comparisons": [], "confidence": "high"}
    base.update(over)
    return {"verdicts": [base]}


def _comparison(**over):
    base = {"candidate_id": "P01", "task_match": "yes", "dataset_match": "unknown",
            "metric_match": "unknown", "covers_core_mechanism": True,
            "candidate_quote": "q", "does_what": "d"}
    base.update(over)
    return base


def test_supported_without_comparable_work_examined_is_downgraded():
    """'supported' is a positive finding. An empty pool does not license it."""
    out = adjudicate.validate_verdicts(_verdict(), _CLAIMS, _CANDIDATES, "1")
    assert out["verdicts"][0]["verdict"] == "unclear"
    assert out["repairs"]["downgraded_supported_no_evidence"] == 1


def test_an_overlap_verdict_with_nothing_covering_the_mechanism_is_downgraded():
    raw = _verdict(verdict="substantially_overlapped",
                   comparisons=[_comparison(covers_core_mechanism=False)])
    out = adjudicate.validate_verdicts(raw, _CLAIMS, _CANDIDATES, "1")
    assert out["verdicts"][0]["verdict"] == "unclear"
    assert out["repairs"]["downgraded_unsupported_overlap"] == 1


def test_partial_overlap_without_a_named_residual_axis_becomes_full_overlap():
    raw = _verdict(verdict="partially_overlapping", comparisons=[_comparison()],
                   residual_novelty="")
    out = adjudicate.validate_verdicts(raw, _CLAIMS, _CANDIDATES, "1")
    assert out["verdicts"][0]["verdict"] == "substantially_overlapped"


def test_an_unknown_criterion_does_not_block_the_gate_but_a_mismatch_does():
    """Abstracts rarely name their benchmark; requiring three yeses made the gate unsatisfiable."""
    assert adjudicate._comparable(_comparison())                       # two unknowns: passes
    assert not adjudicate._comparable(_comparison(dataset_match="no"))  # a real mismatch: blocks
    assert not adjudicate._comparable(_comparison(task_match="unknown"))


def test_the_gate_basis_distinguishes_confirmed_from_merely_unblocked():
    raw = _verdict(verdict="substantially_overlapped", comparisons=[_comparison()])
    partial = adjudicate.validate_verdicts(raw, _CLAIMS, _CANDIDATES, "1")
    assert partial["verdicts"][0]["gate_basis"] == "partial"
    raw_full = _verdict(verdict="substantially_overlapped",
                        comparisons=[_comparison(dataset_match="yes", metric_match="yes")])
    full = adjudicate.validate_verdicts(raw_full, _CLAIMS, _CANDIDATES, "1")
    assert full["verdicts"][0]["gate_basis"] == "full"


def test_a_hallucinated_candidate_id_is_dropped_and_counted():
    raw = _verdict(verdict="substantially_overlapped",
                   comparisons=[_comparison(candidate_id="P99")])
    out = adjudicate.validate_verdicts(raw, _CLAIMS, _CANDIDATES, "1")
    assert out["repairs"]["hallucinated_candidate"] == 1
    assert out["verdicts"][0]["verdict"] == "unclear"


def test_a_missing_claim_gets_an_unclear_verdict_rather_than_vanishing():
    out = adjudicate.validate_verdicts({"verdicts": []}, _CLAIMS, _CANDIDATES, "1")
    assert [v["claim_id"] for v in out["verdicts"]] == ["C01"]
    assert out["repairs"]["missing"] == 1


# ── retrieval: fusion ─────────────────────────────────────────────────────────────

def _cand(key, **over):
    return retrieve.Candidate(canonical_key=key, title=over.pop("title", key), **over)


def test_a_candidate_found_by_two_channels_outranks_one_found_by_one(base_policy):
    fused = retrieve.fuse(
        {"title": [_cand("arxiv:a"), _cand("arxiv:b")],
         "abstract": [_cand("arxiv:b"), _cand("arxiv:c")]},
        base_policy,
    )
    assert fused[0].canonical_key == "arxiv:b"
    assert fused[0].channels == {"title", "abstract"}


def test_one_channel_cannot_outvote_the_others_by_repeating_a_hit(base_policy):
    """Only a channel's best rank counts, or a channel with more queries wins by volume."""
    once = retrieve.fuse({"title": [_cand("arxiv:a")]}, base_policy)
    twice = retrieve.fuse({"title": [_cand("arxiv:a"), _cand("arxiv:a")]}, base_policy)
    assert once[0].score == pytest.approx(twice[0].score)


def test_channel_weights_are_applied(base_policy):
    heavier = policy_mod.mutate(base_policy, {"channels.title.weight": 10.0})
    fused = retrieve.fuse({"title": [_cand("arxiv:a")], "abstract": [_cand("arxiv:b")]}, heavier)
    assert fused[0].canonical_key == "arxiv:a"


def test_fusion_order_is_total_so_a_rerun_reproduces_it(base_policy):
    per_channel = {"title": [_cand("arxiv:a"), _cand("arxiv:b"), _cand("arxiv:c")]}
    first = [c.canonical_key for c in retrieve.fuse(per_channel, base_policy)]
    for _ in range(3):
        assert [c.canonical_key for c in retrieve.fuse(per_channel, base_policy)] == first


def test_work_published_after_the_cutoff_is_dropped_from_the_pool():
    """A system returning later work spends slots on candidates it cannot be credited for."""
    from review_pipeline.modules.shared import cutoff as cutoff_mod

    cut = cutoff_mod.resolve_cutoff(reference_arxiv_ids=["2301.00001"] * 10, venue="ICLR")
    keep, later = retrieve._apply_cutoff(
        [_cand("arxiv:2301.00001", arxiv_id="2301.00001"),
         _cand("arxiv:2604.09999", arxiv_id="2604.09999")], cut)
    assert [c.arxiv_id for c in keep] == ["2301.00001"]
    assert [c.arxiv_id for c in later] == ["2604.09999"]


def test_an_unresolvable_date_fails_open():
    keep, later = retrieve._apply_cutoff([_cand("arxiv:x")], None)
    assert len(keep) == 1 and later == []


# ── the graph ─────────────────────────────────────────────────────────────────────

def _paper():
    return Paper(stem="999", paper_id="p", title="A Paper", decision="Reject", accepted=False,
                 average_rating=4.0, markdown_path=None, reviewers=parse_reviewers([]))


_GRAPH_CLAIMS = {"claims": [
    {"claim_id": "C01", "claim": "we route by entropy", "core_mechanism": "entropy routing",
     "setting": "LM decoding", "quote": "we route by entropy", "quote_verified": True,
     "quote_offsets": [0, 20], "claim_type": "method", "strength": "first"},
]}
_GRAPH_RETRIEVAL = {"ranked": [
    {"canonical_key": "arxiv:1", "arxiv_id": "1", "title": "Entropy Routing", "rank": 1,
     "channels": ["per_claim"], "published": "2024-01-01", "abstract_head": "we route..."},
    {"canonical_key": "arxiv:2", "arxiv_id": "2", "title": "Something Else", "rank": 2,
     "channels": ["title"], "published": "2023-01-01", "abstract_head": "unrelated"},
]}


def _graph_verdicts(verdict="substantially_overlapped", **over):
    comparison = {"candidate_id": "P01", "task_match": "yes", "dataset_match": "yes",
                  "metric_match": "yes", "covers_core_mechanism": True,
                  "candidate_quote": "we also route by entropy", "does_what": "routes",
                  "gate_basis": "full"}
    comparison.update(over)
    return {
        "verdicts": [{"claim_id": "C01", "verdict": verdict, "comparisons": [comparison],
                      "confidence": "high", "residual_novelty": "", "gate_basis": "full",
                      "evidence_ids": ["P01"]}],
        "candidates": [{**_GRAPH_RETRIEVAL["ranked"][0], "candidate_id": "P01"},
                       {**_GRAPH_RETRIEVAL["ranked"][1], "candidate_id": "P02"}],
        "repairs": {},
    }


def test_a_decided_overlap_verdict_becomes_an_anticipated_by_edge(base_policy):
    g = graph_mod.build(_paper(), _GRAPH_CLAIMS, _GRAPH_RETRIEVAL, _graph_verdicts(),
                        policy=base_policy)
    assert [(e["claim_id"], e["target"], e["type"]) for e in g["edges"]] == [
        ("C01", "arxiv:1", "anticipated_by")]
    assert g["edges"][0]["rank_in_pool"] == 1
    assert g["edges"][0]["channels"] == ["per_claim"]


@pytest.mark.parametrize("verdict", ["unclear", "supported"])
def test_an_undecided_verdict_draws_no_overlap_edge(verdict, base_policy):
    """An edge is an assertion; the conservative tag exists to decline to assert one."""
    g = graph_mod.build(_paper(), _GRAPH_CLAIMS, _GRAPH_RETRIEVAL, _graph_verdicts(verdict),
                        policy=base_policy)
    assert all(e["type"] != "anticipated_by" for e in g["edges"])
    # It still records that the comparison was possible and came back negative.
    assert [e["type"] for e in g["edges"]] == ["comparable_setting"]


def test_a_comparison_that_failed_the_gate_draws_nothing(base_policy):
    g = graph_mod.build(_paper(), _GRAPH_CLAIMS, _GRAPH_RETRIEVAL,
                        _graph_verdicts("unclear", gate_basis="failed"), policy=base_policy)
    assert g["edges"] == []


def test_every_edge_carries_both_sides_quoted(base_policy):
    g = graph_mod.build(_paper(), _GRAPH_CLAIMS, _GRAPH_RETRIEVAL, _graph_verdicts(),
                        policy=base_policy)
    rendered = graph_mod.render(g)
    assert "we route by entropy" in rendered            # the paper's own words
    assert "we also route by entropy" in rendered       # the prior work's own words
    assert "Entropy Routing" in rendered


def test_a_retrieved_but_unadjudicated_source_stays_a_node(base_policy):
    g = graph_mod.build(_paper(), _GRAPH_CLAIMS, _GRAPH_RETRIEVAL, _graph_verdicts(),
                        policy=base_policy)
    assert "arxiv:2" in g["unconnected_sources"]
    assert len(g["nodes"]["sources"]) == 2


def test_duplicate_comparisons_merge_into_one_edge(base_policy):
    verdicts = _graph_verdicts()
    verdicts["verdicts"][0]["comparisons"] *= 2
    g = graph_mod.build(_paper(), _GRAPH_CLAIMS, _GRAPH_RETRIEVAL, verdicts, policy=base_policy)
    assert len(g["edges"]) == 1
    assert len(g["edges"][0]["evidence_ids"]) == 2


def test_the_graph_projects_into_exactly_what_the_metric_reads(base_policy):
    g = graph_mod.build(_paper(), _GRAPH_CLAIMS, _GRAPH_RETRIEVAL, _graph_verdicts(),
                        policy=base_policy)
    result = graph_mod.result_for_metrics(g, _GRAPH_RETRIEVAL)
    assert set(result) == {"stem", "ranked", "edges", "policy_hash"}
    assert set(result["edges"][0]) == {"claim_id", "target", "type", "confidence"}
    # And the metric can actually consume it.
    assert metrics.edge_precision({}, {"999": result})["value"] is None


def test_the_graph_round_trips_through_networkx(base_policy):
    g = graph_mod.build(_paper(), _GRAPH_CLAIMS, _GRAPH_RETRIEVAL, _graph_verdicts(),
                        policy=base_policy)
    nx_graph = graph_mod.to_networkx(g)
    assert nx_graph.has_edge("C01", "arxiv:1")
    assert nx_graph["C01"]["arxiv:1"]["type"] == "anticipated_by"
    assert nx_graph.has_edge("paper:999", "C01")


def test_rendering_is_deterministic(base_policy):
    g = graph_mod.build(_paper(), _GRAPH_CLAIMS, _GRAPH_RETRIEVAL, _graph_verdicts(),
                        policy=base_policy)
    assert graph_mod.render(g) == graph_mod.render(g)


# ── the ledger ────────────────────────────────────────────────────────────────────

def _row(i, status, **over):
    return ledger_mod.Row(iteration=i, status=status, policy_hash=f"h{i}", **over)


def test_the_ledger_round_trips_and_keeps_none_distinct_from_zero(tmp_path):
    led = ledger_mod.Ledger(tmp_path / "l.tsv")
    led.append(_row(1, "keep", value=0.4, delta=None))
    rows = led.rows()
    assert rows[0]["value"] == pytest.approx(0.4)
    assert rows[0]["delta"] is None


def test_stagnation_counts_measured_rejections_and_ignores_crashes(tmp_path):
    """A transport error is not evidence that the knobs stopped paying."""
    led = ledger_mod.Ledger(tmp_path / "l.tsv")
    led.append(_row(1, "keep", value=0.4))
    led.append(_row(2, "discard", value=0.3))
    led.append(_row(3, "crash"))
    led.append(_row(4, "discard", value=0.35))
    assert led.stagnation() == 2
    led.append(_row(5, "keep", value=0.5))
    assert led.stagnation() == 0


def test_the_incumbent_is_the_most_recent_keep(tmp_path):
    led = ledger_mod.Ledger(tmp_path / "l.tsv")
    led.append(_row(1, "keep", value=0.4))
    led.append(_row(2, "discard", value=0.9))
    assert led.incumbent_hash() == "h1"


def test_a_crashed_policy_may_be_retried_but_a_measured_one_may_not(tmp_path):
    led = ledger_mod.Ledger(tmp_path / "l.tsv")
    led.append(_row(1, "discard", value=0.3))
    led.append(_row(2, "crash"))
    assert led.tried() == {"h1"}


def test_an_unknown_status_is_refused(tmp_path):
    led = ledger_mod.Ledger(tmp_path / "l.tsv")
    with pytest.raises(ValueError, match="unknown ledger status"):
        led.append(_row(1, "probably_fine"))


# ── the proposer ──────────────────────────────────────────────────────────────────

def test_the_sweep_skips_configurations_already_measured(base_policy):
    first = propose.sweep(base_policy, tried=set())
    assert first is not None
    reached = policy_mod.mutate(base_policy, first.changes).policy_hash
    second = propose.sweep(base_policy, tried={reached})
    assert second is not None and second.changes != first.changes


def test_the_sweep_never_proposes_an_invalid_policy(base_policy):
    tried: set[str] = set()
    for _ in range(len(propose.SWEEP)):
        proposal = propose.sweep(base_policy, tried)
        if proposal is None:
            break
        candidate = policy_mod.mutate(base_policy, proposal.changes)
        assert policy_mod.validate(candidate) == []
        tried.add(candidate.policy_hash)


def test_the_sweep_is_exhaustible_rather_than_looping_forever(base_policy):
    tried = {policy_mod.mutate(base_policy, c).policy_hash for c in propose.SWEEP}
    assert propose.sweep(base_policy, tried) is None


@pytest.mark.parametrize("name,source,why", [
    ("Bad-Name", "def queries(ctx, n_queries): return []", "lower_snake_case"),
    ("title", "def queries(ctx, n_queries): return []", "shadow a builtin"),
    ("ok_name", "def other(): pass", "does not define"),
    ("ok_name", "import novelty_rag.bench\ndef queries(c, n): return []", "may not touch"),
    ("ok_name", "def queries(ctx n_queries): return []", "does not parse"),
])
def test_a_hatch_written_channel_is_validated_before_it_lands(name, source, why):
    problems = propose._channel_problems(name, source)
    assert any(why in p for p in problems), problems


def test_a_good_hatch_channel_passes():
    assert propose._channel_problems(
        "problem_framing", "def queries(ctx, n_queries):\n    return [ctx.paper.title]\n"
    ) == []


def test_the_proposer_is_never_shown_a_gold_title(base_policy):
    """Anything it sees can reach a prompt through a policy it writes."""
    summary = {"channel_contribution": {"per_claim": 2},
               "edge_precision": {"value": 0.5}, "argument_recall": {"value": 0.2},
               "per_paper": [{"stem": "999", "misses": ["Low-rank Zeroth-Order Optimization"],
                              "recall": 0.0, "n_scoop": 1, "n_scoop_hit": 0,
                              "stratum": "NEG_DECISIVE"}]}
    text = propose.observation(base_policy, [], summary)
    assert "Low-rank Zeroth-Order" not in text


# ── the scorecard ─────────────────────────────────────────────────────────────────

_SHOT_ROW = {
    "iteration": 3, "status": "keep", "change": "fusion.k=30", "metric": "recall_absent_at_20",
    "value": 0.42, "ci_low": 0.2, "ci_high": 0.6, "delta": 0.12,
    "delta_ci_low": 0.03, "delta_ci_high": 0.21,
    "calls": 30, "seconds": 92.0,
}
_SHOT_SUMMARY = {
    "per_paper": [{"stem": "505", "n_scoop": 3, "n_scoop_hit": 1},
                  {"stem": "585", "n_scoop": 8, "n_scoop_hit": 5}],
    "channel_contribution": {"per_claim": 4, "abstract": 2},
}
_SHOT_TRACE = [
    {"iteration": 1, "value": 0.20, "ci_low": 0.05, "ci_high": 0.35},
    {"iteration": 2, "value": 0.30, "ci_low": 0.12, "ci_high": 0.48},
    {"iteration": 3, "value": 0.42, "ci_low": 0.20, "ci_high": 0.60},
]


def test_a_scorecard_renders(tmp_path):
    out = scorecard.render(tmp_path / "iter_003.png", row=_SHOT_ROW, trace=_SHOT_TRACE,
                           summary=_SHOT_SUMMARY, policy_hash="abc123def456",
                           incumbent=0.30, stagnation=2, patience=5, note="a rationale")
    assert out.exists() and out.stat().st_size > 5000


def test_rendering_the_same_iteration_twice_produces_identical_bytes(tmp_path):
    """A directory of scorecards that always differs is a directory nobody diffs."""
    kwargs = dict(row=_SHOT_ROW, trace=_SHOT_TRACE, summary=_SHOT_SUMMARY,
                  policy_hash="abc123def456", incumbent=0.30, stagnation=2)
    a = scorecard.render(tmp_path / "a.png", **kwargs)
    b = scorecard.render(tmp_path / "b.png", **kwargs)
    assert a.read_bytes() == b.read_bytes()


def test_a_scorecard_renders_with_nothing_measured_yet(tmp_path):
    """Iteration 1 has no incumbent, no delta and no hits; it must still produce a card."""
    row = {**_SHOT_ROW, "iteration": 1, "delta": None, "delta_ci_low": None,
           "delta_ci_high": None, "change": ""}
    out = scorecard.render(tmp_path / "iter_001.png", row=row, trace=[],
                           summary={"per_paper": [], "channel_contribution": {}},
                           policy_hash="abc", incumbent=None, stagnation=0)
    assert out.exists()


def test_a_contact_sheet_collects_every_iteration(tmp_path):
    shots = [scorecard.render(tmp_path / f"i{i}.png", row={**_SHOT_ROW, "iteration": i},
                              trace=_SHOT_TRACE, summary=_SHOT_SUMMARY, policy_hash="a",
                              incumbent=0.3, stagnation=0)
             for i in (1, 2, 3)]
    sheet = scorecard.contact_sheet(shots, tmp_path / "all.png")
    assert sheet is not None and sheet.exists()


def test_enabling_one_channel_does_not_invalidate_the_others_cached_queries(base_policy):
    """Otherwise "try turning this free channel on" is the most expensive move in the sweep."""
    with_new = policy_mod.mutate(base_policy, {"channels.method_terms.enabled": True})
    for name in ("abstract", "per_claim", "title"):
        assert with_new.channel_subhash(name) == base_policy.channel_subhash(name)


def test_changing_a_channels_query_count_invalidates_only_that_channel(base_policy):
    louder = policy_mod.mutate(base_policy, {"channels.abstract.n_queries": 5})
    assert louder.channel_subhash("abstract") != base_policy.channel_subhash("abstract")
    assert louder.channel_subhash("per_claim") == base_policy.channel_subhash("per_claim")


def test_the_metric_is_computed_only_over_the_papers_that_were_run(tmp_path, monkeypatch):
    """`records` holds every split. Scoring all of them would leak the test split into every
    dev iteration and deflate recall with papers that were never retrieved for."""
    from types import SimpleNamespace

    from novelty_rag.loop import run as loop_run

    records = {
        "dev1": {"stem": "dev1", "split": "dev", "targets": [], "arguments": [],
                 "admissibility": {"admitted": True, "n_scoop_targets": 0}},
        "test1": {"stem": "test1", "split": "test", "targets": [], "arguments": [],
                  "admissibility": {"admitted": True, "n_scoop_targets": 0}},
    }
    corpus = SimpleNamespace(stems=("dev1",), papers=())
    monkeypatch.setattr(loop_run.system_run, "run_corpus", lambda *a, **k: {})
    monkeypatch.setattr(loop_run.system_run, "results_for_metrics", lambda runs: {})

    summary, _, _, _ = loop_run.measure(corpus, None, records, vendor=None, workers=1,
                                        force=False)
    assert [r["stem"] for r in summary["per_paper"]] == ["dev1"]
