"""The two recovery behaviours, and the call accounting ``--dry-run`` depends on."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from novelty_rag.core import llm as L


def test_a_second_object_glued_onto_the_end_is_recovered_and_counted():
    """The failure this repo's trial log records: the adjudicator emitted a complete object and
    then started another, three consecutive times with the same error on the same paper.

    Three identical failures means it is a stable property of the prompt, not a flake, so
    retrying harder would never have fixed it — and the first object is complete and valid.
    """
    ledger = L.CallLedger()
    assert L.parse_arguments('{"a": 1}{"b": 2}', ledger=ledger) == {"a": 1}
    assert ledger.trailing_data_recoveries == 1


def test_a_truncated_first_object_raises_instead_of_poisoning_the_cache():
    """Truncation is genuinely retryable; returning the partial object would cache a wrong answer
    that every later reuse inherits.
    """
    with pytest.raises(json.JSONDecodeError):
        L.parse_arguments('{"arguments": [{"quote": "half')


def test_arguments_that_parse_as_a_list_or_a_string_are_rejected():
    """Caught here rather than downstream, because a caller caching the malformed value poisons
    every later read of it.
    """
    for raw in ("[1, 2, 3]", '"just a string"', "42"):
        with pytest.raises(ValueError, match="expected an object"):
            L.parse_arguments(raw)


def test_the_rising_trailing_data_rate_is_information_about_the_prompt():
    """Counted rather than swallowed: a rising rate means the prompt is asking for too much at
    once, which is a fact about the prompt and not noise.
    """
    ledger = L.CallLedger()
    for _ in range(3):
        L.parse_arguments('{"a": 1}{"junk": 0}', ledger=ledger)
    assert ledger.to_dict()["trailing_data_recoveries"] == 3


def test_every_call_is_counted_per_stage_because_dry_run_claims_to_be_exact():
    """``--dry-run`` prices an iteration in calls and says the number is exact for cache hits and
    LLM calls. Nothing may issue a call without it being recorded.
    """
    ledger = L.CallLedger()
    ledger.record("mine", input_tokens=1200, output_tokens=400)
    ledger.record("mine", input_tokens=800, output_tokens=200)
    ledger.record("query", input_tokens=300, output_tokens=100)
    summary = ledger.to_dict()
    assert summary["calls"] == 3
    assert summary["calls_by_stage"] == {"mine": 2, "query": 1}
    assert summary["input_tokens"] == 2300
    assert summary["output_tokens"] == 700


def test_cost_is_accounted_in_calls_and_tokens_and_never_in_dollars():
    """Dollars would be wrong by construction: the CLI prices whatever endpoint it is pointed at
    using Anthropic's rates, and the workhorse vendor here is DeepSeek.
    """
    assert "cost" not in L.CallLedger().to_dict()
    assert "usd" not in json.dumps(L.CallLedger().to_dict())


def test_a_retried_call_records_the_retry_and_eventually_the_failure():
    ledger = L.CallLedger()
    vendor = SimpleNamespace(chat=lambda **kw: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(
            tool_calls=[SimpleNamespace(function=SimpleNamespace(arguments="{not json"))]))],
        usage=None,
    ))
    with pytest.raises(RuntimeError, match="unparseable output after"):
        L.call_tool_json(vendor, {"type": "function"}, "s", "u", stage="mine",
                         retries=2, backoff=0.0, ledger=ledger)
    assert ledger.retries == 1
    assert ledger.failures == 1


def test_a_successful_call_returns_the_parsed_arguments_and_records_its_tokens():
    ledger = L.CallLedger()
    vendor = SimpleNamespace(chat=lambda **kw: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(
            tool_calls=[SimpleNamespace(function=SimpleNamespace(
                arguments='{"arguments": [], "summary": "nothing said"}'))]))],
        usage=SimpleNamespace(prompt_tokens=1500, completion_tokens=120),
    ))
    out = L.call_tool_json(vendor, {"type": "function"}, "s", "u", stage="mine", ledger=ledger)
    assert out == {"arguments": [], "summary": "nothing said"}
    assert ledger.calls_by_stage == {"mine": 1}
    assert ledger.input_tokens == 1500


def test_our_stage_names_map_onto_the_fixed_set_v0_actually_knows():
    """v0 only knows ``query/relevance/plan/summary/review/score``.

    An unmapped name would silently fall back to the global default, making ``LLM_<STAGE>_*``
    routing a no-op for that stage — so a per-stage vendor override would appear to work and do
    nothing.
    """
    from review_pipeline.infra import config

    for ours, theirs in L.STAGE_ALIASES.items():
        assert theirs in config.LLM_STAGES, f"{ours} maps to unknown v0 stage {theirs}"
    # The long structured-output calls route through the stage tuned for a high token ceiling.
    assert L.STAGE_ALIASES["mine"] == "review"
    assert L.STAGE_ALIASES["adjudicate"] == "review"


def test_naming_a_vendor_that_does_not_exist_fails_loudly():
    """A typo must not silently run on the default vendor: a sweep comparing two arms that are
    not actually different measures nothing.
    """
    with pytest.raises(ValueError, match="Unknown vendor"):
        L.vendor_for("mine", vendor="deepsekk")


def test_the_default_vendor_resolves_without_naming_one():
    vendor = L.vendor_for("mine")
    assert vendor.provider
    assert vendor.model
