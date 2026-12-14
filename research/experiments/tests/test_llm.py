"""Tolerant parsing of tool-call arguments."""
from __future__ import annotations

import json

import pytest

from experiments.common import llm as L


def test_a_clean_object_parses():
    assert L.parse_arguments('{"a": 1}') == {"a": 1}


def test_a_second_object_glued_on_the_end_is_discarded():
    """Observed on the novelty adjudicator: three retries produced the same 'Extra data'."""
    before = L.TRAILING_DATA_RECOVERIES
    assert L.parse_arguments('{"a": 1}{"a": 2}') == {"a": 1}
    assert L.TRAILING_DATA_RECOVERIES == before + 1


def test_truncation_still_raises_so_the_retry_can_fire():
    """A partial first object must not be salvaged — caching it would poison every reuse."""
    with pytest.raises(json.JSONDecodeError):
        L.parse_arguments('{"a": 1, "b": "unterminat')


def test_a_bare_list_or_string_is_rejected():
    with pytest.raises(ValueError):
        L.parse_arguments('["a", "b"]')
    with pytest.raises(ValueError):
        L.parse_arguments('"just a string"')


def test_trailing_whitespace_is_not_treated_as_extra_data():
    assert L.parse_arguments('{"a": 1}\n  ') == {"a": 1}
