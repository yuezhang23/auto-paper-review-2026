"""The blocks that make a report readable without the code that produced it."""
from __future__ import annotations

from experiments.common import mdfmt as F

CONFIG = {
    "run_id": "gate-22",
    "experiment": "p01_e2_novelty_gate",
    "corpus": {"n": 2, "name": "samples", "stems": ["6", "585"]},
    "vendors": {"judge": "deepseek:deepseek-v4-pro"},
    "git_sha": "abc1234",
    "git_dirty": False,
    "timestamp": "2026-08-02T19:35:35Z",
    "environment": {"python": "3.12.0"},
}


def test_provenance_answers_what_a_reader_asks_before_trusting_a_number():
    out = F.provenance(CONFIG)
    for expected in ("gate-22", "p01_e2_novelty_gate", "2 papers", "`6`", "`585`",
                     "deepseek:deepseek-v4-pro", "abc1234", "3.12.0"):
        assert expected in out, expected


def test_a_dirty_tree_is_disclosed():
    """A number produced from uncommitted code is not reproducible from its sha."""
    assert "uncommitted" in F.provenance({**CONFIG, "git_dirty": True})
    assert "uncommitted" not in F.provenance(CONFIG)


def test_no_model_row_when_the_harness_makes_no_calls():
    """'model: not recorded' on a zero-call harness implies a logging failure that isn't one."""
    out = F.provenance({**CONFIG, "vendors": {}})
    assert "| model |" not in out
    assert "not recorded" not in out


def test_extra_rows_are_appended_in_order():
    out = F.provenance(CONFIG, {"cost": "44 calls", "thresholds": "x"})
    assert out.index("| cost |") < out.index("| thresholds |")
    assert out.index("| python |") < out.index("| cost |")


def test_the_notation_note_defines_every_symbol_the_reports_emit():
    """A report uses these three forms; a reader who has not read the code needs all three."""
    assert "95% confidence interval" in F.NOTATION_NOTE
    assert F.UNDERPOWERED_MARK.strip() in F.NOTATION_NOTE
    assert "n/a (n=k)" in F.NOTATION_NOTE


def test_provenance_is_deterministic():
    assert F.provenance(CONFIG) == F.provenance(CONFIG)
