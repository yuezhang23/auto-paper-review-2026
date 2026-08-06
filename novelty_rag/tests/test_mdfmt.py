"""Report rendering: determinism, and the refusal to print a number without its interval."""
from __future__ import annotations

from novelty_rag.core import mdfmt as M
from novelty_rag.core.stats import bootstrap_mean, bootstrap_paired_delta


def test_re_rendering_unchanged_inputs_produces_no_diff():
    """The loop commits after every iteration.

    A timestamp or a dict-ordered table would put a spurious diff in every commit and make
    ``git log`` — which is the loop's memory of what it has already tried — useless.
    """
    config = {"run_id": "20260806T1432Z-dev-abc123", "git_sha": "2693376", "git_dirty": False,
              "policy_hash": "aaa111", "corpus": {"name": "dev", "n": 56},
              "environment": {"python": "3.12.0"}}
    first = M.join_sections([M.generated_banner("x"), M.provenance(config)])
    second = M.join_sections([M.generated_banner("x"), M.provenance(config)])
    assert first == second


def test_no_timestamp_reaches_a_rendered_report():
    """Timestamps live in the JSON manifest. In markdown they are pure diff noise."""
    config = {"run_id": "r", "started_at": "2026-08-06T14:32:00Z",
              "finished_at": "2026-08-06T14:40:00Z", "git_sha": "abc"}
    rendered = M.provenance(config)
    assert "2026-08-06" not in rendered


def test_a_pipe_inside_a_cell_cannot_break_the_table():
    """Gold names really do contain pipes — 'Jina-v3 / Task-LoRA' is one reviewer's phrasing."""
    table = M.md_table(["name", "note"], [["a|b", "c|d"]])
    body = table.splitlines()[2]
    assert body.count("|") == 3 + 2      # 3 structural, 2 escaped
    assert "\\|" in body


def test_a_none_cell_renders_empty_rather_than_the_word_none():
    assert "None" not in M.md_table(["a"], [[None]])


def test_a_short_row_is_padded_instead_of_shifting_every_later_column():
    table = M.md_table(["a", "b", "c"], [["x"]])
    assert table.splitlines()[2] == "| x |  |  |"


def test_an_estimate_always_carries_its_interval():
    """There is deliberately no way to render only the point estimate.

    A bare number invites comparing two configurations that a paired interval would show as
    indistinguishable.
    """
    rendered = M.fmt_estimate(bootstrap_mean([0.33, 0.0, 1.0, 1.0]), pct=True)
    assert "[" in rendered and "," in rendered


def test_an_underpowered_estimate_is_marked_rather_than_suppressed():
    """A wide interval is information. Hiding it is the only thing that loses information."""
    assert M.UNDERPOWERED_MARK in M.fmt_estimate(bootstrap_mean([0.1, 0.2, 0.3]))
    assert M.UNDERPOWERED_MARK not in M.fmt_estimate(bootstrap_mean([0.5] * 40))


def test_a_signed_delta_shows_its_direction():
    rendered = M.fmt_estimate(bootstrap_paired_delta([0.9] * 8, [0.1] * 8), signed=True)
    assert rendered.startswith("+")


def test_a_missing_value_renders_as_a_dash_which_is_not_zero():
    """`—` means "not computable"; `0.0` means "computed, and it was zero". Conflating them turns
    an absent measurement into a claim.
    """
    assert M.fmt_estimate(None) == "—"
    assert M.fmt_estimate({"value": None}) == "—"
    assert M.fmt_num(None) == "—"
    assert M.fmt_num(0.0) == "0.000"
    assert M.fmt_rate(0, 0) == "— (0/0)"
    assert M.fmt_rate(0, 5).startswith("0.0%")


def test_a_rate_always_shows_its_denominator():
    """"40%" over 5 papers and over 500 are not the same claim."""
    assert M.fmt_rate(2, 5) == "40.0% (2/5)"


def test_nan_is_treated_as_missing_rather_than_printed():
    assert M.fmt_num(float("nan")) == "—"


def test_join_sections_drops_empty_blocks_and_ends_with_one_newline():
    out = M.join_sections(["a", "", None, "  ", "b"])
    assert out == "a\n\nb\n"


def test_the_notation_note_explains_the_clustering_unit_and_the_dagger():
    """It is included verbatim in every report so a reader never has to infer what a cell means."""
    assert "over **papers**" in M.NOTATION_NOTE
    assert M.UNDERPOWERED_MARK in M.NOTATION_NOTE
    assert "paired" in M.NOTATION_NOTE
    assert "noise floor" in M.NOTATION_NOTE


def test_provenance_discloses_a_dirty_tree():
    """A run from a dirty tree cannot be reproduced from its recorded sha, and the loop refuses to
    accept a keep from one — so the report has to say so.
    """
    assert "(dirty)" in M.provenance({"run_id": "r", "git_sha": "abc", "git_dirty": True})
    assert "(dirty)" not in M.provenance({"run_id": "r", "git_sha": "abc", "git_dirty": False})
