"""Run envelope: provenance, atomic incremental flush, resume."""
from __future__ import annotations

import json

import pytest

from experiments.common import envelope as E
from experiments.common import mdfmt


@pytest.fixture(autouse=True)
def results_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "RESULTS_ROOT", tmp_path / "results")
    return tmp_path


def test_envelope_records_provenance_and_flushes_immediately():
    env = E.RunEnvelope.create("demo", arm="baseline",
                               corpus={"n": 22}, params={"agents": []})
    on_disk = json.loads((env.path / "run.json").read_text())
    cfg = on_disk["config"]
    assert cfg["experiment"] == "demo" and cfg["arm"] == "baseline"
    assert cfg["corpus"] == {"n": 22} and cfg["params"] == {"agents": []}
    assert cfg["git_sha"] and cfg["timestamp"].endswith("Z")
    assert "packages" in cfg["environment"]


def test_papers_are_flushed_one_at_a_time():
    env = E.RunEnvelope.create("demo", arm="a")
    env.set_paper("6", {"ok": True})
    assert json.loads((env.path / "run.json").read_text())["papers"] == {"6": {"ok": True}}
    env.set_paper("9", {"ok": False})
    assert set(json.loads((env.path / "run.json").read_text())["papers"]) == {"6", "9"}


def test_finish_writes_summary_and_returns_the_path():
    env = E.RunEnvelope.create("demo", arm="a")
    path = env.finish({"coverage": 0.4})
    data = json.loads(path.read_text())
    assert data["summary"] == {"coverage": 0.4}
    assert data["config"]["finished_at"].endswith("Z")


def test_reload_supports_resume():
    env = E.RunEnvelope.create("demo", arm="a")
    env.set_paper("6", {"ok": True})
    reloaded = E.RunEnvelope.load(env.path)
    assert reloaded.done_stems() == {"6"}
    assert reloaded.run_id == env.run_id


def test_run_ids_separate_configs_and_sort_chronologically():
    a = E.new_run_id("demo", "arm", {"k": 1})
    b = E.new_run_id("demo", "arm", {"k": 2})
    assert a != b
    assert a.split("-")[0] == b.split("-")[0]  # same timestamp prefix
    assert E.new_run_id("demo", "arm", {"k": 1}).split("-")[-1] == a.split("-")[-1]


def test_latest_and_resolve_run():
    first = E.RunEnvelope.create("demo", arm="a", run_id="20260101T0000Z-a-aaaaaa")
    first.finish({})
    second = E.RunEnvelope.create("demo", arm="a", run_id="20260202T0000Z-a-bbbbbb")
    second.finish({})
    assert E.latest_run("demo").name == second.run_id
    assert E.resolve_run("demo", None).name == second.run_id
    assert E.resolve_run("demo", first.run_id).name == first.run_id
    with pytest.raises(FileNotFoundError):
        E.resolve_run("demo", "nope")


def test_atomic_write_leaves_no_tmp_file(tmp_path):
    target = tmp_path / "x.json"
    E.write_json_atomic(target, {"a": 1})
    assert json.loads(target.read_text()) == {"a": 1}
    assert list(tmp_path.glob("*.tmp")) == []


# ── markdown helpers ──────────────────────────────────────────────────────────────

def test_table_escapes_pipes_and_flattens_newlines():
    out = mdfmt.md_table(["a", "b"], [["x|y", "line1\nline2"]])
    assert "x\\|y" in out and "line1 line2" in out


def test_fmt_estimate_marks_underpowered_but_still_shows_the_effect():
    """Hiding an effect size loses information; the interval already shows the uncertainty."""
    est = {"value": 0.4, "ci_low": 0.1, "ci_high": 0.7, "n": 22,
           "method": "bootstrap", "underpowered": True}
    assert mdfmt.fmt_estimate(est) == "0.400 [0.100, 0.700] †"
    # Suppression stays available for cells so thin the number would mislead.
    assert mdfmt.fmt_estimate(est, suppress_underpowered=True) == "n/a (n=22)"
    ok = {**est, "n": 200, "underpowered": False}
    assert mdfmt.fmt_estimate(ok) == "0.400 [0.100, 0.700]"
    assert mdfmt.fmt_estimate(None) == "—"


def test_annotate_spans_applies_right_to_left_and_skips_overlaps():
    text = "alpha beta gamma"
    out = mdfmt.annotate_spans(text, [(0, 5, "<a>", "</a>"), (11, 16, "<b>", "</b>")])
    assert out == "<a>alpha</a> beta <b>gamma</b>"
    # An overlapping span is dropped rather than interleaved.
    assert mdfmt.annotate_spans(text, [(0, 10, "[", "]"), (5, 12, "{", "}")]) == "[alpha beta] gamma"


def test_bullets_and_rate_formatting():
    assert mdfmt.bullets(["a", "", "b"]) == "- a\n- b"
    assert mdfmt.bullets([]) == "_(none)_"
    assert mdfmt.fmt_rate(6, 14) == "43% (6/14)"
    assert mdfmt.fmt_rate(1, 3) == "n/a (n=3)"


def test_banner_has_no_timestamp():
    """Rendered markdown is committed; a timestamp would diff on every re-render."""
    assert "20" not in mdfmt.generated_banner("experiments.p01_e1_issue_coverage.render")


# ── resuming into an existing run id ──────────────────────────────────────────────

def test_resuming_a_run_id_extends_the_record_instead_of_replacing_it():
    """A `--ids 14 26` retry must not leave the envelope claiming the run covered 2 papers.

    This is the defect that produced baseline-22 with `config.corpus.n == 2` while the
    directory held 22 reviews.
    """
    # The real corpus stems, so the retry ids below are genuinely a subset of it.
    stems = ["6", "9", "14", "16", "23", "25", "26", "30", "31", "32",
             "505", "506", "532", "539", "546", "557", "558", "566", "572", "575", "577", "585"]
    full = {"n": len(stems), "stems": stems, "samples_dir": "samples"}
    env = E.RunEnvelope.create("demo", arm="a", corpus=full, run_id="fixed")
    env.set_paper("0", {"ok": True})
    env.finish({"done": True})

    retry = {"n": 2, "stems": ["14", "26"], "samples_dir": "samples"}
    resumed = E.RunEnvelope.create("demo", arm="a", corpus=retry, run_id="fixed")

    assert resumed.config["corpus"]["n"] == 22
    assert set(resumed.config["corpus"]["stems"]) == set(stems)
    assert resumed.papers == {"0": {"ok": True}}      # prior work is carried forward
    assert resumed.config["timestamp"] == env.config["timestamp"]   # original start time
    assert resumed.config["resumed_at"].endswith("Z")


def test_a_fresh_run_id_is_not_marked_as_resumed():
    env = E.RunEnvelope.create("demo", arm="a", corpus={"n": 3, "stems": ["1", "2", "3"]})
    assert "resumed_at" not in env.config
    assert env.papers == {}


def test_merge_corpus_handles_missing_sides():
    assert E._merge_corpus(None, {"n": 2}) == {"n": 2}
    assert E._merge_corpus({"n": 2}, None) == {"n": 2}
    merged = E._merge_corpus({"n": 1, "stems": ["a"]}, {"n": 1, "stems": ["b"]})
    assert merged["stems"] == ["a", "b"] and merged["n"] == 2
