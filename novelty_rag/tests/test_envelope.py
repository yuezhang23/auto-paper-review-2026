"""Run manifests: atomic writes, canonical hashing, and disclosing an unreproducible tree."""
from __future__ import annotations

import json

import pytest

from novelty_rag.core import envelope as E


def test_a_policy_hashes_the_same_regardless_of_key_order():
    """This is what makes a zero-cost iteration possible.

    Sub-hashes are cache keys; if key order changed the hash, a policy round-tripped through YAML
    would miss every cache and a supposedly free iteration would silently pay for a full pass.
    """
    assert E.short_hash({"a": 1, "b": [2, 3]}) == E.short_hash({"b": [2, 3], "a": 1})
    assert E.short_hash({"a": 1}) != E.short_hash({"a": 2})


def test_a_hash_is_stable_across_processes_not_just_within_one():
    """Python's ``hash()`` is salted per process; blake2b is not.

    A per-process hash would invalidate the whole cache on every run, so every "free" iteration
    would silently pay for a cold pass. Checked by actually starting another interpreter with
    hash randomization on, rather than by pinning a literal digest — pinning would test that
    nobody changed the algorithm, which is a different and less useful claim.
    """
    import os
    import subprocess
    import sys

    script = (
        "from novelty_rag.core.envelope import short_hash;"
        "print(short_hash({'a': 1, 'b': [2, 3]}))"
    )
    env = {**os.environ, "PYTHONHASHSEED": "random"}
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         env=env, cwd=E.Path(__file__).resolve().parents[2], check=True)
    assert out.stdout.strip() == E.short_hash({"a": 1, "b": [2, 3]})


def test_a_killed_write_cannot_leave_a_partial_file_for_the_loop_to_read(tmp_path):
    """The loop reads ``metrics.json`` to decide keep or discard.

    A half-written file parsed as a result would write a permanent false verdict into the ledger,
    so writes land via a temp file and ``os.replace``.
    """
    path = tmp_path / "metrics.json"
    E.write_json_atomic(path, {"recall": 0.4})
    assert json.loads(path.read_text()) == {"recall": 0.4}
    assert not list(tmp_path.glob("*.tmp"))


def test_a_run_id_sorts_chronologically_as_a_string(tmp_path):
    """``resolve_run("latest")`` picks by name, which is only safe because the id leads with a
    sortable UTC stamp.
    """
    early = E.run_dir("20260101T0000Z-dev-aaa", root=tmp_path)
    late = E.run_dir("20260806T1432Z-dev-bbb", root=tmp_path)
    assert sorted([late.name, early.name])[-1] == late.name
    assert E.resolve_run("latest", root=tmp_path) == late
    assert E.resolve_run(None, root=tmp_path) == late


def test_asking_for_a_run_that_does_not_exist_says_so(tmp_path):
    with pytest.raises(FileNotFoundError):
        E.resolve_run("nope", root=tmp_path)
    with pytest.raises(FileNotFoundError, match="no runs under"):
        E.resolve_run("latest", root=tmp_path / "empty")


def test_a_manifest_records_whether_the_tree_was_reproducible(tmp_path):
    manifest = E.RunManifest.create("dev", root=tmp_path, policy_hash="abc123",
                                    corpus={"name": "dev", "n": 56})
    assert "git_dirty" in manifest.config
    assert manifest.config["policy_hash"] == "abc123"
    assert (manifest.path / "manifest.json").exists()


def test_an_unavailable_git_counts_as_dirty_rather_than_clean(monkeypatch):
    """The pessimistic reading is the safe one: the point of recording the sha is to know whether
    a result can be reproduced, and "we could not tell" is not "yes".
    """
    monkeypatch.setattr(E.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    assert E.git_sha() == ("unknown", True)


def test_a_manifest_flushes_after_every_paper_so_a_crash_keeps_its_progress(tmp_path):
    manifest = E.RunManifest.create("dev", root=tmp_path)
    manifest.set_paper("585", {"n_candidates": 40})
    reloaded = E.RunManifest.load(manifest.path)
    assert reloaded.papers == {"585": {"n_candidates": 40}}
    assert reloaded.done_stems() == {"585"}


def test_resuming_a_run_keeps_the_original_start_time_and_notes_the_resume(tmp_path):
    first = E.RunManifest.create("dev", root=tmp_path, run_id="fixed-id")
    started = first.config["started_at"]
    first.set_paper("585", {"ok": True})
    second = E.RunManifest.create("dev", root=tmp_path, run_id="fixed-id")
    assert second.config["started_at"] == started
    assert "resumed_at" in second.config
    assert second.done_stems() == {"585"}          # resume set survives


def test_finishing_records_the_summary_separately_from_the_papers(tmp_path):
    """The loop reads *metrics* to score a run and the *manifest* to decide whether the run is
    admissible at all. Mixing them would let a run argue for its own admissibility in the same
    file it reports its score in.
    """
    manifest = E.RunManifest.create("dev", root=tmp_path)
    manifest.finish({"recall_absent_at_20": {"value": 0.31}})
    payload = json.loads((manifest.path / "manifest.json").read_text())
    assert set(payload) == {"config", "papers", "summary"}
    assert "finished_at" in payload["config"]


def test_the_environment_probe_is_small_enough_that_someone_reads_it():
    probe = E.probe_environment()
    assert set(probe) == {"python", "platform", "packages"}
    assert set(probe["packages"]) == {"numpy", "yaml"}


def test_a_file_hash_is_full_length_because_the_frozen_manifest_depends_on_it(tmp_path):
    """``short_hash`` is for cache keys; ``FROZEN`` needs no truncation."""
    path = tmp_path / "score.py"
    path.write_text("x = 1\n")
    assert len(E.file_sha256(path)) == 64
