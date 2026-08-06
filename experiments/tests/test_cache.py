"""Per-arm cache: registration, layering, and the isolation the ablations depend on."""
from __future__ import annotations

import json

import pytest

from experiments.common import cache as C


@pytest.fixture
def roots(tmp_path):
    return tmp_path / "primary", tmp_path / "mirror"


def make(stem="6", arm="a", private=(), roots=None, experiment="demo"):
    return C.ArmStageCache(stem, experiment=experiment, arm=arm, private_stages=private,
                           primary_root=roots[0], mirror_root=roots[1])


def test_baseline_stage_keys_resolve_without_registration():
    assert C.stage_filename("review") == "review.md"
    assert C.is_text_stage("review") and C.is_text_stage("paper_md")
    assert not C.is_text_stage("paper_structure")


def test_renamed_stage_still_answers_to_its_old_key():
    """``ocr`` became ``paper_md`` when conversion moved to MinerU.

    The alias is what stops a rename from orphaning every cached paper on disk and
    silently re-spending its API calls, so both spellings must resolve to one file.
    """
    from review_pipeline.infra.cache import canonical_stage

    assert canonical_stage("ocr") == "paper_md"
    assert C.stage_filename("ocr") == C.stage_filename("paper_md")
    assert C.is_text_stage("ocr")
    # A variant suffix survives the rename rather than being swallowed by it.
    assert canonical_stage("ocr@armX") == "paper_md@armX"


def test_register_stage_is_idempotent_but_rejects_conflicts():
    C.register_stage("t_demo", "t_demo.json")
    C.register_stage("t_demo", "t_demo.json")
    assert C.stage_filename("t_demo") == "t_demo.json"
    with pytest.raises(ValueError):
        C.register_stage("t_demo", "other.json")


def test_unknown_stage_raises_a_useful_error():
    with pytest.raises(KeyError, match="register_stage"):
        C.stage_filename("no_such_stage_xyz")


def test_round_trip_json_and_text(roots):
    cache = make(roots=roots)
    cache.save("paper_structure", {"sections": [{"title": "A"}]})
    cache.save("review", "# ICLR 2026 Paper Review\n")
    assert cache.load("paper_structure") == {"sections": [{"title": "A"}]}
    assert cache.load("review").startswith("# ICLR")
    assert cache.exists("review")


def test_shared_stages_are_visible_to_sibling_arms(roots):
    """This sharing is what makes an N-arm sweep cheaper than N full runs."""
    a = make(arm="a", private=("review",), roots=roots)
    b = make(arm="b", private=("review",), roots=roots)
    a.save("paper_structure", {"sections": []})          # shared stage
    assert b.exists("paper_structure")
    assert b.load("paper_structure") == {"sections": []}


def test_private_stages_are_isolated_between_arms(roots):
    """Without this, two arms silently read each other's reviews and measure nothing."""
    a = make(arm="a", private=("review",), roots=roots)
    b = make(arm="b", private=("review",), roots=roots)
    a.save("review", "arm A review")
    assert not b.exists("review")
    b.save("review", "arm B review")
    assert a.load("review") == "arm A review"
    assert b.load("review") == "arm B review"


def test_arms_of_different_experiments_never_collide(roots):
    a = make(experiment="one", arm="x", roots=roots)
    b = make(experiment="two", arm="x", roots=roots)
    a.save("paper_structure", {"who": "one"})
    assert not b.exists("paper_structure")


def test_different_papers_never_collide(roots):
    a = make(stem="6", roots=roots)
    b = make(stem="9", roots=roots)
    a.save("paper_structure", {"stem": "6"})
    assert not b.exists("paper_structure")


def test_mirror_survives_a_scratch_wipe(roots):
    """The durable mirror is why a /tmp wipe does not re-spend API calls."""
    import shutil
    cache = make(roots=roots)
    cache.save("paper_structure", {"sections": [1, 2]})
    shutil.rmtree(roots[0])
    revived = make(roots=roots)
    assert revived.exists("paper_structure")
    assert revived.load("paper_structure") == {"sections": [1, 2]}
    assert revived.path("paper_structure").exists()  # rehydrated the scratch layer


def test_invalidate_clears_both_layers(roots):
    cache = make(roots=roots)
    cache.save("paper_structure", {"a": 1})
    cache.invalidate("paper_structure")
    assert not cache.exists("paper_structure")


def test_mirror_is_json_even_for_text_stages(roots):
    cache = make(arm="a", private=("review",), roots=roots)
    cache.save("review", "some text")
    mirror = roots[1] / "demo" / "a" / "6" / "review.json"
    assert json.loads(mirror.read_text()) == "some text"


def test_writes_are_atomic(roots):
    cache = make(roots=roots)
    cache.save("paper_structure", {"a": 1})
    assert not list(cache.dir.glob("*.tmp"))


def test_satisfies_the_pipeline_stage_contract(roots):
    """PipelineModule.stage only calls exists/load/save; modules also touch .dir."""
    cache = make(roots=roots)
    for attr in ("exists", "load", "save", "dir", "path"):
        assert hasattr(cache, attr)
    assert cache.dir.is_dir()
