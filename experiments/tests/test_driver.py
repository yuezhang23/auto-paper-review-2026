"""Driver: the baseline contract, module swapping, failure isolation, resume.

The pipeline itself is never invoked here — these use fakes so the suite stays offline.
The one test that touches the real baseline is the contract assertion, which is the whole
point: it must fail if ``ReviewPipeline`` or ``PipelineContext`` drifts.
"""
from __future__ import annotations

import pytest

from experiments.common import driver as D
from experiments.common.corpus import PaperRecord


def paper(stem: str, path=None) -> PaperRecord:
    return PaperRecord(stem=stem, paper_id=f"oid-{stem}", title=f"Paper {stem}",
                       decision="Reject", accepted=False, average_rating=3.0,
                       markdown_path=path)


ARM = D.ArmSpec(experiment="demo", name="baseline", params={"agents": []}, calls_per_paper=2)


def test_contract_holds_against_the_real_baseline():
    pytest.importorskip("review_pipeline.modules.orchestrator",
                        reason="baseline pipeline not importable")
    D.assert_pipeline_contract()  # must not raise


def test_fingerprint_tracks_params_and_env():
    a = D.ArmSpec("demo", "x", params={"k": 1})
    b = D.ArmSpec("demo", "x", params={"k": 2})
    c = D.ArmSpec("demo", "x", params={"k": 1}, env={"LLM_REVIEW_MODEL": "other"})
    assert a.fingerprint() != b.fingerprint() != c.fingerprint()
    assert a.fingerprint() == D.ArmSpec("demo", "x", params={"k": 1}).fingerprint()


def test_arm_environment_applies_and_restores(monkeypatch):
    import os
    monkeypatch.setenv("KEEP_ME", "original")
    monkeypatch.delenv("BRAND_NEW", raising=False)
    arm = D.ArmSpec("demo", "x", env={"KEEP_ME": "patched", "BRAND_NEW": "yes"})
    with D.arm_environment(arm):
        assert os.environ["KEEP_ME"] == "patched"
        assert os.environ["BRAND_NEW"] == "yes"
    assert os.environ["KEEP_ME"] == "original"
    assert "BRAND_NEW" not in os.environ


def test_arm_environment_restores_after_an_exception(monkeypatch):
    import os
    monkeypatch.setenv("KEEP_ME", "original")
    with pytest.raises(RuntimeError):
        with D.arm_environment(D.ArmSpec("demo", "x", env={"KEEP_ME": "patched"})):
            raise RuntimeError("boom")
    assert os.environ["KEEP_ME"] == "original"


def test_build_pipeline_swaps_the_requested_slot(monkeypatch):
    class FakePipeline:
        def __init__(self, ctx):
            self.ctx = ctx
            for slot in D.PIPELINE_SLOTS:
                setattr(self, slot, f"stock-{slot}")

    import review_pipeline.modules.orchestrator as orch
    monkeypatch.setattr(orch, "ReviewPipeline", FakePipeline)

    arm = D.ArmSpec("demo", "swapped",
                    module_overrides={"target_understanding": lambda: "SWAPPED"})
    pipeline = D.build_pipeline(object(), arm)
    assert pipeline.target_understanding == "SWAPPED"
    assert pipeline.markdown == "stock-markdown"  # untouched slots stay stock


def test_build_pipeline_rejects_an_unknown_slot(monkeypatch):
    class FakePipeline:
        def __init__(self, ctx): pass
    import review_pipeline.modules.orchestrator as orch
    monkeypatch.setattr(orch, "ReviewPipeline", FakePipeline)
    arm = D.ArmSpec("demo", "bad", module_overrides={"not_a_slot": lambda: None})
    with pytest.raises(KeyError, match="unknown pipeline slot"):
        D.build_pipeline(object(), arm)


def test_run_paper_converts_a_crash_into_an_outcome(monkeypatch):
    monkeypatch.setattr(D, "build_context", lambda *a, **k: object())
    monkeypatch.setattr(D, "build_pipeline", lambda *a, **k: _Boom())
    outcome = D.run_paper(paper("6"), ARM, clients=None, retries=1)
    assert outcome.ok is False
    assert "ValueError: kaboom" in outcome.error
    assert "kaboom" in outcome.traceback


def test_run_paper_retries_a_transient_failure(monkeypatch):
    """The workhorse model intermittently emits unparseable tool-call JSON."""
    import json
    calls = {"n": 0}

    class _FlakyThenFine:
        def run(self):
            calls["n"] += 1
            if calls["n"] == 1:
                raise json.JSONDecodeError("Expecting ':' delimiter", "{}", 2118)
            return {"mode": "review", "output_md": "# review"}

    monkeypatch.setattr(D, "build_context", lambda p, *a, **k: _FakeCtx(p.stem))
    monkeypatch.setattr(D, "build_pipeline", lambda ctx, arm: _FlakyThenFine())

    outcome = D.run_paper(paper("14"), ARM, clients=None, retries=2)
    assert outcome.ok is True
    assert calls["n"] == 2
    assert "recovered after 2 attempts" in outcome.error


def test_retry_does_not_repeat_force_rerun(monkeypatch):
    """force_rerun on a retry would throw away the stages that already succeeded."""
    seen: list[bool] = []

    def fake_build_context(p, arm, clients, *, force_rerun=False, cache_roots=(None, None)):
        seen.append(force_rerun)
        return _FakeCtx(p.stem)

    monkeypatch.setattr(D, "build_context", fake_build_context)
    monkeypatch.setattr(D, "build_pipeline", lambda ctx, arm: _Boom())
    D.run_paper(paper("6"), ARM, clients=None, force_rerun=True, retries=3)
    assert seen == [True, False, False]


def test_all_retries_exhausted_reports_every_attempt(monkeypatch):
    monkeypatch.setattr(D, "build_context", lambda p, *a, **k: _FakeCtx(p.stem))
    monkeypatch.setattr(D, "build_pipeline", lambda ctx, arm: _Boom())
    outcome = D.run_paper(paper("6"), ARM, clients=None, retries=3)
    assert outcome.ok is False
    assert outcome.error.count("kaboom") == 3


class _Boom:
    def run(self):
        raise ValueError("kaboom")


class _Fine:
    def run(self):
        return {"mode": "review", "output_md": "# review"}


class _FakeCtx:
    """Stands in for PipelineContext: the driver reads ``.data`` off it after a run."""

    def __init__(self, stem: str):
        self.stem = stem
        self.data = {"paper_md": f"markdown for {stem}"}


def test_run_corpus_isolates_failures_and_still_returns_the_rest(monkeypatch):
    monkeypatch.setattr(D, "assert_pipeline_contract", lambda: None)
    monkeypatch.setattr(D, "build_context", lambda p, *a, **k: _FakeCtx(p.stem))
    monkeypatch.setattr(D, "build_pipeline",
                        lambda ctx, arm: _Boom() if ctx.stem == "9" else _Fine())

    papers = [paper("6"), paper("9"), paper("14")]
    seen = []
    outcomes = D.run_corpus(papers, ARM, clients=object(), workers=1, on_result=seen.append)

    assert set(outcomes) == {"6", "9", "14"}
    assert outcomes["9"].ok is False and "kaboom" in outcomes["9"].error
    assert outcomes["6"].ok is True and outcomes["14"].ok is True
    assert outcomes["6"].data["paper_md"] == "markdown for 6"
    assert len(seen) == 3


def test_run_corpus_honours_the_resume_set(monkeypatch):
    monkeypatch.setattr(D, "assert_pipeline_contract", lambda: None)
    monkeypatch.setattr(D, "run_paper",
                        lambda p, *a, **k: D.PaperOutcome(p.stem, ok=True))
    outcomes = D.run_corpus([paper("6"), paper("9")], ARM, clients=object(),
                            workers=1, skip={"6"})
    assert set(outcomes) == {"9"}


def test_run_corpus_with_nothing_to_do_makes_no_clients(monkeypatch):
    monkeypatch.setattr(D, "assert_pipeline_contract", lambda: None)
    monkeypatch.setattr(D, "build_clients",
                        lambda arm: pytest.fail("must not build clients for an empty run"))
    assert D.run_corpus([paper("6")], ARM, workers=1, skip={"6"}) == {}


def test_cost_estimate_scales_with_arms_and_papers(tmp_path):
    md = tmp_path / "6.md"
    md.write_text("x" * 40_000, encoding="utf-8")
    papers = [paper("6", md), paper("9", md)]
    arms = [D.ArmSpec("demo", "a", calls_per_paper=2), D.ArmSpec("demo", "b", calls_per_paper=3)]
    est = D.estimate_cost(papers, arms)
    assert est["papers"] == 2
    assert est["total_calls"] == 2 * 2 + 2 * 3
    assert est["approx_input_tokens"] == pytest.approx(10 * 10_000, rel=0.01)


def test_cost_estimate_excludes_skipped_papers(tmp_path):
    md = tmp_path / "6.md"
    md.write_text("x" * 400, encoding="utf-8")
    est = D.estimate_cost([paper("6", md), paper("9", md)],
                          [D.ArmSpec("demo", "a", calls_per_paper=2)], skip={"6"})
    assert est["papers"] == 1 and est["skipped"] == 1 and est["total_calls"] == 2
