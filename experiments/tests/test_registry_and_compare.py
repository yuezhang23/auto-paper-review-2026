"""The registry (prior work → use case → arm) and the comparison collector."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from experiments import registry as R
from experiments.compare import charts


# ── registry ──────────────────────────────────────────────────────────────────────

def test_the_declarations_are_self_consistent():
    """`check()` is the registry's own invariant list — a package that does not exist, a
    slot left undeclared, or a deferral with no reason all show up here."""
    assert R.check() == []


def test_every_prior_work_names_a_pdf_and_declares_all_four_slots():
    root = Path(__file__).resolve().parents[2]
    for work in R.PRIOR_WORK:
        assert work.index.startswith("p") and work.index[1:].isdigit()
        assert work.pdf.startswith(work.index), (
            f"{work.pdf} should be prefixed with its paper index for a one-glance mapping")
        declared = {u.slot for u in work.uses}
        assert declared == set(R.SLOT_ORDER), (
            f"{work.index} must declare every slot, including the empty ones with a reason")
        for package in work.packages:
            assert (root / "experiments" / package).is_dir(), f"missing experiments/{package}"


def test_a_package_name_encodes_its_paper_and_its_slot():
    """`ls experiments/` is meant to be the matrix; that only holds if names carry both."""
    for work in R.PRIOR_WORK:
        for use in work.uses:
            if use.package:
                assert use.package.startswith(f"{work.index}_{use.slot.value}_"), use.package


def test_paper_indices_are_unique_and_ordered():
    indices = [w.index for w in R.PRIOR_WORK]
    assert indices == sorted(indices) and len(set(indices)) == len(indices)


def test_arm_ids_are_unique_and_every_origin_is_known():
    arms = R.all_arms()
    ids = [a.arm_id for a in arms]
    assert len(set(ids)) == len(ids)
    known = {w.index for w in R.PRIOR_WORK} | {"v0", "human"}
    assert all(a.origin in known for a in arms)


def test_the_reference_arms_are_v0_and_the_human_ceiling():
    """Neither comes from a paper, so neither may occupy a prior-work slot."""
    references = {a.arm_id for a in R.all_arms() if a.is_reference}
    assert references == {"v0_deepseek", "v0_kimi", "v0_qwen", "human_holdout"}
    assert R.BASE_ARM == "v0_deepseek"
    assert all(a.slot is not None for a in R.all_arms() if not a.is_reference)


def test_every_generation_slot_that_shipped_has_its_arms_registered():
    """A hybrid or external-baseline use is only real if its arms exist in the registry."""
    known = {a.arm_id for a in R.all_arms()}
    for work in R.PRIOR_WORK:
        for slot in (R.Slot.EXTERNAL_BASELINE, R.Slot.HYBRID_STAGE):
            use = work.use(slot)
            if use and use.built:
                assert use.arms, f"{work.index}/{use.info.number} is built but names no arm"
                assert set(use.arms) <= known, f"{work.index}: unregistered arm in {use.arms}"


def test_evaluation_slots_produce_harnesses_not_arms():
    """A metric or a score check measures arms; it must not smuggle one in."""
    arm_origins = {a.origin for a in R.all_arms() if not a.is_reference}
    for work, use in R.eval_packages():
        assert not use.arms, f"{use.package} is an eval harness but declares arms"
    assert arm_origins <= {w.index for w in R.PRIOR_WORK}


def test_a_paper_is_expected_to_fill_more_than_one_slot():
    """The organising claim of this layer. If it ever stops holding, the taxonomy is wrong."""
    multi = [w.index for w in R.PRIOR_WORK if sum(u.built for u in w.uses) > 1]
    assert multi, "no prior work is used more than once — the 2x2 is buying nothing"


def test_a_built_use_needs_a_package_and_an_unbuilt_one_needs_a_reason():
    ok = R.Use(R.Slot.REVIEW_METRIC, R.Status.SHIPPED, "x", package="p01_e1_issue_coverage")
    assert ok.built
    assert not R.Use(R.Slot.HYBRID_STAGE, R.Status.DEFERRED, "x", reason="y").built
    assert not R.Use(R.Slot.EXTERNAL_BASELINE, R.Status.NOT_APPLICABLE, "x", reason="y").built


def test_availability_requires_a_directory_except_for_the_human_ceiling():
    ghost = R.Arm("ghost", "Ghost", "p01", R.Slot.EXTERNAL_BASELINE,
                  Path("/nonexistent/path"))
    assert not ghost.available
    no_dir = R.Arm("ghost2", "Ghost2", "p01", R.Slot.EXTERNAL_BASELINE, None)
    assert not no_dir.available, "a missing directory means the run has not happened"
    human = R.Arm("h", "Human", "human", None, None, kind="human_holdout")
    assert human.available, "the human ceiling is reconstructed from the corpus"


def test_most_complete_prefers_the_fuller_run_not_the_later_name(tmp_path, monkeypatch):
    """A hand-named smoke run must not shadow a full one and shrink the comparison."""
    monkeypatch.setattr(R, "RESULTS_ROOT", tmp_path)
    full = tmp_path / "exp" / "aa-full" / "reviews"
    smoke = tmp_path / "exp" / "zz-smoke" / "reviews"
    full.mkdir(parents=True)
    smoke.mkdir(parents=True)
    for i in range(20):
        (full / f"{i}.md").write_text("x")
    (smoke / "1.md").write_text("x")
    assert R._most_complete("exp/*/reviews") == full


def test_most_complete_counts_markdown_and_json(tmp_path, monkeypatch):
    """Prose arms store .md, structured arms store .json; both are artifacts."""
    monkeypatch.setattr(R, "RESULTS_ROOT", tmp_path)
    md_run = tmp_path / "e" / "a" / "reviews"
    js_run = tmp_path / "e" / "b" / "reviews"
    md_run.mkdir(parents=True)
    js_run.mkdir(parents=True)
    for i in range(5):
        (md_run / f"{i}.md").write_text("x")
    (js_run / "0.json").write_text("{}")
    assert R._most_complete("e/*/reviews") == md_run


def test_no_superseded_trial_run_is_left_on_disk():
    """A 1-2 paper trial run beside the full one is a live hazard, not clutter.

    `cr-smoke` sorted after `cr-22`, so the arm lookup picked it and every downstream
    comparison silently narrowed to one paper. `_most_complete` makes that unlikely, but the
    trap only really closes when the subset directory is gone. Trials are recorded in
    experiments/TRIALS.md instead; the per-paper artifacts they paid for live in the
    harness caches and are reused by the full run.
    """
    import json

    results = Path(__file__).resolve().parents[1] / "results"
    if not results.is_dir():
        pytest.skip("no results on disk")

    offenders = []
    for experiment in sorted(p for p in results.iterdir() if p.is_dir()):
        runs = {}
        for run in sorted(p for p in experiment.iterdir() if p.is_dir()):
            manifest = run / "run.json"
            if not manifest.exists():
                continue
            try:
                corpus = json.loads(manifest.read_text())["config"]["corpus"]
            except (KeyError, ValueError, OSError):
                continue
            stems = frozenset(corpus.get("stems") or ())
            if stems:
                runs[run.name] = stems
        for name, stems in runs.items():
            bigger = [o for o, s in runs.items() if o != name and stems < s]
            if bigger:
                offenders.append(f"{experiment.name}/{name} ({len(stems)} papers) is a "
                                 f"strict subset of {', '.join(sorted(bigger))}")
    assert not offenders, (
        "superseded trial runs on disk — delete them and log the trial in "
        "experiments/TRIALS.md:\n  " + "\n  ".join(offenders))


def test_describe_maps_papers_to_packages_and_arms():
    text = R.describe()
    for work in R.PRIOR_WORK:
        assert work.pdf in text
        for package in work.packages:
            assert f"experiments/{package}/" in text
    assert "arms (systems that produce reviews)" in text
    assert "harnesses (they measure every arm above)" in text


def test_the_matrix_shows_every_paper_against_every_slot():
    text = R.matrix()
    for work in R.PRIOR_WORK:
        assert work.index in text
    for slot in R.SLOT_ORDER:
        assert R.SLOTS[slot].number in text
    assert "use case 1" in text and "use case 2" in text


# ── charts ────────────────────────────────────────────────────────────────────────

def test_categorical_colors_are_fixed_order_never_cycled():
    """An arm must keep its colour when another arm is added or filtered out."""
    assert charts._color(0) == charts.SERIES[0]
    assert charts._color(4) == charts.SERIES[4]
    # Past the palette we reuse the last slot rather than inventing a hue.
    assert charts._color(99) == charts.SERIES[-1]


def test_human_reference_is_never_a_categorical_hue():
    assert charts.HUMAN_INK not in charts.SERIES


def test_distribution_chart_renders(tmp_path):
    path = charts.distribution_by_arm(
        {"A": list(np.linspace(0.1, 0.4, 22)), "B": list(np.linspace(0.2, 0.5, 22))},
        title="t", ylabel="y", path=tmp_path / "d.png", as_percent=True)
    assert path.exists() and path.stat().st_size > 5000


def test_distribution_tolerates_an_empty_and_a_constant_series(tmp_path):
    path = charts.distribution_by_arm(
        {"empty": [], "constant": [0.3] * 22, "none": [None, None]},
        title="t", ylabel="y", path=tmp_path / "d2.png")
    assert path.exists()


def test_paired_delta_chart_renders(tmp_path):
    rows = [{"label": "A", "value": 0.05, "ci_low": 0.01, "ci_high": 0.09, "slot": 0},
            {"label": "B", "value": -0.01, "ci_low": -0.06, "ci_high": 0.04, "slot": 1},
            {"label": "C", "value": None}]
    assert charts.paired_deltas(rows, title="t", path=tmp_path / "p.png").exists()


def test_scatter_labels_every_point(tmp_path):
    """Identity is carried by labels, not colour — the palette fails all-pairs at 5 slots."""
    points = [{"label": "A", "x": 0.3, "y": 0.7}, {"label": "B", "x": 0.35, "y": 0.6},
              {"label": "C", "x": None, "y": None}]
    assert charts.alignment_vs_prediction(
        points, path=tmp_path / "s.png", majority=0.545, human_x=0.13).exists()


def test_rating_distribution_chart_renders(tmp_path):
    assert charts.rating_distributions(
        {"A": [6, 7, 5, 6, 7] * 4, "B": [4, 5, 5, 4, 6] * 4},
        [2, 3, 4, 3, 2] * 4, path=tmp_path / "r.png").exists()


def test_dimension_delta_chart_renders(tmp_path):
    deltas = {"A": {"originality": 1.2, "clarity_of_writing": -0.4},
              "B": {"originality": 0.6, "clarity_of_writing": 0.1}}
    labels = {"originality": "Originality", "clarity_of_writing": "Clarity"}
    assert charts.dimension_deltas(deltas, labels, path=tmp_path / "dd.png").exists()


def test_coverage_breakdown_renders(tmp_path):
    rows = [{"label": "A", "major": 0.3, "minor": 0.2,
             "major_counts": "(172)", "minor_counts": "(162)"}]
    assert charts.coverage_breakdown(rows, path=tmp_path / "cb.png").exists()
