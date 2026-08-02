"""The DeepReviewer path, proven without a GPU.

The notebook is the only step that cannot run here, so everything on either side of it is
tested against a fixture in the real output format. If these pass, the Colab session only
has to produce the file — nothing downstream is left to discover afterwards.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from experiments.p01_g1_deepreviewer_model import adapter, contract

NOTEBOOK_DIR = Path(__file__).resolve().parents[1] / "p01_g1_deepreviewer_model" / "notebook"
FIXTURE = Path(__file__).resolve().parents[1] / "p01_g1_deepreviewer_model" / "testdata" / "fixture_run.json"

sys.path.insert(0, str(NOTEBOOK_DIR))
import runner  # noqa: E402  (vendored GPU-side module, imported by path)


@pytest.fixture(scope="module")
def envelope():
    if not FIXTURE.exists():
        pytest.skip("fixture not built")
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


# ── contract ──────────────────────────────────────────────────────────────────────

def test_fixture_satisfies_the_contract(envelope):
    assert contract.validate(envelope) == []


def test_notebook_validator_matches_the_repo_validator(envelope):
    """The notebook vendors validate(); the two must not drift or Colab checks the wrong thing."""
    assert runner.validate(envelope) == contract.validate(envelope)
    assert runner.SCHEMA_VERSION == contract.SCHEMA_VERSION


def test_validator_rejects_the_failure_modes_that_actually_happen(envelope):
    assert contract.validate({"schema": "wrong"})
    missing_sha = json.loads(json.dumps(envelope))
    missing_sha["config"]["corpus"].pop("markdown_sha256")
    assert any("markdown_sha256" in p for p in contract.validate(missing_sha))
    empty = json.loads(json.dumps(envelope))
    empty["papers"]["6"]["raw_text"] = ""
    assert any("raw_text is empty" in p for p in contract.validate(empty))
    bad_status = json.loads(json.dumps(envelope))
    bad_status["papers"]["6"]["status"] = "weird"
    assert any("status" in p for p in contract.validate(bad_status))


def test_corpus_mismatch_is_detected(envelope):
    """Running a different corpus would silently poison every comparison downstream."""
    local = {"markdown_sha256": dict(envelope["config"]["corpus"]["markdown_sha256"])}
    assert contract.compare_corpus(local, envelope["config"]["corpus"]) == []
    local["markdown_sha256"]["6"] = "0" * 64
    problems = contract.compare_corpus(local, envelope["config"]["corpus"])
    assert problems and "differs" in problems[0]


# ── generation parsing (the notebook side) ────────────────────────────────────────

def test_parse_extracts_reviewers_meta_and_decision(envelope):
    parsed = envelope["papers"]["585"]["parsed"]
    assert len(parsed["reviews"]) == 2
    assert parsed["meta_review"]["rating"] == 4.0
    assert parsed["decision"] == "Reject"


def test_parse_survives_a_truncated_generation():
    """A cut-off generation must degrade to fewer fields, never raise."""
    parsed = runner.parse_review("<review><summary>Half a rev")
    assert parsed["reviews"] == [] and parsed["meta_review"] is None


def test_parse_of_empty_text_is_empty():
    assert runner.parse_review("") == {"reviews": [], "meta_review": None, "decision": None}


def test_truncation_cuts_the_references_tail_first():
    class FakeTokenizer:
        def encode(self, text): return text.split()
        def decode(self, tokens): return " ".join(tokens)

    body = "word " * 100
    md = f"## 1 INTRODUCTION\n{body}\n## REFERENCES\n" + "citation " * 500
    out = runner.truncate_paper(md, FakeTokenizer(), 10_000)
    assert out["input_truncated"] and "citation" not in out["text"]
    assert out["strategy"] == "drop_refs_appendix"


def test_truncation_head_truncates_when_still_too_long():
    class FakeTokenizer:
        def encode(self, text): return text.split()
        def decode(self, tokens): return " ".join(tokens)

    out = runner.truncate_paper("word " * 5000, FakeTokenizer(), 100)
    assert out["input_tokens"] == 100 and out["strategy"] == "drop_refs_appendix_then_head"


# ── adapter (the local side) ──────────────────────────────────────────────────────

def test_adapter_produces_our_review_shape(envelope):
    payload = adapter.adapt_paper(envelope["papers"]["585"])
    review = payload["review"]
    assert set(review) >= {"summary", "strengths", "weaknesses", "questions",
                           "rating", "confidence", "ethics_flag"}
    assert review["rating"] == 4
    assert payload["rating_raw"] == 4.0        # unrounded, so rating MAE is not distorted
    assert any("n-gram overlap baseline" in w for w in review["weaknesses"])


def test_adapter_renders_through_the_baseline_formatter(envelope):
    """Every arm must look identical to the coverage judge, or format becomes a confound."""
    from experiments.common.review_md import parse_review_markdown, render_review_markdown

    review = adapter.adapt_paper(envelope["papers"]["6"])["review"]
    assert parse_review_markdown(render_review_markdown(review)) is not None


def test_every_fallback_is_recorded(envelope):
    """A defaulted field and a model-provided one must be distinguishable afterwards."""
    payload = adapter.adapt_paper(envelope["papers"]["6"])
    notes = payload["mapping_notes"]
    assert any("confidence" in n for n in notes)
    assert any("limitations" in n for n in notes)
    assert payload["review"]["limitations_and_societal_impact"] == ""   # never fabricated


def test_adapter_falls_back_to_the_reviewer_union_without_a_meta_review():
    parsed = {"reviews": [
        {"reviewer_id": 1, "summary": "S1", "weaknesses": "- Missing baseline.", "rating": 4},
        {"reviewer_id": 2, "summary": "S2", "weaknesses": "- Missing baseline.\n- Too slow.",
         "rating": 6},
    ], "meta_review": None, "decision": None}
    review, notes = adapter.to_ilcr_review(parsed)
    assert review["rating"] == 5                       # mean of 4 and 6
    assert len(review["weaknesses"]) == 2              # near-duplicate collapsed
    assert any("unioned across" in n for n in notes)


def test_adapter_marks_a_failed_generation_rather_than_inventing_one():
    payload = adapter.adapt_paper({"stem": "1", "status": "oom"})
    assert payload["review"] is None and payload["status"] == "oom"


def test_adapter_defaults_a_missing_rating_and_says_so():
    review, notes = adapter.to_ilcr_review({"reviews": [], "meta_review": None})
    assert review["rating"] == 5
    assert any("defaulted to 5" in n for n in notes)


# ── notebook build ────────────────────────────────────────────────────────────────

def test_notebook_is_regenerable_and_current():
    from experiments.p01_g1_deepreviewer_model import build_notebook as B
    assert B.main(["--check"]) == 0, "notebook is stale; run build_notebook"


def test_notebook_embeds_the_runner_verbatim():
    from experiments.p01_g1_deepreviewer_model import build_notebook as B

    nb = json.loads(B.NOTEBOOK_PATH.read_text(encoding="utf-8"))
    source = "".join(c for cell in nb["cells"] for c in cell["source"])
    runner_src = B.RUNNER_PATH.read_text(encoding="utf-8")
    assert "%%writefile runner.py" in source
    assert runner_src.strip() in source


def test_notebook_surfaces_the_licence_and_the_truncation_caveat():
    """Both are easy to drop in a refactor and both would make the results misleading."""
    import re

    from experiments.p01_g1_deepreviewer_model import build_notebook as B

    source = "".join(c for cell in json.loads(B.NOTEBOOK_PATH.read_text())["cells"]
                     for c in cell["source"])
    # Prose is wrapped and markdown-quoted, so compare on collapsed whitespace.
    flat = re.sub(r"[\s>*]+", " ", source).lower()
    assert "forbid use for official peer review" in flat
    assert "every paper is truncated" in flat
