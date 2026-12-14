"""The DeepReviewer novelty path, proven without a GPU.

The notebook is the only step that cannot run here, so everything on either side of it is
tested against a fixture in the real output format. If these pass, the Colab session only has
to produce the file — nothing downstream is left to discover afterwards.

The tests that matter most are the **parity** ones. Three things exist in two places by
necessity: the run contract (repo + vendored into the notebook), and the two prompt formatters
the adjudication stage needs before its inputs exist locally. If any of them drift, the two
judges silently stop reading the same prompt or checking the same contract — which is exactly
the confound this experiment is built to avoid.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from experiments.p01_e2_novelty_gate import bundle, gate as G, setting as S

PACKAGE = Path(__file__).resolve().parents[1] / "p01_e2_novelty_gate"
NOTEBOOK_DIR = PACKAGE / "notebook"
FIXTURE = PACKAGE / "testdata" / "fixture_novelty_run.json"


def _load(path: Path, name: str):
    """Import a notebook runner under an explicit module name.

    Not ``sys.path.insert`` + ``import runner``: there are two ``notebook/runner.py`` files
    in this tree — p01_g1's review runner and this one — and the plain import binds whichever
    test module was collected first for *both* of them, so the other silently tests the wrong
    file.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = _load(NOTEBOOK_DIR / "runner.py", "novelty_gate_runner")


@pytest.fixture(scope="module")
def envelope():
    if not FIXTURE.exists():
        pytest.skip("fixture not built")
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


# ── contract ──────────────────────────────────────────────────────────────────────

def test_fixture_satisfies_the_contract(envelope):
    assert bundle.validate(envelope) == []


def test_notebook_validator_matches_the_repo_validator(envelope):
    """The notebook vendors validate(); the two must not drift or Colab checks the wrong thing."""
    assert runner.validate(envelope) == bundle.validate(envelope)
    assert runner.SCHEMA_VERSION == bundle.SCHEMA_VERSION
    assert runner.BUNDLE_VERSION == bundle.BUNDLE_VERSION
    assert runner.STAGES == bundle.STAGES


def test_validator_rejects_the_failure_modes_that_actually_happen(envelope):
    assert bundle.validate({"schema": "wrong"})

    stale = json.loads(json.dumps(envelope))
    stale["config"]["bundle_version"] = "novelty-bundle/0"
    assert any("old bundle" in p for p in bundle.validate(stale))

    # `ok` without verdicts is the one that would corrupt results rather than fail loudly.
    lying = json.loads(json.dumps(envelope))
    lying["papers"]["6"]["status"] = "ok"
    assert any("stage 'adjudicate' is" in p for p in bundle.validate(lying))

    no_ids = json.loads(json.dumps(envelope))
    no_ids["papers"]["505"]["candidate_ids_shown"] = None
    assert any("candidate_ids_shown" in p for p in bundle.validate(no_ids))

    missing_sha = json.loads(json.dumps(envelope))
    missing_sha["config"]["corpus"].pop("markdown_sha256")
    assert any("markdown_sha256" in p for p in bundle.validate(missing_sha))


def test_a_partial_paper_is_valid_and_a_bad_stage_status_is_not(envelope):
    """Losing one stage must degrade the paper, not invalidate the whole run."""
    assert bundle.validate(envelope) == []           # the fixture's paper 6 is `partial`
    broken = json.loads(json.dumps(envelope))
    broken["papers"]["6"]["stages"]["adjudicate"]["status"] = "weird"
    assert any("status 'weird' invalid" in p for p in bundle.validate(broken))


def test_corpus_mismatch_is_detected(envelope):
    """Running a different corpus would silently poison every comparison downstream."""
    local = {"markdown_sha256": dict(envelope["config"]["corpus"]["markdown_sha256"])}
    assert bundle.compare_corpus(local, envelope["config"]["corpus"]) == []
    local["markdown_sha256"]["505"] = "0" * 64
    problems = bundle.compare_corpus(local, envelope["config"]["corpus"])
    assert problems and "differs" in problems[0]


# ── the prompts the notebook ships ────────────────────────────────────────────────

def test_the_tool_sentence_is_replaced_not_the_prompt(envelope):
    """The two judges must read the same instruction apart from how they answer."""
    stages = bundle.stage_prompts()
    assert stages["claims"]["system"] == G.CLAIMS_SYSTEM
    assert stages["adjudicate"]["system"] == G.ADJUDICATE_SYSTEM
    assert stages["setting"]["system"] == S.SYSTEM
    for stage in stages.values():
        assert "tool" not in stage["user_template"]
    # Everything else about the template survives, placeholders included.
    assert "{candidates}" in stages["adjudicate"]["user_template"]
    assert "exactly one verdict per\nclaim id" in stages["adjudicate"]["user_template"]


def test_a_reworded_user_template_fails_loudly():
    """Silently failing to strip the tool sentence would tell an open-weight model to call a
    tool it does not have — and nothing downstream would look wrong."""
    with pytest.raises(AssertionError, match="no longer ends with"):
        bundle._detooled("Paper: {title}\n\nSomething else entirely.", "claims")


def test_json_instruction_states_every_enum_and_bound():
    """A model with no schema interface only knows what the text says."""
    text = bundle.json_instruction(bundle.ADJUDICATE_TOOL)
    for verdict in ("supported", "partially_overlapping", "substantially_overlapped",
                    "unclear"):
        assert f'"{verdict}"' in text
    assert "at most 3" in text            # comparisons maxItems, the token-budget guard
    assert "verdicts, background_only, pool_adequacy" in text
    assert json.loads(text.split("Shape:\n", 1)[1])["verdicts"][0]["claim_id"] == "..."


def test_claims_instruction_carries_the_three_claim_cap():
    text = bundle.json_instruction(bundle.CLAIMS_TOOL)
    assert "1-3 items" in text


# ── parity between the runner's formatters and the repo's ─────────────────────────

def test_format_setting_is_byte_identical_to_the_repo(envelope):
    parsed = envelope["papers"]["505"]["stages"]["setting"]["parsed"]
    assert runner.format_setting(runner.normalize_setting(parsed)) == \
        S.format_setting(S.normalize(parsed))
    assert runner.format_setting({}) == S.format_setting({})


def test_format_claims_is_byte_identical_to_the_repo(envelope):
    parsed = envelope["papers"]["505"]["stages"]["claims"]["parsed"]
    numbered = runner.number_claims(parsed)
    assert [c["claim_id"] for c in numbered] == ["C01", "C02"]
    assert runner.format_claims(numbered) == G.format_claims(numbered)


def test_the_model_never_assigns_claim_ids():
    """Ids come from our code in both paths; a model that invents them produces duplicates.

    Including when a claim is dropped for having no text — the runner leaves the same gap
    ``gate.normalize_claims`` leaves, because the ids only have to agree between the prompt
    and the answer, and the two paths agreeing with *each other* is what matters here.
    """
    class _FakePaper:
        stem = "1"
        title = "t"

        def markdown(self):
            return ""

        def abstract(self):
            return ""

        def body_text(self):
            return ""

    raw = {"claims": [{"claim": "first", "claim_id": "XYZ"},
                      {"claim": "  "},                     # dropped: no claim text
                      {"claim": "second", "claim_id": "XYZ"}]}
    numbered = runner.number_claims(raw)
    assert [c["claim_id"] for c in numbered] == ["C01", "C03"]
    assert [c["claim_id"] for c in G.normalize_claims(raw, _FakePaper())["claims"]] == \
        [c["claim_id"] for c in numbered]


# ── digging JSON out of a prose model ─────────────────────────────────────────────

@pytest.mark.parametrize("text,expected", [
    ('{"a": 1}', {"a": 1}),
    ('```json\n{"a": 1}\n```', {"a": 1}),
    ('```\n{"a": 1}\n```', {"a": 1}),
    ('Here is my assessment.\n\n<review>\n{"a": 1}\n</review>', {"a": 1}),
    ('{"a": 1}\n{"a": 2}', {"a": 1}),                  # trailing second object
    ('{"a": "a } brace in a string"}', {"a": "a } brace in a string"}),
    ('{"a": "an escaped \\" quote"}', {"a": 'an escaped " quote'}),
    ('prose only', None),
    ('', None),
    (None, None),
])
def test_extract_json_survives_the_wrappings_that_actually_arrive(text, expected):
    assert runner.extract_json(text) == expected


def test_a_truncated_object_is_not_half_recovered():
    """Half an answer cached is worse than none: the caller must retry."""
    assert runner.extract_json('{"verdicts": [{"claim_id": "C01", "comparisons": [{"cand') is None


def test_leading_junk_object_is_skipped_for_the_first_valid_one():
    assert runner.extract_json("{not json} then {\"a\": 1}") == {"a": 1}


# ── fitting the prompt into the window ────────────────────────────────────────────

class FakeTokenizer:
    def encode(self, text):
        return text.split()

    def decode(self, tokens):
        return " ".join(tokens)


def test_candidates_are_dropped_whole_and_from_the_tail():
    blocks = [f"[P{i:02d}] " + "word " * 20 for i in range(1, 6)]
    ids = [f"P{i:02d}" for i in range(1, 6)]
    text, shown, dropped = runner.fit_candidates(blocks, ids, FakeTokenizer(), 70)
    assert dropped and shown == ["P01", "P02", "P03"]
    assert text.count("[P") == 3                      # no candidate is half-rendered
    assert all(cid in text for cid in shown)
    assert "P04" not in text and "P05" not in text


def test_at_least_one_candidate_is_always_shown():
    """A pool trimmed to nothing and an empty pool must not look the same to the judge."""
    long_block = "[P01] " + "word " * 500
    _, shown, _ = runner.fit_candidates([long_block], ["P01"], FakeTokenizer(), 10)
    assert shown == ["P01"]


def test_an_empty_pool_says_so():
    text, shown, dropped = runner.fit_candidates([], [], FakeTokenizer(), 100)
    assert shown == [] and not dropped
    assert "no candidate prior work" in text


def test_adjudication_prompt_is_skipped_when_an_earlier_stage_failed():
    bundle_stub = {"stages": bundle.stage_prompts(),
                   "papers": {"1": {"title": "t", "candidate_blocks": [], "candidate_ids": [],
                                    "cutoff": "2025-10-08", "setting_context": "s",
                                    "claim_context": "c"}}}
    assert runner.build_prompt(bundle_stub, "1", "adjudicate", {}, FakeTokenizer(), 500) is None
    state = {"setting_normalized": {"task": "t"}, "claims_numbered": []}
    assert runner.build_prompt(bundle_stub, "1", "adjudicate", state, FakeTokenizer(),
                               500) is None


def test_the_prompt_carries_the_schema_instruction():
    bundle_stub = {"stages": bundle.stage_prompts(),
                   "papers": {"1": {"title": "t", "setting_context": "some experiments text",
                                    "claim_context": "c", "candidate_blocks": [],
                                    "candidate_ids": [], "cutoff": "2025-10-08"}}}
    prompt = runner.build_prompt(bundle_stub, "1", "setting", {}, FakeTokenizer(), 5000)
    assert prompt["system"] == S.SYSTEM
    assert prompt["user"].endswith(bundle.json_instruction(bundle.SETTING_TOOL))
    assert not prompt["input_truncated"]


# ── ingest: the notebook generated, this adjudicates ──────────────────────────────

@pytest.fixture(scope="module")
def ingested(envelope):
    from experiments.common.corpus import load_corpus
    from experiments.p01_e2_novelty_gate import ingest

    corpus = load_corpus(ids=["505"])
    if not len(corpus):
        pytest.skip("paper 505 is not in the local corpus")
    pool_path = (Path(__file__).resolve().parents[1] / "results" / "p01_e2_novelty_gate"
                 / "pool" / "505.json")
    if not pool_path.exists():
        pytest.skip("no cached candidate pool for 505")
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    return ingest.build_record(corpus.by_stem("505"), envelope["papers"]["505"], pool,
                               claims_source="model",
                               judge={"arm": "test", "model_id": "x"})


def test_ingest_produces_a_gate_record_the_rest_of_the_package_reads(ingested):
    assert set(ingested) >= {"stem", "title", "setting", "pool", "candidates", "claims",
                             "verdicts", "support", "prompt_versions", "judge"}
    from experiments.p01_e2_novelty_gate import PROMPT_VERSIONS
    assert ingested["prompt_versions"] == PROMPT_VERSIONS   # so run.py's staleness check passes


def test_the_conservative_repair_still_applies_to_the_second_judge(ingested):
    """C02 cited P99, which is not in the pool. The citation is dropped, and an overlap
    verdict with nothing comparable left to point at becomes `unclear` — never `supported`."""
    by_id = {v["claim_id"]: v for v in ingested["verdicts"]["verdicts"]}
    assert by_id["C02"]["verdict"] == "unclear"
    assert by_id["C02"]["comparisons"] == []
    repairs = ingested["verdicts"]["repairs"]
    assert repairs["hallucinated_candidate"] == 1
    assert repairs["downgraded_unsupported_overlap"] == 1
    assert by_id["C01"]["verdict"] == "supported"        # a real comparable was examined


def test_support_excludes_unclear_from_both_sides(ingested):
    support = ingested["support"]
    assert support["n_claims"] == 2 and support["n_decided"] == 1
    assert support["novelty_support"] == 1.0             # 1 supported / 1 decided
    assert support["counts"]["unclear"] == 1


def test_the_record_says_what_this_judge_could_not_see(ingested):
    """It read 20 of the pool's 23 candidates. A comparison that ignored that would credit a
    thinner pool's verdicts as if they rested on the same evidence."""
    assert ingested["support"]["n_candidates"] == 20
    assert ingested["pool"]["n_kept"] == 20
    assert ingested["pool"]["n_withheld_for_context"] == 3
    assert {c["candidate_id"] for c in ingested["candidates"]} == \
        set(ingested["support"] and [f"P{i:02d}" for i in range(1, 21)])


def test_claim_quotes_are_verified_against_the_paper(ingested):
    """Same protocol-health check the API judge gets: a paraphrasing extractor shows up here."""
    claims = ingested["claims"]["claims"]
    assert claims[0]["quote_verified"] is True           # a real sentence from 505.md
    assert claims[1]["quote_verified"] is False          # invented for the fixture
    assert ingested["claims"]["quote_verified_rate"] == 0.5


def test_a_paper_with_no_parseable_verdicts_is_skipped_not_invented(envelope):
    from experiments.p01_e2_novelty_gate import ingest
    record = ingest.build_record(object(), envelope["papers"]["6"], {"candidates": []},
                                 claims_source="model", judge={})
    assert record is None


def test_claim_level_agreement_is_reported_only_when_it_means_something():
    """A per-claim rate needs both judges to have adjudicated the *same* claim ids.

    In the default mode each extracts its own, so `C01` is a different claim on each side and
    an agreement rate would be a number about nothing. Only `--claims-from-gate` earns one.
    """
    from experiments.p01_e2_novelty_gate import ingest

    api = ingest._cached_api_gate("505")
    if not api.get("verdicts", {}).get("verdicts"):
        pytest.skip("no cached API gate record for 505")

    theirs = api["verdicts"]["verdicts"]
    flipped = json.loads(json.dumps(theirs))
    flipped[0]["verdict"] = ("unclear" if theirs[0]["verdict"] != "unclear"
                             else "substantially_overlapped")
    records = {"505": {"support": api["support"], "verdicts": {"verdicts": flipped}}}

    unpaired = ingest.compare_judges(records, "model")
    assert unpaired["claim_level"] is None
    assert "only paper-level quantities are comparable" in unpaired["note"]

    paired = ingest.compare_judges(records, "api_judge_gate")
    level = paired["claim_level"]
    assert level["n_claims"] == len(theirs)
    assert level["n_agree"] == len(theirs) - 1
    assert level["disagreements"][0]["claim_id"] == theirs[0]["claim_id"]
    assert level["disagreements"][0]["api"] == theirs[0]["verdict"]


# ── notebook build ────────────────────────────────────────────────────────────────

def test_notebook_is_regenerable_and_current():
    from experiments.p01_e2_novelty_gate import build_notebook as B
    assert B.main(["--check"]) == 0, "notebook is stale; run build_notebook"


def test_notebook_embeds_the_runner_verbatim():
    from experiments.p01_e2_novelty_gate import build_notebook as B

    nb = json.loads(B.NOTEBOOK_PATH.read_text(encoding="utf-8"))
    source = "".join(c for cell in nb["cells"] for c in cell["source"])
    assert "%%writefile runner.py" in source
    assert B.RUNNER_PATH.read_text(encoding="utf-8").strip() in source


def test_notebook_surfaces_the_licence_and_the_thin_pool_caveat():
    """Both are easy to drop in a refactor and both would make the results misleading."""
    import re

    from experiments.p01_e2_novelty_gate import build_notebook as B

    source = "".join(c for cell in json.loads(B.NOTEBOOK_PATH.read_text())["cells"]
                     for c in cell["source"])
    flat = re.sub(r"[\s>*`]+", " ", source).lower()
    assert "forbid use for official peer review" in flat
    assert "the api judge sees a larger pool than this one does" in flat
    assert "it does not adjudicate" in flat
