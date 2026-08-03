"""Source-agreement ranking: cluster repair, source counting, tie-breaking.

The ranking is the whole output, and every one of these failures would produce a table that
looks fine and is wrong — a phantom source, a double-counted arm, a dropped concern, or a
human-backed row sorted below an AI-only one. None of it needs an LLM.
"""
from __future__ import annotations

import pytest

from experiments.p01_e1_issue_coverage import consensus as CN
from experiments.common.corpus import HumanReview, PaperRecord


def _review(label: str) -> HumanReview:
    return HumanReview(label=label, review_id=f"r{label}", summary="s", strengths="",
                       weaknesses="w", questions="", rating=5.0, confidence=3.0,
                       soundness=None, presentation=None, contribution=None)


def _paper(n_reviewers: int = 3) -> PaperRecord:
    return PaperRecord(
        stem="1", paper_id="p1", title="A paper", decision="Reject", accepted=False,
        average_rating=4.0, markdown_path=None,
        human_reviews=tuple(_review(f"R{i}") for i in range(1, n_reviewers + 1)),
    )


ISSUES = {
    "issues": [
        {"issue_id": "I01", "statement": "No n-gram baseline.", "detail": "d",
         "severity": "major", "category": "experiments", "raised_by": ["R1", "R2"],
         "quotes": [{"reviewer": "R1", "text": "no n-gram baseline", "verified": True}]},
        {"issue_id": "I02", "statement": "Lemma 3.1 assumes i.i.d.", "detail": "d",
         "severity": "minor", "category": "soundness", "raised_by": ["R3"], "quotes": []},
    ]
}


def _coverage(arm: str, covered: list[str], extras: list[tuple[str, str]]) -> dict:
    return {
        "1": {
            "stem": "1", "arm": arm, "status": "ok",
            "judgements": [
                {"issue_id": i["issue_id"], "label": 1 if i["issue_id"] in covered else 0,
                 "reason": "r", "evidence_span": "quoted span" if i["issue_id"] in covered else "",
                 "evidence_verified": True}
                for i in ISSUES["issues"]
            ],
            "reverse": {"mappings": [
                {"ai_item_id": item_id, "text": text, "reason": "r",
                 "matched_issue_id": "", "extra_kind": "plausible_new_concern"}
                for item_id, text in extras
            ]},
        }
    }


# ── cross-arm identity for AI-only concerns ───────────────────────────────────────

def test_extras_are_relabelled_globally_across_arms():
    """Per-arm A-numbering collides; the global labels must not."""
    cov = {"a": _coverage("a", [], [("A1", "no chinese")]),
           "b": _coverage("b", [], [("A1", "no arabic"), ("A2", "no cost analysis")])}
    extras = CN.collect_extras(cov, "1", ["a", "b"])
    assert [e["label"] for e in extras] == ["E01", "E02", "E03"]
    assert [e["arm"] for e in extras] == ["a", "b", "b"]


def test_matched_concerns_are_not_collected_as_extras():
    cov = {"a": _coverage("a", [], [("A1", "x")])}
    cov["a"]["1"]["reverse"]["mappings"][0]["matched_issue_id"] = "I01"
    assert CN.collect_extras(cov, "1", ["a"]) == []


def test_hallucinated_label_is_dropped_and_counted():
    extras = [{"label": "E01", "arm": "a", "text": "t", "extra_kind": "plausible_new_concern"}]
    out = CN._repair_clusters(
        {"clusters": [{"members": ["E01", "E99"], "statement": "s", "detail": "d",
                       "category": "experiments"}]}, extras)
    assert out["clusters"][0]["members"] == ["E01"]
    assert out["stats"]["n_hallucinated_labels"] == 1


def test_label_in_two_clusters_is_counted_once():
    """A double-placed label would show one arm as two sources."""
    extras = [{"label": "E01", "arm": "a", "text": "t", "extra_kind": "plausible_new_concern"},
              {"label": "E02", "arm": "b", "text": "t2", "extra_kind": "plausible_new_concern"}]
    out = CN._repair_clusters(
        {"clusters": [{"members": ["E01", "E02"], "statement": "s", "detail": "d",
                       "category": "other"},
                      {"members": ["E02"], "statement": "s2", "detail": "d",
                       "category": "other"}]}, extras)
    placed = [m for c in out["clusters"] for m in c["members"]]
    assert sorted(placed) == ["E01", "E02"]
    assert out["stats"]["n_duplicate_labels"] == 1


def test_omitted_label_becomes_its_own_cluster():
    """Dropping a concern entirely is the worst failure; it must survive at rank 1."""
    extras = [{"label": "E01", "arm": "a", "text": "the retriever is never ablated",
               "extra_kind": "plausible_new_concern"}]
    out = CN._repair_clusters({"clusters": []}, extras)
    assert len(out["clusters"]) == 1
    assert out["clusters"][0]["members"] == ["E01"]
    assert out["clusters"][0]["repaired"] is True
    assert out["stats"]["n_orphan_labels"] == 1


def test_clusters_are_ordered_by_breadth_then_label():
    extras = [{"label": f"E0{i}", "arm": arm, "text": "t", "extra_kind": "plausible_new_concern"}
              for i, arm in enumerate(["a", "b", "c"], 1)]
    out = CN._repair_clusters(
        {"clusters": [{"members": ["E03"], "statement": "solo", "detail": "", "category": "other"},
                      {"members": ["E01", "E02"], "statement": "pair", "detail": "",
                       "category": "other"}]}, extras)
    assert [c["cluster_id"] for c in out["clusters"]] == ["X01", "X02"]
    assert out["clusters"][0]["statement"] == "pair"


# ── source counting ───────────────────────────────────────────────────────────────

def _records(arms=("a", "b"), covered=("I01",), extras_by_arm=None):
    extras_by_arm = extras_by_arm or {}
    cov = {arm: _coverage(arm, list(covered), extras_by_arm.get(arm, [])) for arm in arms}
    extras = CN.collect_extras(cov, "1", arms)
    clusters = CN._repair_clusters(
        {"clusters": [{"members": [e["label"] for e in extras], "statement": "shared extra",
                       "detail": "d", "category": "other"}] if extras else []}, extras)
    return CN.build_records(_paper(), ISSUES, cov, clusters, list(arms))


def test_human_and_ai_sources_are_both_counted():
    records = {r["record_id"]: r for r in _records()}
    i01 = records["I01"]
    assert (i01["n_human"], i01["n_ai"], i01["n_sources"]) == (2, 2, 4)
    assert i01["corroboration"] == "human+ai"
    assert i01["human_backed"] is True


def test_uncovered_human_issue_is_human_only():
    i02 = {r["record_id"]: r for r in _records()}["I02"]
    assert (i02["n_human"], i02["n_ai"]) == (1, 0)
    assert i02["corroboration"] == "human-only"


def test_ai_only_cluster_carries_no_human_source():
    records = _records(extras_by_arm={"a": [("A1", "no chinese")], "b": [("A1", "no chinese")]})
    x = next(r for r in records if r["origin"] == "ai_only")
    assert x["n_human"] == 0 and x["n_ai"] == 2
    assert x["human_backed"] is False
    assert x["corroboration"] == "ai-only"


def test_two_concerns_from_one_arm_count_that_arm_once():
    """Source count is distinct sources, not distinct concern instances."""
    records = _records(extras_by_arm={"a": [("A1", "x"), ("A2", "y")]})
    x = next(r for r in records if r["origin"] == "ai_only")
    assert len(x["ai_sources"]) == 2 and x["n_ai"] == 1


def test_holdout_reviewer_is_not_double_counted():
    """human_holdout must be rejected as an arm: its ids come from a different list."""
    from experiments.p01_e1_issue_coverage.consensus import main
    with pytest.raises(SystemExit):
        main(["--arms", "v0_deepseek", "human_holdout"])


# ── ranking ───────────────────────────────────────────────────────────────────────

def _rec(**kw):
    base = {"record_id": "I01", "n_sources": 1, "n_human": 0, "n_ai": 1,
            "human_backed": False, "severity": None}
    return {**base, **kw}


def test_more_sources_outranks_human_backing():
    """Count is the primary key; the flag informs, it does not override."""
    ai_four = _rec(record_id="X01", n_sources=4, n_ai=4)
    human_two = _rec(record_id="I01", n_sources=2, n_human=2, human_backed=True)
    assert sorted([human_two, ai_four], key=CN.rank_key)[0] is ai_four


def test_human_backing_breaks_a_tie_upward():
    ai = _rec(record_id="X01", n_sources=3, n_ai=3)
    human = _rec(record_id="I09", n_sources=3, n_human=1, n_ai=2, human_backed=True)
    assert sorted([ai, human], key=CN.rank_key)[0] is human


def test_major_breaks_a_tie_above_minor():
    minor = _rec(record_id="I02", n_sources=2, n_human=2, human_backed=True, severity="minor")
    major = _rec(record_id="I07", n_sources=2, n_human=2, human_backed=True, severity="major")
    assert sorted([minor, major], key=CN.rank_key)[0] is major


def test_ranking_is_total_and_deterministic():
    records = _records(extras_by_arm={"a": [("A1", "x")], "b": [("A1", "x")]})
    assert [r["rank"] for r in records] == list(range(1, len(records) + 1))
    assert records == sorted(records, key=CN.rank_key)


# ── rendering ─────────────────────────────────────────────────────────────────────

def test_rendered_paper_flags_human_rows_and_quotes_every_source():
    records = _records(extras_by_arm={"a": [("A1", "no chinese script coverage")]})
    md = CN.render_paper(_paper(), records, CN.paper_summary(_paper(), records, ["a", "b"]),
                         ["a", "b"])
    assert "★" in md
    assert "no n-gram baseline" in md          # the human reviewer's verbatim quote
    assert "no chinese script coverage" in md  # the system's own words
    assert "R1" in md and "a" in md


def test_render_is_byte_stable():
    records = _records()
    args = (_paper(), records, CN.paper_summary(_paper(), records, ["a", "b"]), ["a", "b"])
    assert CN.render_paper(*args) == CN.render_paper(*args)
