"""Assemble every arm's per-paper measurements into one frame.

Reads only artifacts already on disk — coverage judgements, generated reviews, dimension
scores — so re-running is free and the comparison can never drift from what was measured.

An arm missing a metric gets ``None`` rather than being dropped: the comparison should show
"this arm has no dimension scores yet", not silently omit it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from experiments.common import RESULTS_ROOT
from experiments.common.corpus import DIMENSIONS, Corpus, PaperRecord
from experiments.common.review_md import ILCRReviewLike, parse_review_markdown
from experiments.p01_coverage_protocol import store
from experiments.registry import Arm, judged_arms


@dataclass
class ArmData:
    arm: Arm
    #: stem → per-paper metrics
    papers: dict[str, dict] = field(default_factory=dict)
    #: stem → {dimension: score}
    dimensions: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def arm_id(self) -> str:
        return self.arm.arm_id

    @property
    def label(self) -> str:
        return self.arm.label

    def series(self, key: str, stems: Sequence[str] | None = None) -> list[float | None]:
        stems = stems if stems is not None else sorted(self.papers)
        return [self.papers.get(s, {}).get(key) for s in stems]


def _load_review(arm: Arm, paper: PaperRecord) -> ILCRReviewLike | None:
    """The arm's structured review, whatever form it was stored in."""
    if arm.kind == "human_holdout":
        from experiments.common.arms import HumanHoldoutArm
        return HumanHoldoutArm(name=arm.arm_id).load(paper).structured
    if arm.reviews_dir is None:
        return None
    as_json = arm.reviews_dir / f"{paper.stem}.json"
    if as_json.exists():
        payload = json.loads(as_json.read_text(encoding="utf-8"))
        review = payload.get("review", payload)
        return review if isinstance(review, dict) and "summary" in review else None
    as_md = arm.reviews_dir / f"{paper.stem}.md"
    if as_md.exists():
        return parse_review_markdown(as_md.read_text(encoding="utf-8"))
    return None


def _find_dimension_scores(arm_id: str) -> dict[str, dict[str, int]]:
    """Dimension scores for an arm, wherever the experiment that produced them put them.

    Searched rather than configured: each experiment names its own score file, and the
    comparison should pick up a new one without needing to be edited.
    """
    candidates = list(RESULTS_ROOT.glob(f"*/*/scores_{arm_id}.json"))
    candidates += list(RESULTS_ROOT.glob(f"*/{arm_id}_dimension_scores.json"))
    candidates += list(RESULTS_ROOT.glob(f"compare/*/scores_{arm_id}.json"))
    out: dict[str, dict[str, int]] = {}
    for path in sorted(candidates):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        for stem, payload in raw.items():
            if not isinstance(payload, dict):
                continue
            scores = {}
            for dim in DIMENSIONS:
                value = payload.get(dim)
                if isinstance(value, dict):
                    value = value.get("score")
                if value is None:
                    scores = {}
                    break
                scores[dim] = int(value)
            if scores:
                out[stem] = scores
    return out


def collect_arm(arm: Arm, corpus: Corpus, issues_by_stem: dict[str, dict]) -> ArmData:
    from experiments.p02_coreviewer_chain import metrics as CM

    data = ArmData(arm=arm)
    data.dimensions = _find_dimension_scores(arm.arm_id)

    for paper in corpus:
        entry: dict[str, Any] = {
            "human_average_rating": paper.average_rating,
            "accepted": int(paper.accepted),
        }

        cov = store.load(store.coverage_path(arm.arm_id, paper.stem))
        if cov:
            by_id = {i["issue_id"]: i for i in issues_by_stem.get(paper.stem, {}).get("issues", [])}
            n = n_cov = n_major = n_cov_major = 0
            for j in cov.get("judgements", []):
                sev = by_id.get(j["issue_id"], {}).get("severity")
                n += 1
                n_cov += int(j["label"] == 1)
                if sev == "major":
                    n_major += 1
                    n_cov_major += int(j["label"] == 1)
            rev_stats = cov.get("reverse", {}).get("stats", {})
            entry.update({
                "n_issues": n, "n_covered": n_cov,
                "n_major": n_major, "n_covered_major": n_cov_major,
                "coverage": (n_cov / n) if n else None,
                "coverage_major": (n_cov_major / n_major) if n_major else None,
                "n_ai_items": rev_stats.get("n_ai_items"),
                "n_extra": rev_stats.get("n_extra"),
                "extra_rate": ((rev_stats.get("n_extra", 0) / rev_stats["n_ai_items"])
                               if rev_stats.get("n_ai_items") else None),
            })

        review = _load_review(arm, paper)
        if review:
            titles = CM._section_titles(_paper_structure(paper))
            m = CM.paper_metrics(paper, review, section_titles=titles)
            entry.update({
                "rating": m["rating"],
                "leniency": m["leniency"],
                "informativeness": (m["informativeness"] or {}).get("value"),
                "conviction": m["conviction"],
                "hedge_rate": (m["hedge"] or {}).get("hedge_rate"),
                "sentiment": m["sentiment"],
                "n_weaknesses": m["n_weaknesses"],
                "rouge1": ((m["rouge"] or {}).get("rouge1") or {}).get("max"),
            })
        if paper.stem in data.dimensions:
            scores = data.dimensions[paper.stem]
            entry["mean_dimension"] = sum(scores.values()) / len(scores)

        data.papers[paper.stem] = entry
    return data


_STRUCTURE_CACHE: dict[str, dict] = {}


def _paper_structure(paper: PaperRecord) -> dict:
    """Module 2's deterministic section split — no LLM, cached per paper."""
    if paper.stem not in _STRUCTURE_CACHE:
        try:
            from review_pipeline.modules.sections.sections import extract_sections
            _STRUCTURE_CACHE[paper.stem] = extract_sections(paper.markdown())
        except Exception:
            _STRUCTURE_CACHE[paper.stem] = {}
    return _STRUCTURE_CACHE[paper.stem]


def collect_all(corpus: Corpus, arms: Sequence[Arm] | None = None) -> list[ArmData]:
    from experiments.p01_coverage_protocol.metrics import load_issues

    arms = list(arms) if arms is not None else judged_arms()
    issues_by_stem = load_issues(corpus)
    return [collect_arm(arm, corpus, issues_by_stem) for arm in arms]


def human_reference(corpus: Corpus) -> dict[str, dict]:
    """The human side: average rating, decision, and mapped dimension scores."""
    out = {}
    for paper in corpus:
        dims = paper.human_dimension_scores()
        out[paper.stem] = {
            "rating": paper.average_rating,
            "accepted": int(paper.accepted),
            "decision": paper.decision,
            "dimensions": dims,
            "mean_dimension": (sum(dims.values()) / len(dims)) if dims else None,
            "n_reviews": len(paper.human_reviews),
        }
    return out
