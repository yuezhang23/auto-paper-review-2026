"""What each prior work contributes, and which review-producing arms exist.

The organising question for this whole layer is narrow: **does combining a prior work with
our pipeline produce reviews that better align with what human reviewers actually said?**
Everything here is either a system that produces reviews (an *arm*), a way of measuring them
(a *protocol*), or an analysis that explains them (a *diagnostic*).

So a prior work is classified by **what it contributes to the pipeline**, not by its topic:

- :data:`Contribution.PROTOCOL` — a measurement contract. Changes how we judge, never what
  we produce. Applies to every arm at once, including arms added later.
- :data:`Contribution.PIPELINE_ABLATION` — replaces or augments a pipeline stage, producing
  one or more new arms that are directly comparable to the baseline.
- :data:`Contribution.DIAGNOSTIC` — audits pipeline behaviour. Produces findings, and
  sometimes a mitigation arm.
- :data:`Contribution.EXTERNAL_BASELINE` — a third-party system, giving an absolute reference
  the baseline cannot give itself.
- :data:`Contribution.REFERENCE_CEILING` — not from a paper: what a *human* reviewer achieves
  on the same metric, which is what makes an absolute number interpretable.

One paper can contribute more than once — DeepReviewer 2.0 gives both a protocol and a
model — which is why directories are prefixed by paper index rather than mapped one-to-one.

Adding a prior work means: drop `pNN_*.pdf` in `prior_work/`, create `experiments/pNN_*/`,
and register its arms here. Everything downstream — the coverage judge, the side-by-side
render, the cross-experiment comparison and its charts — picks them up with no further
wiring, because they all read this registry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable, Sequence

from experiments.common import RESULTS_ROOT


class Contribution(str, Enum):
    PROTOCOL = "protocol"
    PIPELINE_ABLATION = "pipeline_ablation"
    DIAGNOSTIC = "diagnostic"
    EXTERNAL_BASELINE = "external_baseline"
    REFERENCE_CEILING = "reference_ceiling"


@dataclass(frozen=True)
class PriorWork:
    index: str                     # "p01"
    pdf: str                       # file in prior_work/
    citation: str
    contributions: tuple[Contribution, ...]
    packages: tuple[str, ...]      # experiments/<package>
    note: str = ""


PRIOR_WORK: tuple[PriorWork, ...] = (
    PriorWork(
        index="p01",
        pdf="p01_deepreviewer2.pdf",
        citation="Weng et al., DeepReviewer 2.0: A Traceable Agentic System for Auditable "
                 "Scientific Peer Review, arXiv:2604.09590",
        contributions=(Contribution.PROTOCOL, Contribution.EXTERNAL_BASELINE),
        packages=("p01_coverage_protocol", "p01_model_baseline"),
        note="Two contributions from one paper: the strict issue-coverage evaluation "
             "protocol (how every arm is measured) and the open-weight DeepReviewer models "
             "(an arm in their own right).",
    ),
    PriorWork(
        index="p02",
        pdf="p02_coreviewer.pdf",
        citation="Bharti, Dalal & Panchal, Co-RevieweR: can AI review like a human?, "
                 "Scientometrics (2026), doi:10.1007/s11192-026-05557-6",
        contributions=(Contribution.PIPELINE_ABLATION,),
        packages=("p02_coreviewer_chain",),
        note="Replaces single-pass Stage 9a with a generate → critique → flag → refine "
             "chain. Arms are chain truncations.",
    ),
    PriorWork(
        index="p03",
        pdf="p03_llm_reval.pdf",
        citation="Anonymous, LLM-REVal: Can We Trust LLM Reviewers Yet?, ICLR 2026 submission",
        contributions=(Contribution.DIAGNOSTIC,),
        packages=("p03_bias_audit",),
        note="Audits whether our scores track writing style or critical topics rather than "
             "merit, and supplies mitigation arms.",
    ),
)


@dataclass(frozen=True)
class Arm:
    """A system that produces reviews, and where to find them.

    ``arm_id`` is a stable data key: it names the coverage artifacts on disk, so renaming one
    discards paid-for judgements. ``label`` is what appears in reports and charts, and is
    free to change.
    """

    arm_id: str
    label: str
    origin: str                    # "baseline", a prior-work index, or "human"
    contribution: Contribution
    reviews_dir: Path | None       # None → reconstructed from the corpus
    kind: str = "pipeline_review_md"   # how common.arms should load it
    order: int = 0                 # display order, low first
    description: str = ""

    @property
    def available(self) -> bool:
        # Only the human ceiling legitimately has no directory — it is reconstructed from the
        # corpus. For every other arm, a missing directory means the run has not happened.
        if self.kind == "human_holdout":
            return True
        return self.reviews_dir is not None and self.reviews_dir.exists()


def _most_complete(pattern: str) -> Path | None:
    """The matching run with the most artifacts, not the last by name.

    Run ids are only chronological when auto-generated; a hand-named smoke run
    (``cr-smoke``) sorts after a full one (``cr-22``) and would silently shrink every
    downstream comparison to the papers that smoke run happened to cover.
    """
    matches = [p for p in RESULTS_ROOT.glob(pattern) if p.is_dir()]
    if not matches:
        return None
    def artifacts(d: Path) -> int:
        # Arms store reviews as .md (prose) or .json (structured); count both.
        return len(list(d.rglob("*.json"))) + len(list(d.rglob("*.md")))

    return max(matches, key=lambda d: (artifacts(d), d.name))


def all_arms() -> list[Arm]:
    """Every arm currently on disk, in display order.

    Resolved at call time rather than defined as a constant: a run that has not happened yet
    simply reports ``available=False``, so the comparison degrades to the arms that exist
    instead of failing.
    """
    baseline_reviews = _most_complete("baseline/*/reviews")
    cr = _most_complete("p02_coreviewer_chain/*/reviews")
    dr_parsed = RESULTS_ROOT / "p01_model_baseline" / "parsed"

    arms = [
        Arm("human_holdout", "Human (held-out reviewer)", "human",
            Contribution.REFERENCE_CEILING, None, kind="human_holdout", order=0,
            description="One real reviewer judged against their colleagues' concerns — the "
                        "ceiling that makes an absolute coverage number interpretable."),
        Arm("pipeline", "Pipeline (baseline Stage 9a)", "baseline",
            Contribution.PIPELINE_ABLATION, baseline_reviews, order=10,
            description="The unmodified review_pipeline. Every ablation is measured against this."),
        Arm("coreviewer2", "p02 Co-Reviewer chain (2 agents)", "p02",
            Contribution.PIPELINE_ABLATION, cr / "coreviewer2" if cr else None,
            kind="structured_json", order=20,
            description="generate → critique → refine."),
        Arm("coreviewer4", "p02 Co-Reviewer chain (4 agents)", "p02",
            Contribution.PIPELINE_ABLATION, cr / "coreviewer4" if cr else None,
            kind="structured_json", order=21,
            description="generate → critique → flag mismatches → refine."),
        Arm("debias_prompt", "p03 Bias-controlled prompt", "p03",
            Contribution.DIAGNOSTIC, _most_complete("p03_bias_audit/*/reviews/debias_prompt"),
            kind="structured_json", order=30,
            description="Stage 9a with an explicit instruction not to reward prose style or "
                        "penalize critical topics."),
        Arm("deepreviewer14b_standard", "p01 DeepReviewer-14B (Standard)", "p01",
            Contribution.EXTERNAL_BASELINE, dr_parsed / "deepreviewer14b_standard",
            kind="structured_json", order=40,
            description="Open-weight external baseline. Sees a truncated paper — see the "
                        "input-budget caveat in the comparison report."),
        Arm("deepreviewer7b_standard", "p01 DeepReviewer-7B (Standard)", "p01",
            Contribution.EXTERNAL_BASELINE, dr_parsed / "deepreviewer7b_standard",
            kind="structured_json", order=41,
            description="Longer native context than the 14B, so far less truncation."),
    ]
    return sorted(arms, key=lambda a: a.order)


def available_arms() -> list[Arm]:
    return [a for a in all_arms() if a.available]


def judged_arms() -> list[Arm]:
    """Arms that have coverage judgements on disk — the ones the comparison can use."""
    from experiments.p01_coverage_protocol import store
    return [a for a in all_arms()
            if (store.COVERAGE_DIR / a.arm_id).is_dir()
            and any((store.COVERAGE_DIR / a.arm_id).glob("*.json"))]


def arm_by_id(arm_id: str) -> Arm | None:
    return next((a for a in all_arms() if a.arm_id == arm_id), None)


def labels_for(arm_ids: Iterable[str]) -> dict[str, str]:
    return {i: (arm_by_id(i).label if arm_by_id(i) else i) for i in arm_ids}


def describe() -> str:
    """Human-readable map of prior work → contributions → arms."""
    lines = ["prior work → experiment package → contribution", ""]
    for work in PRIOR_WORK:
        kinds = ", ".join(c.value for c in work.contributions)
        lines.append(f"  {work.index}  {work.pdf}")
        lines.append(f"       {work.citation}")
        lines.append(f"       contributes: {kinds}")
        for package in work.packages:
            lines.append(f"       → experiments/{package}/")
        lines.append("")
    lines.append("arms (systems that produce reviews):")
    from experiments.p01_coverage_protocol import store
    for arm in all_arms():
        judged = (store.COVERAGE_DIR / arm.arm_id).is_dir()
        state = "judged" if judged else ("reviews only" if arm.available else "not run")
        lines.append(f"  [{state:>12}] {arm.arm_id:<26} {arm.label}  ({arm.origin})")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    print(describe())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
