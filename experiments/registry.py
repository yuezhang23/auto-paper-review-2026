"""What each prior work is used for, and which systems produce reviews.

Everything in ``experiments/`` exists to answer one question: **does combining a prior work
with v0 produce reviews that better contain what human reviewers actually said, and scores
that better predict the real accept/reject decision?**

``v0`` is the unmodified ``review_pipeline``. A prior work is never filed by its topic; it is
filed by **what we use it for**, and there are exactly four uses, in two families:

===========================================  =========================================
use case 1 — *generating* reviews            use case 2 — *evaluating* reviews
===========================================  =========================================
**1.1** :data:`Slot.EXTERNAL_BASELINE`       **2.1** :data:`Slot.REVIEW_METRIC`
run the paper's own model as its own arm     a new measure of review quality
**1.2** :data:`Slot.HYBRID_STAGE`            **2.2** :data:`Slot.SCORE_CHECK`
swap one v0 stage for the paper's method     a technique that verifies a dimension score
===========================================  =========================================

Use case 1 adds a row to the comparison; use case 2 adds a column, and applies to every row
at once — including arms added later. **One paper routinely fills several slots**, and that
is the normal case rather than the exception: DeepReviewer 2.0 gives us an open-weight model
(1.1), a coverage metric (2.1) and a novelty gate (2.2). Filing by use rather than by paper
is what makes that visible instead of burying three unrelated pieces of machinery in one
directory.

So each package is named ``pNN_<slot>_<what it does>`` and holds exactly one use. The
directory listing *is* the matrix; ``python -m experiments.registry`` prints it, together
with which slots are still empty and why.

Adding a prior work: drop ``pNN_*.pdf`` in ``prior_work/``, then for each of the four slots
decide whether the paper offers anything. Declare every slot — including the empty ones,
with a reason — so a later reader can tell "we looked and there is nothing there" from "we
never looked". Create ``experiments/pNN_<slot>_<name>/`` for the ones that are filled and
register them below; everything downstream (the coverage judge, the side-by-side render, the
cross-experiment comparison and its charts) picks them up with no further wiring.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable, Sequence

from experiments.common import RESULTS_ROOT


class UseCase(str, Enum):
    GENERATION = "generation"    # produces reviews — adds a row to the comparison
    EVALUATION = "evaluation"    # measures reviews — adds a column, applied to every row


class Slot(str, Enum):
    EXTERNAL_BASELINE = "g1"     # 1.1
    HYBRID_STAGE = "g2"          # 1.2
    REVIEW_METRIC = "e1"         # 2.1
    SCORE_CHECK = "e2"           # 2.2


class Status(str, Enum):
    SHIPPED = "shipped"          # built and run
    HELD = "held"                # built, blocked on something outside this repo (a GPU)
    DEFERRED = "deferred"        # identified and deliberately not built — reason required
    NOT_APPLICABLE = "n/a"       # the paper offers nothing here — reason required


@dataclass(frozen=True)
class SlotInfo:
    number: str
    use_case: UseCase
    title: str
    question: str


SLOTS: dict[Slot, SlotInfo] = {
    Slot.EXTERNAL_BASELINE: SlotInfo(
        "1.1", UseCase.GENERATION, "external baseline",
        "Can the paper's own model write our reviews? Then it is an arm in its own right."),
    Slot.HYBRID_STAGE: SlotInfo(
        "1.2", UseCase.GENERATION, "hybrid stage",
        "Does replacing a v0 stage with the paper's method produce better reviews?"),
    Slot.REVIEW_METRIC: SlotInfo(
        "2.1", UseCase.EVALUATION, "review metric",
        "Does the paper give a better way to measure review quality?"),
    Slot.SCORE_CHECK: SlotInfo(
        "2.2", UseCase.EVALUATION, "score check",
        "Does the paper give a way to verify a dimension score rather than trust it?"),
}

#: Fixed display order — generation first, then evaluation.
SLOT_ORDER: tuple[Slot, ...] = (
    Slot.EXTERNAL_BASELINE, Slot.HYBRID_STAGE, Slot.REVIEW_METRIC, Slot.SCORE_CHECK,
)


@dataclass(frozen=True)
class Use:
    """One prior work put to one use."""

    slot: Slot
    status: Status
    summary: str
    package: str | None = None       # experiments/<package>
    arms: tuple[str, ...] = ()       # arm ids it produces (generation slots only)
    reason: str = ""                 # why, for DEFERRED and NOT_APPLICABLE

    @property
    def info(self) -> SlotInfo:
        return SLOTS[self.slot]

    @property
    def built(self) -> bool:
        return self.status in (Status.SHIPPED, Status.HELD)


@dataclass(frozen=True)
class PriorWork:
    index: str                       # "p01"
    pdf: str                         # file in prior_work/
    citation: str
    uses: tuple[Use, ...]

    def use(self, slot: Slot) -> Use | None:
        return next((u for u in self.uses if u.slot == slot), None)

    @property
    def packages(self) -> tuple[str, ...]:
        return tuple(u.package for u in self.uses if u.package)


PRIOR_WORK: tuple[PriorWork, ...] = (
    PriorWork(
        index="p01",
        pdf="p01_deepreviewer2.pdf",
        citation="Weng et al., DeepReviewer 2.0: A Traceable Agentic System for Auditable "
                 "Scientific Peer Review, arXiv:2604.09590",
        uses=(
            Use(Slot.EXTERNAL_BASELINE, Status.HELD,
                "The open-weight DeepReviewer-7B/14B models, run as arms of their own.",
                package="p01_g1_deepreviewer_model",
                arms=("deepreviewer14b_standard", "deepreviewer7b_standard"),
                reason="Needs a GPU; the Colab notebook is generated and waiting for a human "
                       "session. Everything downstream of ingest is proven on a fixture."),
            Use(Slot.HYBRID_STAGE, Status.DEFERRED,
                "The traceable claim-evidence-risk ledger and export gate replacing Stage 9a.",
                reason="Its ledger anchors every claim to a page and paragraph. Our input is "
                       "converted markdown carrying no such anchors, so the mechanism cannot be "
                       "reproduced faithfully — only imitated, which would measure our "
                       "imitation rather than their method."),
            Use(Slot.REVIEW_METRIC, Status.SHIPPED,
                "Strict issue coverage: a canonical issue list per paper, then a binary "
                "coverage judge. This is how every arm in the project is scored.",
                package="p01_e1_issue_coverage"),
            Use(Slot.SCORE_CHECK, Status.SHIPPED,
                "The matched-setting novelty gate as a check on the originality dimension: "
                "each novelty claim is weighed against the paper's own baselines and cited "
                "work under a task/dataset/metric comparability gate, and tagged supported / "
                "partially overlapping / substantially overlapped / unclear — with unclear "
                "mandatory when the evidence is thin, so a shallow pool cannot read as a "
                "novel paper.",
                package="p01_e2_novelty_gate"),
        ),
    ),
    PriorWork(
        index="p02",
        pdf="p02_coreviewer.pdf",
        citation="Bharti, Dalal & Panchal, Co-RevieweR: can AI review like a human?, "
                 "Scientometrics (2026), doi:10.1007/s11192-026-05557-6",
        uses=(
            Use(Slot.EXTERNAL_BASELINE, Status.NOT_APPLICABLE,
                "No released system.",
                reason="Co-RevieweR is a prompting architecture over a commercial API, not a "
                       "downloadable model; there is nothing to run as an independent arm."),
            Use(Slot.HYBRID_STAGE, Status.SHIPPED,
                "Replaces single-pass Stage 9a with generate → critique → flag → refine. "
                "Arms are truncations of that chain.",
                package="p02_g2_coreviewer_chain",
                arms=("coreviewer2", "coreviewer4")),
            Use(Slot.REVIEW_METRIC, Status.SHIPPED,
                "Informativeness R_info, conviction, hedging, sentiment-rating coupling and "
                "leniency — applied to every arm, not only to the chain that motivated them.",
                package="p02_e1_review_quality"),
            Use(Slot.SCORE_CHECK, Status.SHIPPED,
                "Score-critique consistency, made operational: a judge reads the review with "
                "every numeral removed and reconstructs the scores, so a score the prose does "
                "not support becomes detectable.",
                package="p02_e2_score_recovery"),
        ),
    ),
    PriorWork(
        index="p03",
        pdf="p03_llm_reval.pdf",
        citation="Anonymous, LLM-REVal: Can We Trust LLM Reviewers Yet?, ICLR 2026 submission",
        uses=(
            Use(Slot.EXTERNAL_BASELINE, Status.NOT_APPLICABLE,
                "No released system — the paper is an audit, not a reviewer.",
                reason="Its reviewer is a stock commercial model behind a prompt, which is not "
                       "a distinct system to compare against."),
            Use(Slot.HYBRID_STAGE, Status.SHIPPED,
                "The audit's findings turned into an intervention: Stage 9a with a fairness "
                "clause forbidding style rewards and critical-topic penalties.",
                package="p03_g2_debias_prompt",
                arms=("debias_prompt",)),
            Use(Slot.REVIEW_METRIC, Status.NOT_APPLICABLE,
                "Its features describe the submission, not the review.",
                reason="Length, lexical diversity and reading level are measured on the paper "
                       "being reviewed; they say nothing about whether a review is good, so "
                       "they belong in the score check rather than in review quality."),
            Use(Slot.SCORE_CHECK, Status.SHIPPED,
                "Whether a dimension score is explained by the submission's writing style "
                "rather than its merit — measured against the human score as control, then "
                "projected back out fold-safely to see whether the classifier survives.",
                package="p03_e2_style_bias_check"),
        ),
    ),
)


def check() -> list[str]:
    """Structural problems with the declarations above. An empty list means consistent."""
    problems: list[str] = []
    root = Path(__file__).resolve().parent
    for work in PRIOR_WORK:
        seen = [u.slot for u in work.uses]
        if len(set(seen)) != len(seen):
            problems.append(f"{work.index}: a slot is declared twice")
        for slot in SLOT_ORDER:
            if work.use(slot) is None:
                problems.append(f"{work.index}: slot {SLOTS[slot].number} undeclared — say "
                                f"'n/a' with a reason rather than leaving it out")
        for use in work.uses:
            tag = f"{work.index}/{use.info.number}"
            if use.built:
                if not use.package:
                    problems.append(f"{tag}: {use.status.value} but names no package")
                elif not (root / use.package).is_dir():
                    problems.append(f"{tag}: package experiments/{use.package} does not exist")
                elif not use.package.startswith(f"{work.index}_{use.slot.value}_"):
                    problems.append(f"{tag}: package {use.package} should be named "
                                    f"{work.index}_{use.slot.value}_<name>")
            elif not use.reason:
                problems.append(f"{tag}: {use.status.value} needs a reason")
    known = {w.index for w in PRIOR_WORK} | {"v0", "human"}
    for arm in all_arms():
        if arm.origin not in known:
            problems.append(f"arm {arm.arm_id}: unknown origin {arm.origin!r}")

    # Scoring arms are validated by their own package, and their ids must not collide with
    # review-arm ids: both name `scores_<arm_id>.json` files that `dimension_scores.find`
    # globs, so a collision would silently merge two different systems' scores.
    try:
        from experiments.p04_e1_dim_agent_ablation.arms import validate as _validate_scoring
        problems += _validate_scoring()
        review_ids = {a.arm_id for a in all_arms()}
        for arm in scoring_arms():
            if arm.arm_id in review_ids:
                problems.append(
                    f"scoring arm {arm.arm_id!r} collides with a review arm of the same id"
                )
    except ImportError:  # the ablation package is optional at import time
        pass
    return problems


# ── arms: the systems that produce reviews ────────────────────────────────────────

@dataclass(frozen=True)
class Arm:
    """A system that produces reviews, and where to find them.

    ``arm_id`` is a stable data key: it names the coverage artifacts on disk, so renaming one
    discards paid-for judgements. ``label`` is what appears in reports and charts, and is
    free to change.

    ``slot`` is ``None`` for the two reference arms — v0 is what prior work is measured
    against, and the human ceiling is what makes any absolute number interpretable. Neither
    comes from a paper.
    """

    arm_id: str
    label: str
    origin: str                    # "v0", a prior-work index, or "human"
    slot: Slot | None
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

    @property
    def is_reference(self) -> bool:
        return self.slot is None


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


#: The arm every paired comparison is taken against. Named for its vendor: "v0" alone stopped
#: being unambiguous the moment the same pipeline was run on a second model.
BASE_ARM = "v0_deepseek"


#: The vendor whose v0 run *is* the reference arm. Runs on any other vendor sit beside it in
#: ``v0_pipeline/`` and are compared against it; they never become it.
BASE_VENDOR = "deepseek"


def _run_vendor(run_dir: Path) -> str:
    """Which LLM vendor produced a run, from its manifest.

    Runs written before ``--vendor`` existed record no vendor and were all DeepSeek, so an
    absent value reads as the base vendor rather than as unknown.
    """
    envelope = run_dir.parent / "run.json"
    if not envelope.is_file():
        return BASE_VENDOR
    try:
        payload = json.loads(envelope.read_text())
    except (OSError, json.JSONDecodeError):
        return BASE_VENDOR
    params = ((payload.get("config") or {}).get("params") or {}).get("params") or {}
    return params.get("vendor") or BASE_VENDOR


def _v0_reviews(vendor: str = BASE_VENDOR) -> Path | None:
    """The richest v0 reviews directory produced by one vendor.

    Filtering by the manifest rather than by directory name is what keeps the reference arm
    still: ``_most_complete`` breaks ties on name, so a ``v0-kimi-…`` run with the same paper
    count would otherwise take over ``v0`` and silently re-baseline every comparison in the
    project.
    """
    candidates = [d for d in RESULTS_ROOT.glob("v0_pipeline/*/reviews")
                  if d.is_dir() and _run_vendor(d) == vendor]
    if not candidates:
        return None
    return max(candidates, key=lambda d: (len(list(d.rglob("*"))), d.name))


def v0_vendors() -> dict[str, Path]:
    """``{vendor: reviews dir}`` for every vendor v0 has been run on."""
    out: dict[str, Path] = {}
    for d in sorted(RESULTS_ROOT.glob("v0_pipeline/*/reviews")):
        if d.is_dir():
            out.setdefault(_run_vendor(d), d)
    return out


def all_arms() -> list[Arm]:
    """Every arm currently on disk, in display order.

    Resolved at call time rather than defined as a constant: a run that has not happened yet
    simply reports ``available=False``, so the comparison degrades to the arms that exist
    instead of failing.
    """
    v0_reviews = _v0_reviews(BASE_VENDOR)
    cr = _most_complete("p02_g2_coreviewer_chain/*/reviews")
    dr_parsed = RESULTS_ROOT / "p01_g1_deepreviewer_model" / "parsed"

    arms = [
        Arm("human_holdout", "Human (held-out reviewer)", "human", None,
            None, kind="human_holdout", order=0,
            description="One real reviewer judged against their colleagues' concerns — the "
                        "ceiling that makes an absolute coverage number interpretable."),
        Arm(BASE_ARM, "v0 · deepseek-v4-pro", "v0", None, v0_reviews, order=10,
            description="review_pipeline as it stands, on DeepSeek. Every hybrid and every "
                        "external baseline is measured against this."),
        Arm("v0_kimi", "v0 · kimi-k3", "v0", None, _v0_reviews("kimi"), order=11,
            description="The same unmodified pipeline on Moonshot's kimi-k3 — the model "
                        "varied, the pipeline held fixed."),
        Arm("v0_qwen", "v0 · qwen3.8-max", "v0", None, _v0_reviews("qwen"), order=12,
            description="The same unmodified pipeline on Alibaba's qwen3.8-max."),
        Arm("coreviewer2", "p02 · 1.2 chain, 2 agents", "p02", Slot.HYBRID_STAGE,
            cr / "coreviewer2" if cr else None,
            kind="structured_json", order=20,
            description="generate → critique → refine."),
        Arm("coreviewer4", "p02 · 1.2 chain, 4 agents", "p02", Slot.HYBRID_STAGE,
            cr / "coreviewer4" if cr else None,
            kind="structured_json", order=21,
            description="generate → critique → flag mismatches → refine."),
        Arm("debias_prompt", "p03 · 1.2 bias-controlled prompt", "p03", Slot.HYBRID_STAGE,
            _most_complete("p03_g2_debias_prompt/*/reviews/debias_prompt"),
            kind="structured_json", order=30,
            description="Stage 9a with an explicit instruction not to reward prose style or "
                        "penalize critical topics."),
        Arm("deepreviewer14b_standard", "p01 · 1.1 DeepReviewer-14B", "p01",
            Slot.EXTERNAL_BASELINE, dr_parsed / "deepreviewer14b_standard",
            kind="structured_json", order=40,
            description="Open-weight external baseline. Sees a truncated paper — see the "
                        "input-budget caveat in the comparison report."),
        Arm("deepreviewer7b_standard", "p01 · 1.1 DeepReviewer-7B", "p01",
            Slot.EXTERNAL_BASELINE, dr_parsed / "deepreviewer7b_standard",
            kind="structured_json", order=41,
            description="Longer native context than the 14B, so far less truncation."),
    ]
    return sorted(arms, key=lambda a: a.order)


def available_arms() -> list[Arm]:
    return [a for a in all_arms() if a.available]


def judged_arms() -> list[Arm]:
    """Arms that have coverage judgements on disk — the ones the comparison can use."""
    from experiments.p01_e1_issue_coverage import store
    return [a for a in all_arms()
            if (store.COVERAGE_DIR / a.arm_id).is_dir()
            and any((store.COVERAGE_DIR / a.arm_id).glob("*.json"))]


def arm_by_id(arm_id: str) -> Arm | None:
    return next((a for a in all_arms() if a.arm_id == arm_id), None)


def labels_for(arm_ids: Iterable[str]) -> dict[str, str]:
    return {i: (arm_by_id(i).label if arm_by_id(i) else i) for i in arm_ids}


def eval_packages() -> list[tuple[PriorWork, Use]]:
    """Every built use-case-2 harness, in slot order — the things that measure the arms."""
    return [(w, u) for slot in (Slot.REVIEW_METRIC, Slot.SCORE_CHECK)
            for w in PRIOR_WORK
            for u in [w.use(slot)] if u and u.built]


# ── scoring arms: configurations of Stage 9b, not review-producing systems ─────────
# Deliberately a separate surface from `Arm`. An `Arm` is a system that writes reviews and
# occupies a prior-work slot — the registry's tests enforce that every non-reference arm
# originates from a paper in PRIOR_WORK, which is what keeps the comparison honest about
# where each row came from. A scoring arm is an internal v0 configuration (which Stage 9b
# backend, which per-dimension context recipe, which dimension subset); it produces no
# reviews and belongs to no paper. Filing them under `Arm` would mean either faking an origin
# or making them reference arms, and both would corrupt a distinction that is load-bearing
# elsewhere.
#
# They are still reachable from here so the registry stays the one place to ask "what arms
# exist", and their `scores_<arm_id>.json` artifacts are found by
# `common.dimension_scores.find` exactly like any other arm's.

def scoring_arms() -> tuple:
    """Stage 9b scoring configurations from ``p04_e1_dim_agent_ablation``.

    Imported lazily: the ablation package imports ``review_pipeline``, and ``registry`` is
    imported by tests and by the dashboard, neither of which should pay for that.
    """
    from experiments.p04_e1_dim_agent_ablation.arms import ALL_ARMS
    return ALL_ARMS


def scoring_arm_by_id(arm_id: str):
    return next((a for a in scoring_arms() if a.arm_id == arm_id), None)


# ── the printed map ───────────────────────────────────────────────────────────────

_MARK = {Status.SHIPPED: "shipped", Status.HELD: "held",
         Status.DEFERRED: "deferred", Status.NOT_APPLICABLE: "—"}


def matrix() -> str:
    """The paper × slot grid: which uses are filled, and which are empty."""
    head = [f"{SLOTS[s].number} {SLOTS[s].title}" for s in SLOT_ORDER]
    width = max(len(h) for h in head) + 2
    # Each banner spans the two slot columns of its use case.
    banner = "".join(b.center(width * 2).rstrip().ljust(width * 2)
                     for b in ("use case 1 — generating reviews",
                               "use case 2 — evaluating reviews"))
    lines = [
        " " * 6 + banner.rstrip(),
        " " * 6 + "".join(h.ljust(width) for h in head).rstrip(),
        "-" * (6 + width * len(head)),
    ]
    for work in PRIOR_WORK:
        cells = [(_MARK[u.status] if (u := work.use(slot)) else "?").ljust(width)
                 for slot in SLOT_ORDER]
        lines.append(work.index.ljust(6) + "".join(cells))
    return "\n".join(lines)


def describe() -> str:
    """Human-readable map of prior work → use → package → arms."""
    from experiments.p01_e1_issue_coverage import store

    lines = ["v0 = review_pipeline, unmodified. Prior work is filed by what we use it for.",
             "", matrix(), ""]
    for work in PRIOR_WORK:
        lines.append(f"{work.index}  {work.pdf}")
        lines.append(f"      {work.citation}")
        for slot in SLOT_ORDER:
            use = work.use(slot)
            if use is None:
                continue
            lines.append(f"      {use.info.number} {use.info.title:<18} [{_MARK[use.status]}]")
            lines.append(f"           {use.summary}")
            if use.package:
                lines.append(f"           → experiments/{use.package}/")
            if use.reason:
                lines.append(f"           why: {use.reason}")
        lines.append("")

    lines.append("arms (systems that produce reviews):")
    for arm in all_arms():
        judged = (store.COVERAGE_DIR / arm.arm_id).is_dir()
        state = "judged" if judged else ("reviews only" if arm.available else "not run")
        tag = "reference" if arm.is_reference else SLOTS[arm.slot].number
        lines.append(f"  [{state:>12}] {arm.arm_id:<26} {tag:<9} {arm.label}")

    lines.append("")
    lines.append("harnesses (they measure every arm above):")
    for work, use in eval_packages():
        lines.append(f"  {use.info.number} {work.index}  experiments/{use.package}/")

    problems = check()
    if problems:
        lines += ["", "PROBLEMS:"] + [f"  ! {p}" for p in problems]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    print(describe())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
