"""What each prior work is used for.

A prior work is never filed by its topic; it is filed by **what we use it for**, and there are
exactly four uses, in two families:

===========================================  =========================================
use case 1 — *generating* reviews            use case 2 — *evaluating* reviews
===========================================  =========================================
**1.1** :data:`Slot.EXTERNAL_BASELINE`       **2.1** :data:`Slot.REVIEW_METRIC`
run the paper's own model as its own arm     a new measure of review quality
**1.2** :data:`Slot.HYBRID_STAGE`            **2.2** :data:`Slot.SCORE_CHECK`
swap one stage for the paper's method        a technique that verifies a dimension score
===========================================  =========================================

**One paper routinely fills several slots**, and that is the normal case rather than the
exception: DeepReviewer 2.0 gives us an open-weight model (1.1), a coverage metric (2.1) and a
novelty gate (2.2). Filing by use rather than by paper is what makes that visible instead of
burying three unrelated pieces of machinery in one directory.

So each package is named ``pNN_<slot>_<what it does>`` and holds exactly one use. The
directory listing *is* the matrix; ``python -m experiments.registry`` prints it, together
with which slots are empty and why.

**The generation family is retired.** The review-generating pipeline the 1.1 and 1.2 packages
plugged into was removed from this repo, and their packages went with it. Those uses are kept
declared, as :data:`Status.RETIRED` with the reason, precisely because deleting the rows would
destroy the thing this file exists to record: a later reader can still tell "we looked and
there was nothing there" from "we built it and then dropped it" from "we never looked". What
remains live is the evaluation family — the harnesses that measure, which is what the
surviving experiments are.

Adding a prior work: drop ``pNN_*.pdf`` in ``prior_work/``, then for each of the four slots
decide whether the paper offers anything. Declare every slot — including the empty ones, with
a reason. Create ``experiments/pNN_<slot>_<name>/`` for the ones that are filled and register
them below.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable, Sequence

from experiments.common import RESULTS_ROOT


class UseCase(str, Enum):
    GENERATION = "generation"    # produces reviews — retired, see the module docstring
    EVALUATION = "evaluation"    # measures what a system produced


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
    RETIRED = "retired"          # built, then removed from the tree — reason required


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
        "Does replacing one of our stages with the paper's method produce better reviews?"),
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
    reason: str = ""                 # why — required for anything not built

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
            Use(Slot.EXTERNAL_BASELINE, Status.RETIRED,
                "The open-weight DeepReviewer-7B/14B models, run as arms of their own.",
                reason="Retired with the review-generation pipeline it was a baseline for. The "
                       "model is not lost to us: the same notebook pattern now runs "
                       "DeepReviewer on the *novelty* task inside p01_e2_novelty_gate, where "
                       "there is still something to compare it against."),
            Use(Slot.HYBRID_STAGE, Status.DEFERRED,
                "The traceable claim-evidence-risk ledger and export gate replacing review generation.",
                reason="Its ledger anchors every claim to a page and paragraph. Our input is "
                       "converted markdown carrying no such anchors, so the mechanism cannot be "
                       "reproduced faithfully — only imitated, which would measure our "
                       "imitation rather than their method."),
            Use(Slot.REVIEW_METRIC, Status.RETIRED,
                "Strict issue coverage: a canonical issue list per paper, then a binary "
                "coverage judge.",
                reason="A review metric measures a review. Retired with the "
                       "review-generation pipeline: nothing in this repo produces a whole "
                       "review any more, so there is nothing for it to measure."),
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
            Use(Slot.HYBRID_STAGE, Status.RETIRED,
                "Replaced single-pass review generation with generate → critique → flag → "
                "refine. Arms were truncations of that chain.",
                reason="Retired with the review-generation pipeline: it produced or "
                       "measured whole reviews, and nothing here produces one any more."),
            Use(Slot.REVIEW_METRIC, Status.RETIRED,
                "Informativeness R_info, conviction, hedging, sentiment-rating coupling and "
                "leniency, applied to every arm.",
                reason="Retired with the review-generation pipeline: it produced or "
                       "measured whole reviews, and nothing here produces one any more."),
            Use(Slot.SCORE_CHECK, Status.RETIRED,
                "Score-critique consistency, made operational: a judge reads the review with "
                "every numeral removed and reconstructs the scores, so a score the prose does "
                "not support becomes detectable.",
                reason="It reads a review's prose, and reviews are no longer produced here. "
                       "The one retired harness worth rebuilding first if review generation "
                       "returns — it needs only the prose and the scores."),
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
            Use(Slot.HYBRID_STAGE, Status.RETIRED,
                "The audit's findings turned into an intervention: review generation with a "
                "fairness clause forbidding style rewards and critical-topic penalties.",
                reason="Retired with the review-generation pipeline: it produced or "
                       "measured whole reviews, and nothing here produces one any more."),
            Use(Slot.REVIEW_METRIC, Status.NOT_APPLICABLE,
                "Its features describe the submission, not the review.",
                reason="Length, lexical diversity and reading level are measured on the paper "
                       "being reviewed; they say nothing about whether a review is good, so "
                       "they belong in the score check rather than in review quality."),
            Use(Slot.SCORE_CHECK, Status.RETIRED,
                "Whether a dimension score is explained by the submission's writing style "
                "rather than its merit — measured against the human score as control, then "
                "projected back out fold-safely to see whether the classifier survives.",
                reason="Its features are measured on the *submission*, so the idea survives "
                       "the pipeline's removal, but the implementation scored arm reviews. "
                       "Rebuilding it against scoring arms is real work, not a rename, so it "
                       "is retired rather than quietly half-ported."),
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

    # Scoring arms are validated by their own package.
    try:
        from experiments.p04_e1_dim_agent_ablation.arms import validate as _validate_scoring
        problems += _validate_scoring()
    except ImportError:  # the ablation package is optional at import time
        pass
    return problems


def eval_packages() -> list[tuple[PriorWork, Use]]:
    """Every built use-case-2 harness, in slot order — the things that do the measuring."""
    return [(w, u) for slot in (Slot.REVIEW_METRIC, Slot.SCORE_CHECK)
            for w in PRIOR_WORK
            for u in [w.use(slot)] if u and u.built]


# ── scoring arms: the configurations that produce comparable numbers ───────────────
# A scoring arm is one configuration of the dimension scorer — which backend, which
# per-dimension context recipe, which dimension subset. It belongs to no prior work, which is
# why it is a separate surface from `Use`: the paper × slot matrix above records *what we
# borrowed from whom*, and an internal configuration sweep borrowed nothing.
#
# They are reachable from here so the registry stays the one place to ask "what arms exist".
# Their `scores_<arm_id>.json` artifacts are what `common.dimension_scores.find` globs, and
# `p01_e2_novelty_gate` checks its originality gate against exactly this list.

def scoring_arms() -> tuple:
    """scoring configurations from ``p04_e1_dim_agent_ablation``.

    Imported lazily: the ablation package imports ``paperlib``, and ``registry`` is
    imported by tests and by the dashboard, neither of which should pay for that.
    """
    from experiments.p04_e1_dim_agent_ablation.arms import ALL_ARMS
    return ALL_ARMS


def scoring_arm_by_id(arm_id: str):
    return next((a for a in scoring_arms() if a.arm_id == arm_id), None)


# ── the printed map ───────────────────────────────────────────────────────────────

_MARK = {Status.SHIPPED: "shipped", Status.HELD: "held", Status.DEFERRED: "deferred",
         Status.NOT_APPLICABLE: "—", Status.RETIRED: "retired"}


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
    lines = ["Prior work is filed by what we use it for, not by its topic.",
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

    lines.append("scoring arms (configurations of the dimension scorer):")
    try:
        for arm in scoring_arms():
            lines.append(f"  {arm.arm_id:<26} {arm.label}")
    except ImportError:
        lines.append("  (p04_e1_dim_agent_ablation not importable)")

    lines.append("")
    lines.append("harnesses (they do the measuring):")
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
