"""The ablation grid: which scoring configurations this experiment runs.

An arm here is a *scoring configuration*, not a review-producing system — backend, agent
variant, dimension subset, vendor. Each is one flag combination on
``scorer.score_paper_detailed``, which is deliberate: the sweep runs exactly the code path a
user gets from the CLI, so nothing measured here is an artifact of the harness.

``arm_id`` is a stable data key. It names ``scores_<arm_id>.json`` on disk, which
``experiments.common.dimension_scores.find`` globs for — so a full-7-dimension arm registered
here becomes visible to the novelty gate and the comparison report with no further wiring.
Renaming one discards paid-for judgements.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from review_pipeline.infra.tools import DIMENSIONS

#: The two dimensions the default agents grant web access to, and the only ones where
#: prior-art lookup is the object of judgement rather than a convenience.
WEB_DIMENSIONS = ("originality", "contextualization_relative_to_prior_work")


@dataclass(frozen=True)
class ScoringArm:
    """One scoring configuration."""

    arm_id: str
    label: str
    backend: str                                  # "grounded" | "agents"
    variant: str = "default"                      # .claude/scoring-agents/variants.yaml
    dimensions: tuple[str, ...] | None = None     # None → all 7
    vendor: str = "deepseek"                      # Pass A + the grounded backend
    agent_vendor: str | None = None               # agents backend (None → $SCORE_AGENT_VENDOR)
    order: int = 0
    description: str = ""
    #: Compared against this arm in the report. None for the reference arm itself.
    baseline: str | None = None

    @property
    def dims(self) -> tuple[str, ...]:
        return self.dimensions or tuple(DIMENSIONS)

    @property
    def is_full(self) -> bool:
        """Whether this arm scores all 7 dimensions.

        Only full arms feed the shared ``scores_<arm>.json`` that downstream harnesses read —
        ``dimension_scores.flatten`` drops any paper missing a dimension rather than filling a
        default, so a subset arm would contribute nothing but confusion there.
        """
        return len(self.dims) == len(DIMENSIONS)

    @property
    def needs_ledger(self) -> bool:
        return self.variant not in ("noledger",)

    def config(self) -> dict:
        """The identity of this arm, for the run manifest."""
        return {
            "arm_id": self.arm_id,
            "backend": self.backend,
            "variant": self.variant,
            "dimensions": list(self.dims),
            "vendor": self.vendor,
            "agent_vendor": self.agent_vendor,
        }


#: The default grid. Each non-reference arm isolates exactly one variable against `sc_grounded`
#: or `sc_agents`, so a delta has a single candidate cause.
ARMS: tuple[ScoringArm, ...] = (
    ScoringArm(
        "sc_grounded", "grounded · one context", "grounded", order=0,
        description="The shipped default: one context, one call, all 7 dimensions, each citing "
                    "the ledger. The reference every other arm is measured against.",
    ),
    ScoringArm(
        "sc_agents", "agents · tailored context", "agents", order=10, baseline="sc_grounded",
        description="One agent per dimension, each shown only the sections its "
                    ".claude/scoring-agents/ recipe selects. The architecture the redesign "
                    "replaced.",
    ),
    ScoringArm(
        "sc_agents_fullraw", "agents · full paper each", "agents", variant="fullraw",
        order=11, baseline="sc_agents",
        description="One agent per dimension, every agent shown the identical full paper. "
                    "Against sc_agents this isolates context tailoring; against sc_grounded it "
                    "isolates the multi-agent split with context held constant.",
    ),
    ScoringArm(
        "sc_agents_silent", "agents · silent omission", "agents", variant="silent",
        order=12, baseline="sc_agents",
        description="Withheld sections vanish instead of appearing as visible stubs — the "
                    "pre-redesign behaviour. The delta is what the bug cost, in score points.",
    ),
    ScoringArm(
        "sc_agents_noledger", "agents · no evidence ledger", "agents", variant="noledger",
        order=13, baseline="sc_agents",
        description="Agents score from section text alone. Isolates how much of the grounding "
                    "comes from Pass A rather than from the prose.",
    ),
    ScoringArm(
        "sc_agents_noweb", "agents · no web access", "agents", variant="noweb",
        order=14, baseline="sc_agents",
        description="Web tools off for originality and contextualization too. Isolates the one "
                    "capability the agents backend has that the grounded backend does not.",
    ),
)

#: Arms scoring a single dimension. Excluded from the default sweep because they answer a
#: different question — what a per-dimension iteration loop costs — and because a subset arm
#: contributes nothing to the 7-dimension downstream harnesses. Run with `--arms`.
SINGLE_DIMENSION_ARMS: tuple[ScoringArm, ...] = tuple(
    ScoringArm(
        f"sc_agents_only_{dim[:12]}", f"agents · {dim} alone", "agents",
        dimensions=(dim,), order=20 + i, baseline="sc_agents",
        description=f"One agent, {dim} only. On the agents backend this costs a seventh of a "
                    "full run; on grounded it would cost nearly the same as all seven, which "
                    "is the asymmetry that justifies keeping both backends.",
    )
    for i, dim in enumerate(WEB_DIMENSIONS)
)

ALL_ARMS: tuple[ScoringArm, ...] = tuple(
    sorted(ARMS + SINGLE_DIMENSION_ARMS, key=lambda a: a.order)
)

REFERENCE_ARM = "sc_grounded"


def by_id(arm_id: str) -> ScoringArm | None:
    return next((a for a in ALL_ARMS if a.arm_id == arm_id), None)


def resolve(arm_ids: list[str] | None) -> list[ScoringArm]:
    """Selected arms in display order; the default grid when nothing is named."""
    if not arm_ids:
        return list(ARMS)
    out: list[ScoringArm] = []
    for arm_id in arm_ids:
        arm = by_id(arm_id)
        if arm is None:
            known = ", ".join(a.arm_id for a in ALL_ARMS)
            raise SystemExit(f"unknown arm {arm_id!r}. Known arms: {known}")
        out.append(arm)
    return sorted(out, key=lambda a: a.order)


def validate() -> list[str]:
    """Structural problems with the grid above. Empty means consistent."""
    problems: list[str] = []
    seen: set[str] = set()
    for arm in ALL_ARMS:
        if arm.arm_id in seen:
            problems.append(f"duplicate arm_id {arm.arm_id!r}")
        seen.add(arm.arm_id)
        if arm.backend not in ("grounded", "agents"):
            problems.append(f"{arm.arm_id}: unknown backend {arm.backend!r}")
        if arm.backend == "grounded" and arm.variant != "default":
            problems.append(
                f"{arm.arm_id}: variant {arm.variant!r} has no meaning on the grounded backend "
                "— variants configure the per-dimension agents"
            )
        if arm.baseline and arm.baseline not in seen and by_id(arm.baseline) is None:
            problems.append(f"{arm.arm_id}: baseline {arm.baseline!r} is not a known arm")
        bad = [d for d in arm.dims if d not in DIMENSIONS]
        if bad:
            problems.append(f"{arm.arm_id}: unknown dimension(s) {bad}")
    return problems
