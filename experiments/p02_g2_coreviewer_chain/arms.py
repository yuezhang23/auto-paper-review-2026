"""The three chain-truncation arms.

The paper reports a stage-wise progression (agent 1 → agent 4). That progression cannot be
reproduced literally, because agents 2 and 3 emit critiques rather than reviews — "the
review after agent 2" is not an artifact that exists. Truncating the chain is the honest
equivalent and is also the ablation actually worth running: it isolates what each added
agent contributes.

``v0_replica`` runs through the same module with an empty agent list rather than the stock
``TargetUnderstandingModule``, purely so the structured review is persisted. It calls the
identical ``generate_review`` with identical prompts, and shares its draft with the other
arms through the shared cache layer — so the whole three-arm sweep costs about five calls
per paper, not nine.
"""
from __future__ import annotations

from experiments.common.driver import ArmSpec
from experiments.p02_g2_coreviewer_chain import EXPERIMENT, PRIVATE_STAGES
from experiments.p02_g2_coreviewer_chain.module import build_module

#: (name, agents, calls/paper beyond what earlier arms already cached).
_SPECS = (
    ("v0_replica", ()),                       # agent 1 only — the current pipeline
    ("coreviewer2", ("crit", "revise")),    # + evaluator
    ("coreviewer4", ("crit", "flag", "revise")),  # + mismatch flagger
)

#: Marginal LLM calls per paper, assuming the shared draft and critique are already cached.
#: v0_replica pays for the draft; coreviewer2 pays for critique + refine; coreviewer4 reuses
#: the critique and pays for flags + its own refine.
_MARGINAL_CALLS = {"v0_replica": 1, "coreviewer2": 2, "coreviewer4": 2}


def make_arm(name: str, *, context_mode: str = "full", venue: str = "ICLR",
             related_work: bool = False) -> ArmSpec:
    agents = dict(_SPECS)[name]
    return ArmSpec(
        experiment=EXPERIMENT,
        name=name,
        params={"agents": list(agents), "context_mode": context_mode,
                "venue": venue, "related_work": related_work},
        module_overrides={
            "target_understanding": lambda: build_module(agents, context_mode=context_mode)
        },
        private_stages=PRIVATE_STAGES,
        venue=venue,
        skip_related=not related_work,
        skip_fulltext_related=True,
        calls_per_paper=_MARGINAL_CALLS[name] + (12 if related_work else 0),
    )


ARM_NAMES = tuple(name for name, _ in _SPECS)


def build_arms(names, **kwargs) -> list[ArmSpec]:
    unknown = [n for n in names if n not in ARM_NAMES]
    if unknown:
        raise SystemExit(f"unknown arm(s) {unknown}; expected a subset of {list(ARM_NAMES)}")
    # Order matters: 'v0_replica' first populates the shared draft that the others reuse.
    ordered = [n for n in ARM_NAMES if n in set(names)]
    return [make_arm(n, **kwargs) for n in ordered]
