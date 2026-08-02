"""**p02 · use case 1.2 (hybrid stage)** — Co-Reviewer's 4-agent loop replacing v0's Stage 9a.

Prior work: Bharti, Dalal & Panchal, *Co-RevieweR: can AI review like a human?*,
Scientometrics (2026) — ``prior_work/p02_coreviewer.pdf``. The same paper also supplies a
metric suite (use case 2.1), which lives in :mod:`experiments.p02_e1_review_quality`, and a
score check (2.2) in :mod:`experiments.p02_e2_score_recovery`.

v0 generates a review in one pass. Co-Reviewer replaces that with a sequential
chain, formally ``R(k+1) = A_revise(A_flag(A_crit(R(k))))``:

1. **Generator** — the draft review. This is v0's ``generate_review`` unchanged,
   which is what makes the comparison an ablation rather than a rewrite.
2. **Evaluator** — audits the draft for thoroughness, internal coherence, and consistency
   between the written critique and the assigned scores; flags vagueness, coverage gaps,
   hedging, and tone problems.
3. **Mismatch flagger** — cross-checks draft against critique for score/critique
   inconsistencies, unwarranted scores, and logical gaps.
4. **Refiner** — merges everything into the final review with scores realigned to the
   critique.

Arms (``v0_replica`` → ``coreviewer2`` → ``coreviewer4``) are chain truncations, which is the
honest way to reproduce the paper's stage-wise progression: agents 2 and 3 emit critiques,
not reviews, so "the review after agent 2" does not exist as an artifact.

Every arm emits the same ``ILCRReview`` shape — ``REFINE_TOOL`` reuses v0's
``REVIEW_TOOL`` parameter schema verbatim — so the coverage judge, the dimension aligner and
the classifier all keep working across arms without special-casing.
"""
from experiments.common.cache import register_stage

EXPERIMENT = "p02_g2_coreviewer_chain"

#: Stage keys this experiment adds. Registered here rather than in ``infra/cache.py`` so the
#: v0 never learns experiment vocabulary.
#:
#: The draft and its critique depend only on (paper, prompt) — identical for every arm — so
#: they live in the shared cache layer and are paid for once. Only the flag and refine steps
#: are arm-private. That is what makes three arms cost ~5 calls per paper instead of 9.
STAGE_AGENT1 = "cr_agent1"
STAGE_CRITIQUE = "cr_critique"
STAGE_FLAGS = "cr_flags"
STAGE_FINAL = "cr_final"

register_stage(STAGE_AGENT1, "cr_agent1.json")
register_stage(STAGE_CRITIQUE, "cr_critique.json")
register_stage(STAGE_FLAGS, "cr_flags.json")
register_stage(STAGE_FINAL, "cr_final.json")

#: Stages that must not be shared between arms.
PRIVATE_STAGES = frozenset({STAGE_FLAGS, STAGE_FINAL})

__all__ = ["EXPERIMENT", "STAGE_AGENT1", "STAGE_CRITIQUE", "STAGE_FLAGS", "STAGE_FINAL",
           "PRIVATE_STAGES"]
