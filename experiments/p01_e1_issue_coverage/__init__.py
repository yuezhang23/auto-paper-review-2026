"""**p01 · use case 2.1 (review metric)** — strict issue coverage, the project's headline
measure of how well a generated review contains what humans actually said.

The user's ask — "display human and AI reviews in parallel and highlight the AI content
that matches the human reviews" — is exactly what DeepReviewer 2.0 formalizes as *strict
issue coverage*, so we adopt their protocol rather than inventing a similarity heuristic:

1. **Canonical issue list** (:mod:`experiments.p01_e1_issue_coverage.issues`) — extract the concerns
   the human committee actually raised, semantically de-duplicated across reviewers, each
   tagged major/minor and given one category from an 8-way taxonomy. Computed **once per
   paper** and reused by every arm, so adding an arm never re-extracts issues.
2. **Strict binary coverage judge** (:mod:`experiments.p01_e1_issue_coverage.coverage`) — for each
   issue, does the candidate review raise the same concern? Label 1 only on concrete
   semantic overlap; a vague or passing mention scores 0. The judge must return a verbatim
   quote from the candidate, which is what the renderer highlights. A reverse pass maps the
   candidate's own concerns back, so we can also report what it raised that no human did.
3. **Render + measure** (:mod:`experiments.p01_e1_issue_coverage.render`, :mod:`.metrics`) — per-paper
   side-by-side markdown, and overall/major/minor coverage with critical miss rate and
   paper-clustered bootstrap CIs.

Both LLM steps are cached per paper and resume by key, so a rerun costs nothing.
"""
from experiments.p01_e1_issue_coverage.schemas import (
    COVERAGE_TOOL,
    EXTRA_ISSUE_TOOL,
    ISSUE_CATEGORIES,
    ISSUE_LIST_TOOL,
)

EXPERIMENT = "p01_e1_issue_coverage"

__all__ = ["EXPERIMENT", "ISSUE_CATEGORIES", "ISSUE_LIST_TOOL", "COVERAGE_TOOL", "EXTRA_ISSUE_TOOL"]
