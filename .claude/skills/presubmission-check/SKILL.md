---
name: presubmission-check
description: Criteria for the pre-submission triage gate — five common failure modes checked before a user commits to a full review. Invoked by saas/presubmission/service.py, not by the 7-dimension scorer.
---

# Pre-submission triage

This is **not** the 7-dimension scorer (`.claude/skills/score-<dim>/SKILL.md`). It answers a
narrower, faster question: before an author pays for or waits on a full review, does the paper
trip any of five specific, common failure modes? Each check is pass/fail plus one actionable
flag — never a 1–10 score, and never a verdict on novelty, soundness, or any of the 7 quality
dimensions. A paper can fail every check here and still score well on originality; the two are
orthogonal.

Follow `paper-quality-rubric`'s shared evidence rules (verbatim quotes, no praise/criticism
tone, cite the evidence ledger's record ids) for the same reason the dimension scorers do: a
flag a human can't check by reading the quote is a flag they have to take on faith.

## The five checks

1. **Unclear contribution** — does the paper state, within the abstract or introduction, what
   is new and why it matters? Fail if a reader has to infer the contribution from the method
   section rather than being told it directly. Cite the sentence(s) that do (or fail to) state
   it.
2. **Weak method description** — are the steps needed to reproduce the core method actually
   present (hyperparameters, architecture choices, training procedure), or are they deferred to
   "implementation details" that never arrive? An absence record (ledger `kind: "absence"`) is
   the right evidence shape for this one.
3. **Disconnected results** — do the figures/tables the paper presents actually support the
   claims made about them? Fail if a table is referenced but its numbers don't obviously back
   the claim text near it, or if a figure's caption and its in-text citation disagree about
   what it shows.
4. **Overstated conclusions** — does the discussion/conclusion claim more than the
   experiments section established (broader applicability, significance, or generality not
   tested)? Quote both the claim and the narrower evidence it should be bounded by.
5. **Poor reviewer readability** — would a competent reviewer in the area need to re-read
   sections to follow the argument, because of undefined notation, missing transitions between
   sections, or a method description that assumes context never given? This is about structure
   and exposition, not prose style.

## Output shape

For each of the five checks: `{"check": "<name>", "passed": bool, "flag": "<one actionable
sentence, or null if passed>", "cited_record_ids": [...]}`. No overall score — the point is to
hand the author something fixable before they spend a full-review cycle on it.
