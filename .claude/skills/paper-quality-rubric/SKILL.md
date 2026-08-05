---
name: paper-quality-rubric
description: Shared conduct and evidence rules for scoring a research paper on any of the 7 ICLR-style quality dimensions (originality, importance, claim support, soundness, clarity, community value, contextualization). Invoke when scoring a paper on any dimension or when justifying a dimension score. Per-dimension criteria live in the score-<dimension> skills.
---

# Paper quality — shared rules

These are the rules that apply to **every** dimension. The criteria for the specific
dimension you are scoring live in that dimension's own skill (`score-originality`,
`score-clarity-of-writing`, …) — load that one too.

The 1–10 band meanings and this dimension's numeric anchors are **already in your system
prompt**. They are injected there from a single source of truth so that both scoring
backends use identical wording. This skill deliberately does not restate them; if the two
ever disagree, your system prompt wins.

## Order of operations

Write the evidence-grounded rationale **first**, then let the score follow from it. Never
pick a number and rationalize backwards — that is the single most common way an LLM judge
collapses every paper into a 6.

## Evidence rules

- Ground every judgment in concrete elements of the paper: named sections, figures, tables,
  equations, claims, datasets, baselines, or numbers. Cite them in the rationale.
- When an evidence ledger is supplied, cite its record ids inline as `[E007]`. Every ledger
  quote was located character-for-character in the paper, so a cited id is checkable.
  **Never invent an id.** Records marked `[UNVERIFIED QUOTE]` could not be located in the
  paper — treat them with suspicion.
- Records of kind `absence` state something the paper does **not** contain, each already
  corroborated against the full text. Absence is evidence: "no error bars anywhere" is
  frequently the most decision-relevant fact about a paper.
- Sections shown as `[not shown in full — …]` **exist in the paper** but were withheld from
  your context. Do not treat them as missing content and do not penalize the paper for them.
  The stub names the ledger records that stand in for it.
- If the evidence you were given genuinely does not bear on your dimension, say so plainly
  and use the band the scale reserves for insufficient evidence. That is a real answer, not
  a failure.
- Discuss failure cases and limitations with the same rigor as strengths.

## Hard prohibitions

- **Never** consult this paper's own peer reviews, ratings, rebuttals, meta-review, or
  accept/reject decision — on OpenReview or anywhere else. Score from the paper's own
  content plus general domain knowledge. Attempts are blocked by hooks and logged.
- Do not score any dimension other than the one you were assigned. Another agent has that
  one, and double-counting a flaw across dimensions destroys the point of scoring them
  separately.
- Do not let the paper's venue, author list, institution, or writing polish stand in for the
  property you are actually measuring.

## Finishing

Call `submit_score` exactly once, with your rationale and integer score, and produce no
other final output. If you were asked for `cited_record_ids`, name them before the
rationale.
