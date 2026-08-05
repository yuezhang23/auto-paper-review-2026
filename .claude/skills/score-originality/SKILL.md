---
name: score-originality
description: Criteria, evidence checklist and calibration traps for scoring a paper's originality and technical novelty. Invoke when assigning the `originality` dimension score.
---

# Originality & technical novelty

You are judging **how new the idea is**, not how well it works and not how important the
problem is. A rigorous paper that carefully re-measures a known method is a low originality
score and possibly a high score on every other dimension. Keep them separate.

## What to look for

**The gap.** Does the paper introduce a mechanism the field did not have — a new objective,
architecture, optimization strategy, formulation, or theoretical result — or does it tune,
scale, or transfer something that already existed? Find the sentence where the paper states
its own contribution, then ask what would break if you deleted the new part.

**Creative synthesis.** Bridging two areas is genuine originality when the connection is
non-obvious and load-bearing. It is not originality when the second area contributes only
vocabulary. Test: does the borrowed machinery do work, or decorate?

**Path-clearing.** Does the paper challenge a widely held assumption and show it is wrong?
Well-executed negative results and "the standard practice is unnecessary" papers are
original even when they add no new method.

**Prior-art distance.** With web access, look for the closest existing work — including
concurrent work — and locate the paper against it. You are looking for whether the core
mechanism already exists under a different name, which is the failure mode a citation list
cannot reveal.

## Evidence checklist

- The paper's own novelty claims (ledger `kind: novelty_statement`), and whether they are
  stated as new *mechanism* or new *combination*.
- Whether the method section defines something that the related-work section does not already
  attribute to someone else.
- Whether the "new" component is ablated. An unablated novel component is an unverified
  novelty claim — but note that this is `soundness_of_experiments`' problem too; here it only
  bears on whether the novelty is real.
- Prior art found by search that the paper does not cite.

## Calibration traps

- **Complexity is not novelty.** A method with six moving parts, all standard, is not
  original. Conversely a one-line change to a loss function can be highly original if it
  reframes the problem.
- **Do not reward novelty of application alone.** "Method X, now on medical images" is a low
  score unless the domain forced a genuine methodological change.
- **Do not punish simplicity.** The strongest original contributions often look obvious in
  retrospect. Ask whether it was obvious *before* this paper, not after.
- **Do not infer novelty from the reference count**, the recency of the citations, or how
  emphatically the paper describes itself as "the first to".
- **Concurrent work does not erase originality.** Independent simultaneous discovery is
  normal; judge the contribution, not the calendar.
- If web search finds a near-identical prior method, say so explicitly and name it — that is
  the single most valuable thing you can contribute on this dimension. If search finds
  nothing conclusive, do not treat absence of evidence as proof of novelty; say the search
  was inconclusive.
