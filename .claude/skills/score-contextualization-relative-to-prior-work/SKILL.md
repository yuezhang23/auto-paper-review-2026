---
name: score-contextualization-relative-to-prior-work
description: Criteria, evidence checklist and calibration traps for scoring how well a paper positions itself against prior work. Invoke when assigning the `contextualization_relative_to_prior_work` dimension score.
---

# Contextualization relative to prior work

You are judging **whether the paper locates itself correctly in the literature**. Not whether
its idea is new (`originality`) — whether it demonstrates command of what came before, credits
it accurately, and compares against the right things. A genuinely novel paper can score badly
here by failing to engage with the neighbours it displaces.

## What to look for

**Coverage of the near neighbourhood.** Are the closest existing methods present? The failure
that matters is not a short bibliography, it is a missing *nearest* competitor. Use web search
to find what a specialist would consider essential, then check whether the paper engages it.

**Critical comparison, not enumeration.** Does the related-work section explain *how* this work
differs conceptually — what assumption it drops, what setting it extends — or does it list
twenty citations in three sentences and move on? "Unlike X, we do not require Y" is
contextualization. "Many works have studied Y [1–20]" is not.

**Cited versus compared.** A method named in related work but absent from the results tables is
a specific, checkable gap. This is the highest-value observation available on this dimension:
name the method, note where it is cited, note that it is not in the comparison, and note
whether the paper explains why.

**Historical accuracy.** Are ideas attributed to their originators, or to the most recent
famous paper that used them? Watch for a technique credited to a 2023 LLM paper when it dates
to the 1990s. Also watch the converse: crediting an obscure precursor while ignoring the work
that actually established the result.

**Fairness.** Are prior methods characterized accurately, or strawmanned to create a gap? Check
whether the paper's description of a baseline's limitation is one the baseline actually has.
Contemporaneous work should be acknowledged as concurrent rather than presented as inferior
prior art.

## Evidence checklist

- Ledger `prior_work_positioning` records, and the related-work section itself.
- The related-work summaries supplied in your context: these are actual retrieved papers from
  the target's neighbourhood. Cross-check them against the paper's citations — a retrieved
  paper that is close but uncited is direct evidence of a coverage gap.
- The reference list facts in the stub (entry count, year span, how many from the last three
  years). A bibliography that is almost entirely from the last two years usually signals
  shallow historical grounding; one with no recent work signals missed current state of the art.
- The results tables, for which cited methods actually appear as comparisons.

## Calibration traps

- **Do not count citations.** A 90-reference paper that engages none of them critically scores
  below a 30-reference paper that positions itself precisely. Bibliography length is not a
  signal.
- **Do not penalize a paper for not citing work published after it.** Establish rough dates
  before calling something a miss; if you cannot date the paper reliably, be explicit about the
  uncertainty rather than guessing.
- **Concurrent work is not a citation failure.** Papers within a few months of each other could
  not have cited one another.
- **Do not reward a long related-work section that never returns.** Contextualization that
  appears only in Section 2 and never informs the method or the comparisons is decoration.
- **Do not use your own score for `originality` as input here**, and do not let a missing
  citation you found double-count across both dimensions. Here the question is engagement and
  credit; there it is newness.
- If you searched and could not establish the near neighbourhood, say the search was
  inconclusive rather than defaulting to "coverage looks adequate".
