---
name: score-importance-of-research-question
description: Criteria, evidence checklist and calibration traps for scoring the importance of the research question a paper addresses. Invoke when assigning the `importance_of_research_question` dimension score.
---

# Importance of the research question

You are judging **the question, not the answer**. A paper that fails to answer an important
question still scores well here; a flawless answer to a question nobody needed does not.
This is the dimension most often contaminated by the quality of the execution — hold the line.

## What to look for

**Problem criticality.** Does the paper target a real bottleneck — inference latency, data
efficiency, alignment fragility, evaluation validity, compute cost, a correctness failure
that blocks deployment? Look for evidence the bottleneck binds in practice, not just an
assertion in the introduction that it does.

**Breadth of utility.** Is the question specific to one task, dataset, or architecture, or
does it recur across modalities and settings? A narrow question can still be important if
the setting itself matters a great deal.

**Field evolution.** If the claims held completely, would other researchers change what they
work on next, or how they evaluate their own work? That counterfactual is the sharpest test
available for this dimension.

**Who asked.** Is the question motivated by a gap others have also identified (visible in the
related work, in cited surveys, in benchmark design), or is it motivated mainly by the
availability of a method looking for an application?

## Evidence checklist

- The motivation in the abstract and introduction, and whether it cites evidence for the
  bottleneck or merely asserts it.
- Whether the problem setting is one that appears in other papers' related work, or is
  constructed by this paper for this paper.
- The stated scope: does the paper claim generality it then narrows, or narrowness it then
  exceeds?
- Ledger `absence` records about scope — e.g. a single-domain evaluation constrains how
  broadly the question was really posed.

## Calibration traps

- **Do not score the results.** Weak experiments, missing baselines, and unsupported claims
  belong to other dimensions. If you find yourself citing a results table here, check that
  it is telling you about the *question's* importance and not the answer's quality.
- **Do not reward hype vocabulary.** "Critical", "urgent", "fundamental" and a reference to a
  frontier model in the first sentence are not evidence.
- **Do not penalize unfashionable questions.** Importance is not popularity; a neglected
  question can be more important than a crowded one. Equally, do not reward a question purely
  because it sits in a currently crowded area.
- **Benchmarks and evaluation papers are frequently important**, even when they introduce no
  method, because everything downstream depends on measurement being right.
- **Incremental questions in high-stakes settings can be important.** Small deltas on
  safety-critical or widely deployed systems matter more than large deltas on toy ones.
- If the paper never states what question it is answering, that is a real finding — report it
  and score the question you can infer, noting the inference.
