# Prior work

Papers that drive the experiments in `experiments/`. PDFs are git-ignored (~30 MB of
published papers); this index records where each came from and what it is used for.

A paper is filed by **what we use it for**, not by its topic. There are four uses, and one
paper commonly fills several — DeepReviewer 2.0 alone supplies a model, a metric and a score
check. Every experiment package is named `pNN_<slot>_<what it does>`, so the mapping from
paper to experiment is readable off a directory listing.

| slot | use case | question |
|---|---|---|
| `g1` | **1.1** external baseline | Can the paper's own model write our reviews? Then it is an arm in its own right. |
| `g2` | **1.2** hybrid stage | Does replacing one of our stages with the paper's method produce better reviews? |
| `e1` | **2.1** review metric | Does the paper give a better way to measure review quality? |
| `e2` | **2.2** score check | Does the paper give a way to verify a dimension score rather than trust it? |

**Use case 1 is retired.** The review-generating pipeline those slots plugged into was removed
from this repo, so every 1.1 and 1.2 package went with it, along with the two review metrics
that scored a review's prose. The rows below keep them listed as *retired* rather than
deleting them: what a paper was used for is part of this index's job, and "we built it and
dropped it" is a different fact from "we never looked". `experiments/registry.py` carries the
same statuses in code.

## p01 — DeepReviewer 2.0

`p01_deepreviewer2.pdf` · Weng et al., *DeepReviewer 2.0: A Traceable Agentic System for
Auditable Scientific Peer Review*, [arXiv:2604.09590](https://arxiv.org/abs/2604.09590) ·
code: [`ResearAI/DeepReviewer-v2`](https://github.com/ResearAI/DeepReviewer-v2)

| slot | status | what we take | package |
|---|---|---|---|
| 1.1 | *retired* | The open-weight DeepReviewer-7B/14B models as arms of their own. The model itself is still in use: the same notebook pattern now runs DeepReviewer on the *novelty* task. | see 2.2 |
| 1.2 | *deferred* | The traceable claim–evidence–risk ledger replacing review generation. Its ledger anchors every claim to a page and paragraph, and our converted markdown carries no such anchors — reproducing it would measure our imitation rather than their method. | — |
| 2.1 | *retired* | Strict issue coverage: a canonical issue list per paper, then a binary coverage judge. It measures a review, and no review is produced here now. | — |
| 2.2 | **shipped** | The matched-setting novelty gate, rebuilt as a check on the `originality` dimension. | `experiments/p01_e2_novelty_gate/` |

## p02 — Co-RevieweR

`p02_coreviewer.pdf` · Bharti, Dalal & Panchal, *Co-RevieweR: can AI review like a human?*,
Scientometrics (2026), [doi:10.1007/s11192-026-05557-6](https://doi.org/10.1007/s11192-026-05557-6)

| slot | status | what we take | package |
|---|---|---|---|
| 1.1 | *n/a* | A prompting architecture over a commercial API, not a downloadable model. | — |
| 1.2 | *retired* | Generate → critique → flag → refine, replacing single-pass review generation. Arms are chain truncations. | — |
| 2.1 | *retired* | Informativeness `R_info`, conviction, hedging, sentiment–rating coupling, leniency — applied to every arm, not only to the chain that motivated them. | — |
| 2.2 | *retired* | Score–critique consistency, made operational: a judge reconstructs the scores from the review with every numeral removed. | — |

## p03 — LLM-REVal

`p03_llm_reval.pdf` · Anonymous, *LLM-REVal: Can We Trust LLM Reviewers Yet?*, ICLR 2026
submission

| slot | status | what we take | package |
|---|---|---|---|
| 1.1 | *n/a* | Its reviewer is a stock commercial model behind a prompt — not a distinct system. | — |
| 1.2 | *retired* | The audit's findings as an intervention: review generation plus a fairness clause. | — |
| 2.1 | *n/a* | Its features (length, lexical diversity, reading level) are measured on the *submission*, so they say nothing about whether a review is good. They belong in the score check. | — |
| 2.2 | *retired* | Whether a dimension score is explained by writing style rather than merit, with the human score as control and a fold-safe residualization. | — |

`python -m experiments.registry` prints this mapping live, together with which arms each
paper currently has on disk.

## Adding the next paper

0. **Look for released code first.** A paper describes a method; the repo is what produced
   its numbers, and where they disagree the repo wins. Quote the relevant contract into a
   `REFERENCE.md` next to your implementation and record every deviation. Skipping this on
   p01 cost us a silently inverted decision rule — see
   `experiments/p01_e2_novelty_gate/REFERENCE.md`.
1. Save it as `prior_work/p04_<short-name>.pdf` and add a section above.
2. **Walk all four slots**, and declare every one of them in `experiments/registry.py` —
   including the empty ones, with a reason. The reason is the point: it lets a later reader
   tell "we looked and there is nothing there" from "we never looked". `registry.check()`
   fails the test suite if a slot is left undeclared or a deferral carries no reason.
3. Create `experiments/p04_<slot>_<name>/` for each filled slot — one package per use, never
   one package per paper. Everything downstream (the coverage judge, the review-quality
   harness, the side-by-side render, the cross-experiment comparison and its charts) picks a
   new arm up with no further wiring.

## Contributions deliberately not adopted (yet)

- **DeepReviewer 2.0's full traceable-review pipeline** — see the p01 · 1.2 row above.
- **Co-Reviewer's BLEURT metric** — a large checkpoint for a measurement ROUGE and the
  optional BERTScore/SBERT extras already cover.
- **LLM-REVal's research-agent simulation** (LLM writes a paper, LLM reviews it, LLM
  revises) — out of scope: our corpus is real ICLR submissions with real decisions.

## Licensing note

The DeepReviewer and CycleReviewer model weights used in
`experiments/p01_e2_novelty_gate/notebook/` carry custom licenses that **forbid use for official
peer review in any capacity**. They are used here only as an offline research baseline on
submissions whose decisions are already public; no output is submitted to a venue or shown
to an author.
