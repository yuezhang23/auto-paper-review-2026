# `novelty_rag/` — a reviewer-grounded novelty tester

**The question this package answers:** when a real ICLR reviewer argued a paper was not novel and
named the work that anticipated it, does a retrieval system independently surface that work — and
does a judge, given it, reach the reviewer's conclusion?

`review_pipeline/` already has the judgment machinery, and
`experiments/p01_e2_novelty_gate/` implements it to a published contract (DeepReviewer 2.0: ≤3
quote-verified claims, a tri-state matched-setting comparability gate, four conservative verdict
tags). What was missing is any way to know whether it works. Its own `REFERENCE.md` names why:

> We build the pool from the target's own References plus any cached Module 3 retrieval… This is
> strictly weaker and it is **the dominant limitation of this package** — a paper does not cite
> the work that scoops it.

Measured over the papers we have: **1 of 13** id-carrying reviewer-named works appears in its own
target's reference list. A citation-only pool caps out near **8% recall**. That is the number this
package exists to beat, and the reason it needed a benchmark before it needed a retriever.

## Two halves, deliberately separate

| | |
| --- | --- |
| **`bench/`** | Builds and scores the oracle. **Frozen** — the `prepare.py` of `karpathy/autoresearch`. |
| **`system/`** | The thing under test. Its only tunable surface is `system/policy.yaml` — the `train.py`. |
| **`loop/`** | Drives one against the other, keeping or discarding each change against an append-only ledger. |

Freezing the evaluator is not tidiness. Quoting autoresearch's own `program.md`, the separation
"stops the agent from making the test easier instead of the model better."

## Three boundaries that are load-bearing

1. **This package may import `review_pipeline.*`; it must not import `experiments.*`.** An AST
   scan enforces it (`tests/test_boundaries.py`). The tests themselves *may* — that asymmetry is
   what lets the vendored adjudication contract be diffed against its upstream source without the
   shipped code taking the dependency.
2. **`bench/` never imports the system it measures.** Otherwise the metric becomes a function of
   the thing being optimized, and a policy could influence its own score without anyone touching
   `bench/`.
3. **The gold set never reaches the system.** `bench/` projects a `public.json` holding only what
   the system is allowed to know; every prompt the system sends is logged and scanned for gold
   needles before any metric is emitted. A contaminated run cannot be scored.

## Why the gold set is typed

A reviewer's novelty argument names things of genuinely different kinds. Paper 532's reviewer
named *ListNet*, *ListMLE* and *RocketQA* in the same breath as *BEIR* and *MTEB*. Only the first
three are papers being claimed as prior art; scoring retrieval recall over all five would put two
items in the denominator that no retriever could ever "find". So the model states a **type** and
our code derives the **role** (`bench/schemas.py: ROLE_BY_TYPE`) — a model asked "is this a
retrieval target?" answers to please the question; asked "is this a paper, a benchmark, or a
research area?" it answers a question about the world.

## Why the citation split is three-way

Paper 505's reviewer wrote *"major ideas are also present in FineFilter, SCMRAG, and SIM-RAG.
**Authors need to cite these works.**"* Its markdown mentions FineFilter ten times — in an
appendix section added *in response*, still containing the sentence *"In the revised version, we
will explicitly acknowledge them as concurrent work."*

So a gold work is one of:

- **`named_in_body`** — the paper discusses it by name. Retrieval is **void**: the answer is in
  the input. Quarantined and reported.
- **`cited_only`** — in the bibliography, not engaged. A *contextualization* failure. Retrieval
  here mostly measures bibliography parsing, which is deterministic and already solved.
- **`absent`** — nowhere in the paper. A **genuine scoop**, and the only stratum that measures
  what this system adds.

Which is why the headline metric is `recall_absent_at_20` and not plain recall. Measured on the
five papers that have both markdown and gold, the `absent` stratum is well populated — paper 585
has 8 of 8, paper 532 has 8 of 9.

**If you are generating the paper markdown: use the *submitted* version, not the camera-ready or
the latest arXiv posting.** OpenReview retains the original submission as a separate revision.
The later versions carry citations added in response to precisely the reviewers whose arguments
form the oracle.

## Status

Built and tested (128 tests, no network, no API calls):

```
core/     corpus ids stats cache envelope mdfmt llm     the self-contained spine
bench/    schemas                                        vocabularies, MINE_TOOL, record shapes
tests/    corpus ids stats schemas cache envelope mdfmt llm boundaries
```

Not yet built: `bench/{mine,label,citations,resolve,goldset,firewall,oracle,metrics,audit,report,run}`,
all of `system/`, all of `loop/`. Build order and the full design are in the approved plan.

```bash
python -m pytest novelty_rag/tests -q                    # 0 API calls
python -m novelty_rag.core.corpus --describe             # 0 API calls
```

## Prerequisite

A free `SEMANTIC_SCHOLAR_API_KEY`. This is a throughput constraint rather than an accuracy one —
probed keyless with backoff, S2 search returns the correct paper as top-1 for the hard acronym
cases — but the resolver and the per-claim retrieval channel need several queries per paper across
~90–300 papers, and every quick keyless attempt returned HTTP 429. arXiv search is **not** a
substitute: `ti:"FineFilter"` returns nothing, `all:"SIM-RAG"` returns unrelated papers, and many
reviewer-named works are non-arXiv venue papers.
