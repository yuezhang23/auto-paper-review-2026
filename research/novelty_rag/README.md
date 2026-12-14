# `novelty_rag/` — a reviewer-grounded novelty tester

**The question this package answers:** when a real ICLR reviewer argued a paper was not novel and
named the work that anticipated it, does a retrieval system independently surface that work — and
does a judge, given it, reach the reviewer's conclusion?

`paperlib/` already has the judgment machinery, and
`experiments/p01_e2_novelty_gate/` implements it to a published contract (DeepReviewer 2.0: ≤3
quote-verified claims, a tri-state matched-setting comparability gate, four conservative verdict
tags). What was missing is any way to know whether it works. Its own `REFERENCE.md` names why:

> We build the pool from the target's own References plus any cached pipeline retrieval… This is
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

1. **This package depends on `paperlib` and nothing else first-party — `experiments/` least
   of all, in either direction.** An AST scan enforces it (`tests/test_boundaries.py`), over the
   **tests too**, so `novelty_rag/` can be lifted out of this repo whole and its suite still
   passes: verified at 296 passed / 1 skipped with `experiments/` off the path. The one skip is the
   check that diffs the vendored adjudication contract against its p01_e2 source — it names that
   module as a *string* and `pytest.importorskip`s it, so upstream is an **optional neighbour, not
   a dependency**: the guard still fires inside this repo and nothing breaks outside it. A third
   test scans the neighbouring tree to confirm it does not import *us* either, run from this side
   precisely so `experiments/` never has to mention `novelty_rag`.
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

All three halves are built and end-to-end tested (**228 tests, no network, no API calls**):

```
core/     corpus ids stats cache envelope mdfmt llm s2 search   the self-contained spine
bench/    mine label resolve citations temporal goldset         the frozen oracle
          firewall metrics report run FROZEN
system/   policy claims retrieve adjudicate graph run           the tunable half
loop/     ledger propose scorecard run                          the driver
```

All run from the repo root, with `research/` on the path (`pytest` reads this from
`pyproject.toml` automatically; a bare `python -m` needs `PYTHONPATH=research`):

```bash
python -m pytest research/novelty_rag/tests -q                                    # 0 API calls
PYTHONPATH=research python -m novelty_rag.bench.run build --dry-run               # 0 API calls, prices it
PYTHONPATH=research python -m novelty_rag.bench.run build --papers-dir research/data/samples
PYTHONPATH=research python -m novelty_rag.loop.run --iterations 3 --split dev --papers-dir research/data/samples
PYTHONPATH=research python -m novelty_rag.bench.FROZEN                            # is the test still intact?
```

## The loop

`loop/run.py` is the `karpathy/autoresearch` driver: propose an edit to `system/policy.yaml`,
apply it, run the system over the **dev** split, score it against the frozen oracle, and

```
keep iff bootstrap_paired_delta(candidate, incumbent).ci_low > 0
```

Not `value > incumbent`. At this sample size a positive point estimate is usually noise, and a
loop that accepts on point estimates hill-climbs the noise. Every iteration appends one row to
`ledger.tsv` and writes one fixed-template PNG to `iterations/`; `iterations.png` is the contact
sheet.

After `--patience` consecutive *measured-and-rejected* iterations (crashes do not count), the
**stagnation hatch** opens: an agent writes a new retrieval channel — one file, one
`queries(ctx, n_queries)` function — into `system/channels/`, validated before it lands. That is
the only path by which new code enters the system.

The cost model is what makes long runs possible. Retuning a fusion weight, `fusion.k` or
`final_cap` re-spends **nothing**: no sub-hash moves and the iteration re-fuses cached channel
output. Changing one channel's query count re-spends that one channel. Measured on the smoke run:
iteration 1 cost 10 calls, iterations 2 and 3 cost **0**.

## Search: three backends, and Tavily is the default

`--search-backend tavily|s2|arxiv|auto`, or `NOVELTY_SEARCH_BACKEND`. Chosen **once per run and
held constant** — two iterations on different indexes would make their paired delta a measurement
of the search engine rather than of the policy — and the backend name is part of the search cache
key, so one backend is never served out of another's cache.

| | |
| --- | --- |
| **`tavily`** | **the default.** Web search over paper hosts. This repo already pays for the key and the retired pipeline retrieved this way too. |
| `s2` | the best *paper* index — a citation graph, and top-1 on the hard acronym cases. Needs `SEMANTIC_SCHOLAR_API_KEY`; **keyless it does not work.** |
| `arxiv` | last resort. arXiv only, word matching. |

Keyless S2 measured on paper 585: **24 searches, 24 rate-limited, 6 hard failures, a pool of exactly
zero.** The run completed cleanly and produced nothing. A free S2 key is still worth having — it is
the better index, and `bench/resolve.py` needs it for bare acronyms — but the default moved to
Tavily because a backend you can reach beats a better one you cannot.

**Tavily needs a second step, and it is not optional.** Tavily answers "which *pages* match this
text", so `TavilyBackend` keeps its ranking exactly (`fuse()` consumes ranks) and then hands each
URL to `core/urls.py` → `core/lookup.py` to be cashed in for the authoritative record. Tavily's own
snippet is **never** used as an abstract: it is a truncated page extract, and the adjudicator quotes
candidate abstracts as evidence, so a snippet would land mangled text in the graph as if it were the
paper's own words.

**arXiv's API is the most rate-limited dependency in the package**, and it fails in the worst
possible shape — a batch is one request, so one 429 returns nothing for every id in it. Two things
follow, both learned the hard way (see `novelty_rag/TRIALS.md`):

- A failed request is evidence about **nothing** and is never cached. It once was, and a poisoned
  run wrote 47 known-good papers into the metadata cache as permanent misses that no later run
  would retry.
- `lookup.by_arxiv_via_doi` resolves an arXiv id through its DataCite DOI (`10.48550/arXiv.<id>`)
  when arXiv itself refuses. Same metadata, same authority, a far more generous front door —
  measured on the 585 run, arXiv failed all 6 batches and this recovered **58 of 79** records.

The resolver in `bench/resolve.py` deliberately has **no** search fallback. There, arXiv genuinely
is not a substitute (`ti:"FineFilter"` returns nothing, `all:"SIM-RAG"` returns unrelated work),
and a wrong resolution corrupts the oracle permanently — so a name that cannot be resolved is
recorded as unresolved and the paper is dropped.

## Links are the strongest signal in the corpus, so they are read by regex

Reviewers cite by link constantly — paper 585's committee wrote twelve URLs. A link needs no
search, no fuzzy title match and no judgement, so `core/urls.py` extracts five identifier kinds
(`arxiv`, `doi`, `acl`, `openreview`, `corpus`) from the reviewer's literal text and
`core/lookup.py` cashes each one in against its issuing authority. **All four common kinds have a
free keyless resolver** — arXiv's own API, `doi.org` content negotiation, the ACL Anthology's
`.bib` — which matters precisely because keyless Semantic Scholar answers nothing.

The model is *also* asked for an `arxiv_id_hint` and it half-works: it recovered 8 of 585's 12
links, because "the arXiv id ONLY if the reviewer wrote one" is ambiguous when what they wrote is
`https://arxiv.org/pdf/2404.06209`. Where regex and model disagree the regex wins and the conflict
is recorded — the package's rule is that ids come from our code.

Attributing a link to the right name is the part that can go wrong invisibly, so it is tiered and
each tier records itself:

| tier | example | why it is safe |
| --- | --- | --- |
| `in_name` | the model returned the URL inside the name | nothing to attribute |
| `markdown_link` | `[Oren et al. 2023](https://openreview.net/pdf?id=KS8mIvetg2)` | the binding is explicit |
| `reference_marker` | `[1] …` in the prose, `[1] … (url)` in the reference list | exact |
| `proximity` | one — and only one — id within 240 chars after the name | refuses when ambiguous |

`markdown_link` has to outrank `proximity`: OpenReview renders reviews as markdown, and two linked
works one sentence apart put both URLs inside the proximity window, where that tier correctly
refuses and loses a citation that was never ambiguous.

**OpenReview needed its own path.** `api.openreview.net` and `api2.openreview.net` both answer
`ChallengeRequiredError` 403 — authenticated or not — and the forum page serves a browser
challenge. So the title comes from a web search restricted to `openreview.net`, and a hit counts
only when **its URL carries the exact forum id**; that recovered title is then pushed back through
title search to upgrade it to a real arXiv/DOI identity. Search discovers, the identifier verifies
— the same division of labour as the rest of the resolver.

Measured on the 8-paper smoke corpus, adding this: **29% → 38% of names resolved, 4 → 6 papers
admitted**, and paper 585 went from 6 of 9 targets resolved to **9 of 9**.
