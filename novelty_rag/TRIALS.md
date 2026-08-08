# Trial log — `novelty_rag`

Every paid run is done on **1–2 papers first**, before the full corpus. Two distinct things are
being checked, and only the first one throws:

1. **Does it complete?** Exceptions, unparseable output, missing artifacts.
2. **Is the output any good?** Read a full result by hand. A run can succeed cleanly and still
   produce judgements that are valid and useless — no test catches that. Every entry below found
   its real bug this way, after a green run had already reported a number.

**Trial run directories are not kept.** They hold a report over 1–2 papers that sits beside the real
one, distinguishable only by a run-id string nothing validates. The cached per-paper artifacts a
trial paid for *are* kept — they live in `novelty_rag/cache/`, keyed by content, and the next run
reuses them, so deleting the run directory costs nothing.

This package keeps its own log rather than writing into `experiments/`: the two trees are
independent, test suite included (`tests/test_boundaries.py`), and a shared log would be the one
remaining reference between them.

---

## `novelty_rag` — `gold-smoke` / `loop-smoke`, papers 6 9 32 505 532 546 558 585

**PASSED on completion, and the output check caught three things no exception would have.** The
first paid run of the reviewer-grounded novelty benchmark: mine the committee's novelty arguments,
resolve the works they named, build the gold set, then three loop iterations against it. 8 papers
mined, 5 admitted, 9 scoop targets. Total spend: 10 LLM calls.

**Caught by reading the output — the run that succeeds and produces nothing.** The first system
run on 585 completed cleanly with `n_ranked: 0`. Every one of its 24 keyless Semantic Scholar
searches was rate-limited, so the retriever had no pool at all and the adjudicator dutifully
returned `unclear` for a paper it had been shown no candidates for. Nothing failed; the number was
simply meaningless.
*Fix:* `core/search.py` — an arXiv fallback that engages after three consecutive keyless
rate-limits, is chosen once per run and held constant (two iterations on different indexes are not
comparable), keys the search cache by backend, and is recorded in every manifest. The resolver
deliberately does **not** get the fallback: there a wrong resolution corrupts the oracle
permanently, so an unresolvable name stays unresolved. Keyless, that costs two thirds of the gold
set — 14 of 47 names resolved.

**Caught by reading the per-paper table — the dev metric was scoring the test split.** The loop's
`measure()` filtered gold records by the contamination firewall but not by the corpus actually
run, so papers 32/505/532/546/558 appeared in a dev-split iteration with guaranteed misses. That
both deflated recall and quietly measured the held-out split on every iteration — the one thing
the split exists to prevent. Regression test added.

**Caught by reading the graph — a cost bug and a bad channel.** Enabling one channel invalidated
*every* channel's cached queries, making "try turning this free channel on" the single most
expensive move in the sweep; the query cache now keys on a per-channel sub-hash. And in 585's
graph the `per_claim` channel owned ranks 1–10 with wildfire detection, atrial fibrillation and
reactor perturbation papers, while the three genuinely on-topic hits came from `abstract` at ranks
22/24/34. Its query prompt generalizes "perturbation sensitivity" past the point of meaning. Not
fixed — it is exactly what the loop's channel-weight sweep exists to find, and fixing it by hand
before measuring would be guessing.

**Quality check before scaling.** Hand-read 585's full graph: the extracted claim is the paper's
own IPSH hypothesis and not a summary, the quote verifies against the markdown, all three edges
carry the candidate's own abstract text and honest `task yes / dataset unknown / metric unknown`
gate booleans, and no edge was drawn from an `unclear` verdict. Also confirmed the oracle
reproduces two facts recorded independently in `novelty_rag/README.md`: 585 carries 6–8 scoop
targets, and 505 trips the `multiple_golds_named_in_body` revision flag — its markdown is the
camera-ready that added FineFilter/SCMRAG/SIM-RAG in response to the very reviewers who form the
answer key.

**Second pass — reviewer links were being thrown away.** Reading the gold set by hand afterwards:
paper 585's committee wrote twelve URLs and the miner recovered eight, because `MINE_TOOL` asks a
*model* for "the arXiv id ONLY if the reviewer wrote one" and a URL is not literally that. Worse,
`resolve._strip_citation_furniture` deleted URLs before searching, so a link that did survive into
a name was discarded rather than parsed.
*Fix:* `core/urls.py` extracts five identifier kinds by regex and `core/lookup.py` cashes each in
against its issuing authority — all four common kinds have a free keyless resolver, which matters
because keyless S2 answers nothing. Attribution is tiered and self-recording; `proximity` refuses
when two ids share its window. OpenReview needed a bespoke path: both API versions answer
`ChallengeRequiredError` 403 and the forum page serves a browser challenge, so the title comes
from a web search whose hit must carry the exact forum id in its URL.
*Caught by reading the output again:* the first version put `markdown_link` after `proximity`, and
585's `[Oren et al. 2023](…KS8mIvetg2)` and `[Mirzadeh et al. 2024](…AjXkRZIvjB)` sit one sentence
apart — both URLs landed in the proximity window, that tier correctly refused, and an explicit
binding was lost. Reordering recovered both. Also `goldset.build_record` was dropping
`external_ref` from the stored record, so the most auditable fact about a target never reached the
file a human overrides from.
*Result:* names resolved **29% → 38%**, papers admitted **4 → 6**, and paper 585 went from 6 of 9
targets resolved to **9 of 9**. `MINE_VERSION`→`mine.v2`, `RESOLVE_VERSION`→`resolve.v2`,
`RESOLUTION_METHODS` gained `url_id_verified`, and `FROZEN.py` was re-pinned deliberately — the
frozen test failed first, which is the guard working.

**The honest headline: `recall_absent_at_20` = 0.00.** The system found none of the reviewer-named
works — below even the 8% citation-only baseline this package exists to beat. With one scoreable
dev paper, an arXiv-only pool and an untuned policy, that is the expected starting point rather
than a result. Both proposals were correctly discarded (a paired interval at n=1 cannot clear
zero), which is the accept rule working.

---

## `novelty_rag` — `tavily-585`, paper 585 only, 3 loop iterations on Tavily

**PASSED on completion at the third attempt, and reading the output caught three bugs that no
exception would have.** Switching the retrieval backend from Semantic Scholar to Tavily, then one
paper × three iterations. Total spend: 2 LLM calls plus 6 Tavily searches.

The first run completed cleanly, reported `recall_absent_at_20 = 0.000`, and was **not measuring
retrieval at all**. Three defects in a row, each hidden by the one in front of it:

**1. `arxiv.org/html/` was not recognized as an arXiv URL.** `core/urls.py` matched
`abs|pdf|format` but not `html`, and arXiv now serves an HTML rendering that web search
overwhelmingly prefers to the PDF. Measured on a live probe: **8 of 10 arxiv.org hits were
`/html/`, and every one was dropped as unidentifiable.** Same 10 URLs after the fix: 2 records → 7.
This also fixes the gold-set miner, which would have missed any reviewer pasting an `/html/` link.

**2. A batched arXiv lookup that failed was cached as a permanent "this paper does not exist".**
`by_arxiv` returns `{}` both when arXiv has never heard of an id and when arXiv refused to talk to
us, and a batch is one HTTP request — so one 429 returned nothing for all ~13 ids in it, and the
write-once metadata cache recorded every one as a miss. **47 known-good papers were poisoned this
way**, where no later run would ever retry them. Fix: `by_arxiv_batch` returns `(records, error)`,
and a failed request is now evidence about nothing and never cached. The 47 were purged by hand.

**3. arXiv's API had rate-limited us out of the run entirely.** Even a single-id lookup answered
429, minutes apart — `delay_seconds=0.0` and three worker threads had earned a sustained ban. The
throttle is now 3s and global, but the real fix is a second door: **`by_arxiv_via_doi` resolves an
arXiv id through its DataCite DOI** (`10.48550/arXiv.<id>`), which is arXiv's own metadata reached
through a far more generous service. On the final run arXiv failed **all 6** batches and this
recovered **58 of 79** records. Identifier resolution went 19/90 → **79/79**.

**Quality check.** Hand-read 585's graph: 33 candidates, every one with a real title, date and
abstract from its issuing authority; the extracted claim is the paper's own IPSH hypothesis with a
verified quote; the pool is correctly temporally gated. The scorecards render all four panels and
the accept test correctly shows `Δ +0.000 [+0.000, +0.000] — discarded: interval straddles zero`.

**The honest headline: `recall_absent_at_20` is still 0.000, and the plumbing fixes did not move
it.** None of the six reviewer-named works is in the pool. What Tavily returns is topically adjacent
— *Detecting Learning vs Memorization in Deep Neural Networks*, *A Multi-Perspective Analysis of
Memorization* — while the golds it must find are *GSM-Symbolic*, *Elephants Never Forget*,
*Data-Copying in Generative Models*. That is a **query** problem, which is exactly what the loop's
channel sweep exists to find, and **it cannot be measured at n=1**: a paired bootstrap over one
paper cannot produce an interval that clears zero, so iterations 2 and 3 were structurally
discarded whatever they did. The 0.000 is a working pipeline with an untuned policy, not a result.

Iterations 2 and 3 cost **0 and 1 calls** — the sub-hash cache decomposition working as designed.
