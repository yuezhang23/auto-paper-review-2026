# What DeepReviewer 2.0 actually specifies

Source of truth for this package, in priority order:

1. **`ResearAI/DeepReviewer-v2`** — the authors' released implementation, specifically
   `deepreview/prompts/review_agent_prompt.py`. Where the code and the paper differ, the
   code wins: it is what produced their reported numbers.
2. **`prior_work/p01_deepreviewer2.pdf`** §3.3 (matched-setting comparability gate,
   conservative novelty tags) and Appendix — the worked "Novelty Verification &
   Related-Work Matrix" example.

Quoted below so a later reader can check our implementation against the contract without
re-fetching anything.

## Claim extraction

> Extract 1-3 claims only. Use Title/Abstract/Introduction/Conclusion as primary evidence.
> Do not invent claims. Exclude performance-only claims without conceptual intervention.

Three constraints we did not originally have: the **cap of 3**, **Conclusion** as a source,
and the **exclusion of performance-only claims**. "We improve accuracy by 4 points" is not a
novelty claim, and admitting it inflates the denominator with claims no prior work can
meaningfully anticipate.

## Matched-setting comparability gate

> A paper is treated as directly comparable only if it matches the same task definition, the
> same dataset/benchmark, and the same primary evaluation metric. Other factors (e.g. model
> scale or compute budget) are used only as secondary ordering cues when such metadata is
> available, but they are not part of the gate.
>
> When comparability fails (e.g. task or metric mismatch), we may still record retrieved
> papers as background context, but we do not treat them as overlap evidence against a claim.

Three explicit booleans, not one fuzzy "how close is this". And a non-comparable paper is not
discarded — it becomes **background context**, which is a distinct, reportable outcome.

Applying this gate at all requires knowing the target's own task, dataset and metric, which
is why `setting.py` exists.

## The four conservative tags

> `supported` — requires no directly comparable prior paper that covers the same core
> mechanism/claim in matched setting
> `partially_overlapping` — requires explicit overlap + explicit residual novelty
> `substantially_overlapped` — requires evidence that prior work already covers the core
> claim under comparable setting
> `unclear` — **mandatory when evidence is insufficient or contradictory**

And the rule that governs all four:

> **If evidence gate is not met, do not output `supported`; downgrade to `unclear` or
> overlap tags.**

**This is the one our first implementation got backwards.** We used `novel / narrowed /
anticipated / unjudged` and repaired every unsupported verdict *toward* `novel` — "in the
paper's favour". That reads as conservative and is the opposite: it converts absence of
evidence into evidence of novelty. On a corpus whose candidate pools were thin it drove 14
of 22 papers to maximum support and flattened the measure into uselessness.

`unclear` is not a failure mode to be minimised. On a thin pool it is the correct answer, and
a high unclear rate is a statement about the pool rather than about the papers.

## Required repositioning

> When claims are substantially overlapped, the final report must include a claim
> narrowing/repositioning strategy (scope bound, differentiation axis, and revised
> contribution wording).

An adverse verdict has to come with what the authors should do about it.

## Output shape

The appendix's worked example is a table with these columns, which is what our per-paper
matrix renders:

`Claim ID | Author Contribution Claim | Key Evidence Papers [n] | Novelty Verdict Tag | Why |
Confidence | Required Repositioning`

Each claim also carries **Author Claim Text** (verbatim), **Source Hint**, **Core Mechanism**
and **Claimed Gain**.

## What we add, and why

### The gate criteria are tri-state, not boolean

DeepReviewer requires all three criteria to match. We ask for `yes`/`no`/`unknown` per
criterion and treat a candidate as comparable when the **task positively matches and neither
other criterion positively mismatches**.

This is forced by an evidence gap, and the first trial run proved it. DeepReviewer reads
candidates as full text through PASA and MinerU; we show the judge a title and 700 characters
of abstract, and an abstract almost never names its benchmark or its headline metric. Asking
for booleans made the judge answer `False` for "cannot tell", every candidate failed the
three-way AND, and **100% of claims on the trial papers came back `unclear`** — the gate was
measuring our metadata rather than the papers.

A positive mismatch still blocks, which is the part of the rule doing the work. Every verdict
records its `gate_basis`: `full` when all three were confirmed, `partial` when the task
matched and the rest were unknown. Report those separately — a `partial` verdict is real
evidence but weaker than DeepReviewer's, and collapsing the two would overstate what we know.

### The judge is not deterministic, and we measure it

v0's chat wrapper exposes no temperature, and re-adjudicating identical inputs produced
all-`supported` on one run and all-`unclear` on the next for the same paper. `--stability`
adjudicates every paper twice and reports the agreement rate, because a rate computed from
one pass is only meaningful next to how much it moves between passes. **Read no difference
smaller than the disagreement rate as a finding.**

### The contract is also runnable by the model that specified it

Everything above is our reading of the authors' released prompt, executed by a
general-purpose API model. `bundle.py` + `notebook/` + `ingest.py` run the same three steps
through the authors' own weights (`WestlakeNLP/DeepReviewer-*`) on the same candidate pool,
so the reading itself can be checked rather than only argued for. Two adaptations that
version forces, neither of which changes the contract:

- **The schema travels as text.** DeepReviewer is a fine-tuned reviewer with no
  function-calling interface, so each tool schema is rendered into a field list plus a JSON
  skeleton. The system prompts and user templates are copied verbatim; only the closing "use
  the `submit_…` tool" sentence is replaced.
- **That judge sees fewer candidates.** DeepReviewer-14B is Phi-4 based with a 16k context
  and the adjudication prompt already carries the setting, the claims and the schema, so the
  pool is trimmed to 20 and further at run time — from the tail, whole candidates only, since
  the pool is ordered strongest-evidence first. Each record carries
  `pool.n_withheld_for_context`, and the generated report states it. This is a genuine
  asymmetry against the API judge, in the direction of *less* evidence, so it can only push
  that judge further toward `unclear`.

**No judgement runs on the GPU.** Id matching, dropping citations to candidates that were
never shown, and the conservative downgrades all run locally through `gate.validate_verdicts`
— the same function, the same counters. A second implementation of the rule this document
exists to pin down would be a second chance to get it wrong.

### Two smaller additions, recorded in the run manifest

- **Publication-date filter.** The paper does not mention one. A work published after the
  target was submitted cannot anticipate it, and counting one would be a straightforward
  temporal-leakage error. We exclude later work from overlap evidence and report what was
  excluded.
- **Citation-derived pool.** DeepReviewer retrieves with PASA, an agentic paper-search
  stack; DeepReviewer 1.0 used the Semantic Scholar API with a reranker to a top-10. We
  build the pool from the target's own References plus any cached pipeline retrieval,
  because our corpus was generated with retrieval off. This is strictly weaker and it is the
  dominant limitation of this package — a paper does not cite the work that scoops it.
