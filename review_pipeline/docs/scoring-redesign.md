# Stage 9b redesign: evidence first, one context, measured

*Design proposal. No code under `modules/understanding/` has been changed yet.*

## Why this is worth doing

Stage 9b spends the most per paper of any stage and is the least examined thing in the
project. Three facts, all verified against the tree rather than assumed:

**It has never run.** Every recorded run — `v0-22`, `v0-kimi-22`, `v0-qwen-22` — carries
`stage: "9a"`, `score_dimensions: false`. There are no `ai_costs.jsonl` or
`scorer_costs.jsonl` anywhere on disk, and no `run.json` contains a token or cost field. The
7-agent scorer's output has **never entered a single reported number**.

**Every dimension number in the project came from somewhere else.** `scores_*.json` — the
input to `compare`'s `dimension_deltas`, to `p03_e2_style_bias_check`'s 81 correlations, to
`p02_e2_score_recovery`, to `p01_e2_novelty_gate`'s originality check — was produced by
`eval/review_scoring.align_reviews_to_dimensions`, **one cheap call per paper**, reading
*reviews*. So the expensive scorer's cost is hypothetical and so is its benefit.

**The context is 5.2× redundant.** Measured across the 8-paper corpus by rendering
`_build_dimension_text` for all seven dimensions:

| | 7 dimension texts | one shared core | redundancy |
| --- | ---: | ---: | ---: |
| corpus total | ~1,275K tokens | ~247K tokens | **5.2×** |
| per paper | ~159K tokens | ~31K tokens | |

Sections omitted for *all seven* dimensions: 0–1 per paper. The union of the seven views is
essentially the whole paper — so the 0/1/2 plan costs an LLM call, mutates a git-tracked
file at runtime, risks hiding sections from the model, and saves almost nothing.

Papers are 17K–59K tokens against a 1M window. **The multi-agent split was never solving a
capacity problem.** It buys specialization by varying the *context*, which is the one lever
that multiplies cost and destroys prefix sharing — when specialization is a *prompt*
property that costs nothing.

## Four defects to fix before measuring anything

These will silently corrupt the first baseline, so they come first. All cost zero API calls.

1. **`dimension_scores` is a *shared* cache stage.** `v0_pipeline/run.py:62` declares only
   `{"review"}` private. Under `ArmStageCache` every non-private stage is written to the
   `_shared` layer and read by sibling arms — so **a redesigned scorer registered as a second
   arm would load the old arm's cached scores and emit them verbatim.** Exactly the failure
   the `--vendor` work already hit with cached reviews. `dimension_scores` and
   `section_selections` must be private on any scoring arm.
2. **Cost logs land outside the results tree.** `driver.py:196` passes `output_path=None`, so
   `summarize_and_review.py:436` falls back to `out/ai_costs.jsonl` relative to cwd — a
   git-ignored
   directory. This is almost certainly why no cost log has ever survived.
3. **No token accounting.** `scorer.py:293` reads only `total_cost_usd`, which on DeepSeek is
   *Anthropic pricing applied to another vendor's tokens* — the code says so itself
   (`cost_basis: "anthropic-cli-estimate"`). `ResultMessage` already exposes `usage` and
   `model_usage`; nothing reads them. Tokens are the vendor-invariant currency.
4. **No spend ceiling on the default vendor.** `scorer.py:128`:
   `_default_budget = "0" if _AGENT_ENV else "0.20"` — the cap is disabled precisely when
   running on DeepSeek, which is the default.

Also: the classifier metric in `compare/run.py:102` is gated on `len(rows) >= 10`. At n=8 it
silently reports `—`. "Does the redesign predict accept/reject better" is **structurally
unmeasurable** on the current corpus; `dimension_deltas` (n=7, directional) is what exists.

## The design

```
paper_md ─┬─► Pass A: evidence ledger      (sharded by section role, cached)
          │      verbatim quotes, verified with textmatch
          │
          └─► one context ─► Pass B: all 7 dimensions in ONE structured call
                                  each citing ledger record ids
```

### Pass A — the evidence ledger

One pass over the paper producing records, each pinning a reviewable fact to a **verbatim
span**:

```json
{"id": "E007", "kind": "result", "section": "5 EXPERIMENTAL RESULTS",
 "quote": "PEARL achieves 0.91 AUC on Pythia-410M",
 "note": "Headline detection result; single model, single seed.",
 "dimensions": ["claims_well_supported", "soundness_of_experiments"],
 "polarity": "supports", "specificity": "quantitative",
 "quote_verified": true, "char_start": 41822}
```

`kind` covers claim, novelty_statement, prior_work_positioning, result, baseline, dataset,
ablation, limitation, assumption, resource, ethics, writing_issue, **absence**.

Three rules that are load-bearing:

- **Ids are assigned by our code, never by the model.** Already-learned lesson, recorded in
  `p01_e2_novelty_gate/schemas.py`: models produce duplicate and drifting ids.
- **`quote` is declared before `note` before `dimensions`** in the tool schema — the same
  decoder-ordering trick `SCORE_TOOL` already uses for rationale-before-score. Copy the span
  first, interpret it second.
- **Absence records** carry no quote (a missing ablation cannot be quoted) and are
  corroborated by a deterministic regex probe over the markdown — `variance_reported`,
  `code_released`, `ablation_present`, `limitations_present`. A probe that *contradicts* the
  model drops the record. This catches the most damaging hallucination class in review
  scoring: inventing a missing thing that is in fact present.

Verification reuses `p01_e1_issue_coverage/textmatch.contains` — already trusted, already
handles the OCR `long- range` hyphenation artifact, already used by `gate.py:196` to report
`quote_verified_rate` as protocol health. **The machinery exists; the scorer just never
inherited it.**

### Pass B — one call, seven scores, each citing the ledger

`SCORE_TOOL` **already emits all 7 dimensions in one structured call**, and
`align_reviews_to_dimensions` already proves the pattern works — it is what every number in
the project currently rests on. Extend it with a required `cited_record_ids` declared
*before* `rationale` before `score`.

A judgment whose citations don't resolve to verified records is flagged `grounded: false`.
Policy is an env knob (`retry` → `flag`), not a silent clamp.

**Why one call rather than seven with a shared prefix.** Seven-with-caching is the intuitive
fix and it does not work here:

- The Agent SDK runs the Claude Code CLI, which injects its own system preamble, tool
  descriptors and session state. **A byte-identical prefix cannot be guaranteed**, and prefix
  caching is a byte-exact match.
- Even with exact control, a cache entry is only readable *after* the first response begins
  streaming. `_score_paper_async`'s `asyncio.gather` fires all 7 concurrently — they all
  miss, all pay full price, and all write the same entry. Getting reads means serializing a
  pilot call first, trading away the concurrency that is the only thing 7 agents buy.
- Seven calls still pay 7 output generations, 7 skill loads, and 7× conversational
  re-billing that `SCORE_MAX_TURNS` exists to bound.

The honest risk of one call is **anchoring** — one context may correlate the 7 scores more
than 7 contexts do. That is testable for free from the artifacts (inter-dimension
correlation, baseline vs redesign), not a reason to keep the architecture.

## Context engineering for sections

This is the part the current design gets most wrong, and it is fixable without an LLM.

**Everything raw by default**, in document order, under its real heading. Once the body is
sent once, the marginal cost of keeping a section for all seven dimensions is ~0.

**A deterministic role classifier replaces the LLM plan.** `section_role(title) -> front |
abstract | intro | related | background | method | experiments | results | ablation |
discussion | limitations | conclusion | references | appendix | admin | unknown`, reusing the
existing `_normalize_section` + `_ALIASES`. No LLM call, ever — which removes the 24% miss
rate at its source rather than caching around it.

**`selection_strategy.md` must go.** It is a git-tracked file mutated at runtime by worker
threads under a *thread* lock that its own docstring calls "process-locked". Its ~71
machine-appended rows are paper-specific headings (`H LICENSE`, `2 FOUNDATIONS: HOW NOISE
PRODUCES A NEGATIVE IMPACT`) that cannot generalize — they make one paper's structure leak
into another's reading plan on any heading collision, so **the plan is a function of corpus
processing order**. Two runs of the same corpus in different orders produce different scores.
That is unreproducible and invisible in the output.

**Stubs are visible, never silent.** Today `_build_dimension_text:426` does a bare `continue`
— the model never learns the section existed, and can penalize a paper for a missing ablation
that was merely withheld. Replace with:

```
## A APPENDIX
[omitted from full text: 29,509 chars; subheadings: A.1 Prompt Templates,
 A.2 Additional Ablations, A.3 Compute; represented by ledger records E033, E034, E041]
```

The complete table of contents is always visible; the hole is bounded and auditable. Only
`references` (replaced by derived facts — count, year histogram, arXiv ids, which
`modules/literature/references.py` already extracts) and `admin` sections are stubbed by
default.

**Delete `_summarize_section` and `_attach_needed_summaries`.** A 1024-token generic summary
over up to 60K chars is the lossiest step in the pipeline, applied to exactly the material
`claims_well_supported` and `soundness_of_experiments` depend on. OCR renders tables as
`<table>` HTML; summarization mangles them. Its failure path is `raw[:1200]` — head-biased,
throwing away results and conclusions. It also reads `config.PREP_SHORT_SECTION_CHARS` and
`config.PREP_MAX_SUMMARY_INPUT_CHARS`, **neither of which exists in `config.py`**; the
`getattr(..., 0) or default` fallback has masked that since it was written.

**Ordering.** Lost-in-the-middle mitigation and the cache breakpoint happen to agree — long
stable material first, short varying instruction last:

```
paper card (title, abstract, contributions, section outline with sizes)
paper body (document order, raw or visible stub)
related-work context          ← already byte-identical across all 7 today
evidence ledger               ← densest block, gets the recency-privileged slot
─────────────────────────────
dimension instructions + anchors
```

**One scale, not two.** `SCORE_SCALE_GUIDE` (`tools.py:104`) and the rubric skill
(`SKILL.md:14-18`) currently both reach every agent with *different* band wordings, and
nobody knows which wins. Delete the skill's copy; keep one source of truth.

## Techniques, named

| choice | technique |
| --- | --- |
| Pass A before Pass B | extract-then-generate; decomposed evaluation (FActScore-style atomic facts, then judgment over facts) |
| verbatim quotes + `textmatch` verification | attributed generation with post-hoc verification (AIS); quote-then-answer grounding |
| ids assigned by code, echoed by the model | closed-vocabulary referencing — avoids id hallucination across stages |
| citations → rationale → score ordering | decoder-enforced ordering, extending the existing reason-before-score trick |
| one shared context | prefix reuse; the 5.2× duplication is the whole cost problem |
| card head / ledger tail / prose between | lost-in-the-middle mitigation (Liu et al. 2023); primacy-recency sandwich, instruction last |
| visible stubs | structure-preserving compression — the skeleton is never dropped |
| verbatim tables, no summarizer | numeric-fidelity preservation; abstractive summarization drops quantities |
| absence records + regex probes | negative-evidence elicitation with deterministic corroboration |
| repeat-sample agreement | judge self-consistency (already `measure_stability`) |
| per-dimension anchors | anchored rating scales (BARS) — the standard fix for LLM-judge scale drift |

## Measurement, which comes first

Nothing here can be justified without a baseline, and there isn't one. Two harnesses belong
in `experiments/common/` — **not** inside the scorer — so the current design, the aligner and
any redesign are measured by byte-identical code:

- **`groundedness.py`** — `quote_verified_rate`, `section_attribution_rate`, and
  `context_visibility_rate` (did the cited section actually reach that dimension's context?).
  The last is the direct empirical test of whether per-dimension tailoring helps. 0 API calls.
- **`scorer_stability.py`** — modelled on `p01_e2_novelty_gate/run.py:135`, whose docstring
  records the exact failure it exists to catch: identical inputs producing all-`supported`
  one run and all-`unclear` the next. **Dimension scores have never been checked for this**,
  under the same non-deterministic wrapper. Bar: `within_one ≥ 0.90` — a scorer whose repeat
  spread exceeds the AI−human gap it measures cannot support `dimension_deltas`.

**Cost metric: billed input tokens per paper**, not dollars. `duplication_ratio =
input_tokens / count_tokens(paper)`. Today's *floor* is ~3.0× before conversational
re-billing. Bar: ≤ 1.5.

**Agreement: non-inferiority, not improvement.** At n=7 with human dims, claiming an
improvement is unsupportable. Bar: per-dimension deltas within ±1.0 of the aligner's.

### The decisive experiment, and it costs under $0.20

Run `SCORE_TOOL` in **one call with the paper text** instead of reviews — 8 calls. Compare
against the 7-agent scorer on the same 8 papers under the same three metric families. This
isolates the only variable that matters: does 7 agents × tailored contexts × web search beat
1 agent × full paper, holding schema, scale and vendor fixed?

**Prediction stated in advance so it can be wrong:** the 7-agent design wins on nothing
except possibly `originality` and `contextualization_relative_to_prior_work` — the only two
granted web tools. If so, the right architecture is **1 call for the 5 internal dimensions +
1 evidence-gathering call for the 2 prior-art dimensions** — and even that should defer to
`p01_e2_novelty_gate`, which already adjudicates prior art far more rigorously.

## Order of work

| # | step | API calls | gate |
| --- | --- | ---: | --- |
| 0 | Fix the four defects above; scope the corpus honestly to n=8 | 0 | `--dry-run` shows the right count |
| 1 | Add `evidence`/`cited_record_ids` to `SCORE_TOOL`; stop dropping rationale at the persistence boundary | 0 | tests green |
| 2 | Ship `groundedness.py` + `scorer_stability.py`; validate against the cheap aligner | 8 | non-zero `quote_verified_rate` on a known-good path |
| 3 | **Aligner-on-paper vs current scorer** — the decisive comparison | ~64 | head-to-head on all three metric families |
| 4 | Stability of whichever survives, k=3 | 16–112 | `within_one ≥ 0.90` |
| 5 | Implement Pass A + Pass B behind `SCORE_BACKEND`, keeping `score_paper(...)` signature | 0 | both backends green |
| 6 | Delete the Agent SDK path, `section_prep`, `selection_strategy.md` | 0 | comparison regenerates |

Steps 3 and 4 come **before** implementation because either can falsify the premise: if the
7-agent scorer is stable *and* beats the aligner on groundedness, it earns its keep and this
plan should change. Total spend across the programme is on the order of **$15**, dominated by
measuring an architecture we may delete — which is the argument for doing step 3 first.

## Things that would be mistakes

- Keeping the Agent SDK as the default — it defeats all three priorities at once. Keep it
  only as a measured baseline arm.
- Feeding Pass B the ledger *instead of* the paper. The ledger is model-generated and lossy;
  keeping the body preserves the ability to catch a bad ledger.
- Per-dimension ledgers or per-dimension body slicing — destroys the shared context and with
  it the entire cost argument. The ledger's `dimensions` field is for *pointing*, not
  partitioning.
- Clamping ungrounded scores toward 5 by default. The scale already reserves 5 for "too
  little evidence", but this is an untested intervention on the agreement metric — ship it as
  an arm, not a default.
- Quoting any dollar figure derived from `total_cost_usd` on DeepSeek.
- Asking for a rationale and then discarding it. Either verify it or stop paying for it.
