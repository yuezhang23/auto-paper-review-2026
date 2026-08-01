# `experiments/` — prior work turned into experiments

Each paper dropped into `prior_work/` becomes a **decoupled experiment instance** here:
either an *ablation* that swaps one step of the `review_pipeline` baseline, or an *external
baseline* to compare it against. Results are logged locally under `results/`, and each
instance runs standalone.

The baseline is **read-only**. `review_pipeline/` is imported, never modified — module swaps
go through attribute assignment on a `ReviewPipeline` instance and new cache keys through
`common/cache.py`, so nothing here changes baseline behaviour when it is not invoked.

## What is here

| Instance | Prior work | What it does |
|---|---|---|
| `alignment/` | DeepReviewer 2.0 | Strict issue-coverage protocol + the human‖AI side-by-side markdown |
| `coreviewer/` | Co-RevieweR (Scientometrics 2026) | 4-agent deliberation chain as an ablation of Stage 9a |
| `bias_audit/` | LLM-REVal (ICLR 2026 sub.) | Linguistic-style and critical-topic bias audit, plus de-biasing arms |
| `deepreviewer/` | DeepReviewer 2.0 weights | Open-weight external baseline, run on Colab |
| `common/` | — | Corpus, run envelope, per-arm cache, driver, statistics, markdown helpers |

## Results so far (22 papers, 10 accept / 12 reject)

**Issue coverage** — how much of what the human committee raised each system also raises.
334 canonical issues, 172 major.

| arm | overall | major |
|---|---|---|
| `pipeline` (current Stage 9a) | 18.9% [15.1, 22.8] | 30.2% [24.7, 35.3] |
| `coreviewer2` (chain, 2 agents) | 19.5% [15.1, 24.3] | 32.0% [24.9, 40.0] |
| `coreviewer4` (chain, 4 agents) | 21.0% [16.1, 26.2] | 34.9% [28.3, 43.0] |
| `human_holdout` (one real reviewer) | 10.4% [5.9, 15.5] | 13.1% [7.0, 20.3] |

Coverage rises monotonically along the Co-Reviewer chain, though the paired deltas against
the baseline (+0.6% and +2.1%) have intervals spanning zero — the chain's clear wins at this
sample size are informativeness and calibration, not coverage.

The holdout arm is why those numbers mean anything. Read alone, 18.9% looks like poor
coverage. Against the human ceiling — what one real reviewer covers of their colleagues'
concerns — our review covers **more** of the committee than a typical individual reviewer
does. The paired delta is −7.8% [−13.4, −2.5], so the difference is not noise.

**Co-Reviewer ablation** — paired deltas against the single-pass baseline, same papers:

| metric | `coreviewer2` | `coreviewer4` |
|---|---|---|
| informativeness | +0.068 [0.022, 0.116] | +0.062 [0.014, 0.111] |
| leniency vs human | −0.636 [−0.955, −0.182] | −0.864 [−1.273, −0.409] |

The leniency result is the substantive one. The baseline rates these papers **2.02 points
above** the human average, concentrated on the rejects — the exact failure mode Co-Reviewer
attributes to single-pass generation. The chain cuts that to 1.15.

**Bias audit** — nothing survives multiplicity correction at n=22 (as expected), but the
instrument works and produced one useful negative result: residualizing the pre-registered
style features *hurt* the classifier, and the audit diagnoses why — `paper_length` moves the
human score as much as ours (Δ = −0.009), so it is signal, not style, and projecting it out
destroys information.

Honest headline for acceptance prediction at this n: the single AI rating gives AUC **0.717**
against a **0.545** majority baseline, while the 7-feature model sits at chance. A 7-feature
classifier on 22 papers is not identifiable; this is a methodology dry-run pending the full
corpus.

## Running things

Everything takes the same corpus flags (`--samples-dir --ids --limit`), and `--samples-dir`
is the scale knob: point it at a 300-file directory and nothing else changes.

```bash
# 1. reviews from the unmodified pipeline — the reference arm
python -m experiments.common.run_baseline --dry-run
python -m experiments.common.run_baseline

# 2. alignment: extract issues once, judge each arm, render, measure
python -m experiments.alignment issues
python -m experiments.alignment coverage --arm pipeline \
    --reviews-dir experiments/results/baseline/<run>/reviews
python -m experiments.alignment coverage --arm human_holdout --arm-kind human_holdout
python -m experiments.alignment render  --arms pipeline human_holdout \
    --reviews-dir pipeline=experiments/results/baseline/<run>/reviews
python -m experiments.alignment metrics --arms pipeline human_holdout

# 3. the Co-Reviewer ablation
python -m experiments.coreviewer.run --dry-run
python -m experiments.coreviewer.run

# 4. the bias audit
python -m experiments.bias_audit.run --debias \
    --reviews-dir experiments/results/baseline/<run>/reviews

# 5. the GPU baseline — see deepreviewer/notebook/README.md
python -m experiments.deepreviewer.build_notebook
```

`--dry-run` prints the planned call count before anything is spent. `render` and `metrics`
make no API calls at all, and `coreviewer.run --metrics-only <run>` recomputes every metric
from cached reviews for free.

## Conventions that are load-bearing

**Every arm gets its own cache.** The baseline `StageCache` keys only on paper stem, so two
arms pointed at it would silently read each other's results and the ablation would measure
nothing. `common/cache.py` puts the arm in the path. Stages that are genuinely identical
across arms live in a shared layer — which is why three Co-Reviewer arms cost ~5 LLM calls
per paper rather than 9.

**Arm comparisons are paired.** At n=22 two independent 95% intervals overlap even when the
paired difference clearly does not. Every report leads with paired deltas over the same
papers and says so in the rendered text.

**Rates bootstrap over papers, not items.** The ~15 issues inside one paper are correlated;
resampling issues would roughly halve the interval and overstate confidence.

**No bare point estimates.** Every number is `{value, ci_low, ci_high, n, method, p}`.
Underpowered estimates render with a `†` rather than being hidden — an effect size with a
wide interval is information, and the interval carries the warning. Suppression (`n/a (n=3)`)
is reserved for cells too thin to mean anything, like per-category coverage over 2 issues.

**Rendered markdown is deterministic.** No timestamps (they live in the JSON envelope), fixed
ordering, no prose re-wrapping — so re-rendering unchanged inputs produces no diff.

**Where a prior work is under-specified, we say so.** Co-Reviewer names "conviction" and
"score-critique consistency" without defining them; our operationalization is recorded in
the results JSON under `operationalization` rather than presented as theirs.

## Known baseline issues, deliberately not fixed here

Found while building this; each is worth a separate small change rather than a mid-experiment
detour.

1. `review_pipeline/eval/review_scoring.py:259` hardcodes `entries = meta[200:]`, making
   `--limit` dead. This is why `data/human_ds.json` covers 266/300 papers and is missing
   stem `32`. Routed around with `bias_audit.run --recompute-human-dims`.
2. `review_pipeline/eval/compare_distributions.py` reads flat scores only, so it breaks on
   the current nested schema, and one of its three hardcoded input paths does not match what
   `align_review_4_standard.py` writes.
3. `review_pipeline/modules/shared/ocr.py:14` resolves the OCR backend to
   `review_pipeline/DeepSeek-OCR-vllm/`, which does not exist — the real backend is at
   `DeepSeek-OCR-master/DeepSeek-OCR-vllm/`. Only affects GPU/OCR runs.
4. `main.run_pipeline_batch` swallows per-paper exceptions to stdout with no structured
   record.
5. `CLAUDE.md` says `eval/retrieval_overlap.py` makes no API calls; it runs Modules 1–3 live,
   including Tavily search and LLM relevance ranking.
6. `infra.clients.llm_chat` retries when a response contains *no* tool call, but not when the
   tool call's arguments are unparseable or parse to a non-object. Both happen at a few
   percent per call, which is negligible once and near-certain across a few hundred calls.
   `common/llm.py` works around it; the baseline would benefit from the same guard.

## Dependencies

`pip install -r experiments/requirements.txt` — `vaderSentiment` is required, `textstat`
recommended (a builtin fallback exists), and the semantic-similarity extras are optional.
Every one is probed once and recorded in each run's envelope, so a run on a machine missing
one is still valid and self-describing. Colab-only GPU dependencies live in
`deepreviewer/notebook/requirements-colab.txt` and are deliberately kept out of the local set.

## Adding the next prior work

1. Drop the PDF in `prior_work/` and add a row to `prior_work/README.md`.
2. Decide: does it replace a pipeline step (ablation) or provide something to compare against
   (baseline)?
3. For an ablation, subclass the module it replaces, register any new cache stage keys in your
   package's `__init__.py`, and declare an `ArmSpec` with those keys as `private_stages`. The
   `coreviewer/` package is the worked example, and `common/driver.py` does the rest.
4. Judge the new arm with `python -m experiments.alignment coverage --arm <name>` so it lands
   in the same comparison as everything else — the canonical issue lists are already built and
   are never re-extracted.
