# `experiments/` — prior work, put to use

**The question this layer answers:** does combining a prior work with **v0** produce reviews
that better contain what human reviewers actually said, and scores that better predict the
real accept/reject decision?

**v0** is `review_pipeline/` unmodified. It is imported, never edited: module swaps go
through attribute assignment on a `ReviewPipeline` instance, new cache keys through
`common/cache.py`.

## The four uses a prior work can be put to

A paper is filed by **what we use it for**, not by its topic. Two families, four slots:

| use case 1 — *generating* reviews | use case 2 — *evaluating* reviews |
|---|---|
| **1.1 external baseline** — run the paper's own model as its own arm | **2.1 review metric** — a new measure of review quality |
| **1.2 hybrid stage** — swap one v0 stage for the paper's method | **2.2 score check** — a technique that verifies a dimension score |

Use case 1 adds a **row** to the comparison. Use case 2 adds a **column**, applied to every
row at once — including arms added later.

**One paper routinely fills several slots.** That is the normal case, and hiding it was the
main defect of the previous layout: Co-Reviewer's metrics sat inside its generation package
and were only ever computed for its own arms, and DeepReviewer's novelty gate was not built
at all. Each package now holds exactly one use and is named `pNN_<slot>_<what it does>`, so
the directory listing *is* the matrix.

## The matrix

`python -m experiments.registry` prints this live, including which arms exist on disk.

| paper | 1.1 external baseline | 1.2 hybrid stage | 2.1 review metric | 2.2 score check |
|---|---|---|---|---|
| **p01** DeepReviewer 2.0 | **held** — `p01_g1_deepreviewer_model/`, needs a GPU | **deferred** — its ledger needs page anchors our converted markdown lacks | **shipped** — `p01_e1_issue_coverage/` | **shipped** — `p01_e2_novelty_gate/` |
| **p02** Co-RevieweR | — no released system | **shipped** — `p02_g2_coreviewer_chain/` | **shipped** — `p02_e1_review_quality/` | **shipped** — `p02_e2_score_recovery/` |
| **p03** LLM-REVal | — no released system | **shipped** — `p03_g2_debias_prompt/` | — its features describe the paper, not the review | **shipped** — `p03_e2_style_bias_check/` |

Empty slots are **declared, with a reason**, not omitted — so a later reader can tell "we
looked and there is nothing there" from "we never looked". `registry.check()` enforces that,
along with the naming rule and the requirement that a shipped generation slot register its
arms.

### Arms (the rows)

| arm id | origin | what it is |
|---|---|---|
| `human_holdout` | reference ceiling | one real reviewer judged against their colleagues' concerns |
| `v0` | reference | `review_pipeline` as it stands — every comparison is paired against this |
| `coreviewer2`, `coreviewer4` | p02 · 1.2 | truncations of generate → critique → flag → refine |
| `debias_prompt` | p03 · 1.2 | Stage 9a plus a fairness clause |
| `deepreviewer14b_standard`, `deepreviewer7b_standard` | p01 · 1.1 | open-weight external models (held for GPU) |

Supporting code: `common/` (corpus, run envelope, per-arm cache, driver, arm loaders,
statistics, markdown, dimension-score lookup), `v0_pipeline/` (the reference arm's runner),
`compare/` (cross-experiment comparison + charts), `registry.py` (the matrix, as code).

## Results — 22 papers, 10 accept / 12 reject, 334 canonical human issues

Full tables, charts and caveats: `results/compare/compare-22/comparison.md`.

| system | major coverage (p01 · 2.1) | leniency vs human (p02 · 2.1) | rating AUC |
|---|---|---|---|
| Human (held-out reviewer) | 13.1% [7.0, 20.3] | — | 0.704 |
| v0 | 30.2% [24.7, 35.3] | +2.02 | **0.717** |
| p02 chain, 2 agents | 32.0% [24.9, 40.0] | +1.38 | 0.642 |
| p02 chain, 4 agents | **34.9% [28.3, 43.0]** | **+1.15** | 0.608 |
| p03 bias-controlled prompt | 27.3% [20.5, 33.7] | +2.02 | 0.683 |

Applying p02's metric suite to every arm — which it was not doing before this
reorganization — also produces the human ROUGE-1 ceiling that had been missing: a held-out
reviewer overlaps their colleagues at 0.43, and the automated arms sit just above it at
0.45–0.48.

Three things worth reading carefully:

**The human ceiling is what makes these numbers mean anything.** One real reviewer covers
13.1% of their colleagues' major concerns. Every automated arm covers more than that. Read
alone, "30% coverage" sounds poor; against the ceiling it is not.

**Alignment and prediction move in opposite directions here.** The Co-Reviewer chain raises
coverage (30.2% → 34.9%) and cuts leniency by a statistically clear margin
(−0.864 [−1.274, −0.408]), but its rating AUC *drops* (0.717 → 0.608). Making the review more
thorough and better calibrated did not make its rating a better accept/reject signal —
plausibly because the chain compresses ratings toward the middle, which is good calibration
and bad separation. That is exactly why the two axes are plotted against each other rather
than averaged into one score.

**p03's mitigation did not help on this corpus.** The bias-controlled prompt moved coverage
−2.9% [−10.9, 5.1] and leniency not at all. The diagnostic that motivated it also found
nothing surviving multiplicity correction at n=22, so this is consistent — the intervention
had no measured bias to remove.

Only the paired deltas are trustworthy at this sample size. Where a paired interval excludes
zero (leniency, informativeness, ROUGE-1 for both chain arms) the effect is real; coverage
deltas all straddle zero.

### Which concerns are corroborated — `results/p01_e1_issue_coverage/consensus/`

Coverage asks whether a system found what the humans found. The same artifacts also support
a question the reviewers of these papers would care about more: **which concerns about a
paper more than one source arrived at independently.** `consensus.py` ranks every concern by
how many distinct sources raised it — each human reviewer and each system counts as one —
and flags (★) the ones at least one human raised.

The flag is the point. Inside the canonical issue list every row is human-sourced, so it
only carries information because AI-only concerns are ranked in the *same* table. Those need
cross-arm identity first: each arm numbers its own extra concerns `A1, A2, …` with no
relation to any other arm's, so 404 unmatched concerns are clustered into 216 (one cached
call per paper, 0 repairs) before anything is counted.

Over 22 papers, 550 distinct concerns:

| | count |
|---|---|
| ★ raised by a human committee | 334 |
| raised only by systems | 216 |
| reached from both sides | 120 (36% of the human issues) |
| **single-source** | **308 (56%)** |
| raised by 3+ systems and no human | 29 |

**Most concerns about most papers rest on one source.** That is true of the human side too —
173 of 334 committee issues were raised by exactly one reviewer — and it is the honest
context for every coverage number in the table above: the target a system is scored against
is itself mostly uncorroborated.

The 29 AI-only concerns that three or more systems agree on are the interesting rows, and
they are also where the count is most easily over-read: `coreviewer2/4` are chain extensions
of `v0` and `debias_prompt` is `v0` plus a prompt clause, so four systems agreeing is closer
to one source measured four times than to four witnesses. The report says so next to the
table rather than in a footnote.

Every row is traceable to the verbatim span each source wrote, in
`consensus/papers/<stem>.md`.

### What the two new score checks found

**p02 · 2.2 — every automated arm writes more critically than it scores.** With all numerals
stripped, a judge reconstructs v0's rating 0.36 points *below* what v0 recorded
(−0.36 [−0.59, −0.14], interval excludes zero); the 4-agent chain is the same
(−0.36 [−0.64, −0.09]). A held-out human goes the other way (+0.32 [−0.18, 0.82]). So the
leniency in the table above is not the model failing to notice problems — the prose names
them, and the number does not follow. Full report:
`results/p02_e2_score_recovery/sr-22/report.md`.

**p01 · 2.2 — the first implementation was wrong, and the correction is instructive.** Built
from the paper alone, it used three tags and repaired every unsupported verdict toward
`novel`. The authors' released prompt says the opposite — *if the evidence gate is not met, do
not output `supported`; downgrade to `unclear`* — so absence of evidence was being scored as
evidence of novelty, which drove 14 of 22 papers to maximum support. The gate now implements
their four conservative tags, extracts the target's own task/dataset/metric so the
comparability gate has both sides, promotes the paper's actual baselines into the pool, and
excludes work published after submission. Every verdict is written out with both sides quoted
in `results/p01_e2_novelty_gate/matrix/<paper>.md`. Read `p01_e2_novelty_gate/REFERENCE.md`
first — it quotes the contract and lists where we deviate and why. Corrected result on the 22-paper corpus: **78% of claims come back `unclear`** and only
7 of 22 papers have any claim that can be decided at all — none of them on a fully confirmed
comparability gate. That is the conservative rule working, and it is a statement about the
candidate pool rather than about the papers: retrieval was off, so the pool is each paper's
own citations, and abstracts rarely name the benchmark the gate needs. Re-adjudicating every
paper a second time agrees on 81% of claims, which bounds how much any of it can mean.
Headline numbers: `results/p01_e2_novelty_gate/gate-22/report.md`.

## Charts

In `results/compare/compare-22/charts/`, regenerated by `python -m experiments.compare.run`:

| Chart | Shows |
|---|---|
| `coverage_distribution.png` | Per-paper coverage by system — violin + box + every observation |
| `coverage_severity.png` | Major vs minor coverage side by side |
| `rating_distributions.png` | Each arm's ratings against the human committee's spread |
| `paired_coverage_major.png` | Coverage effect vs v0, with 95% intervals |
| `paired_leniency.png` | Leniency effect vs v0 |
| `alignment_vs_prediction.png` | The headline: coverage against accept/reject AUC |
| `dimension_deltas.png` | Where each arm is more generous than the committee, per dimension |
| `informativeness.png` | Co-Reviewer's R_info by arm |

Charts follow the project data-viz method: fixed-order categorical hues never cycled, the
human reference in neutral ink rather than a hue, direct value labels on every mark, and raw
points drawn alongside every violin — at n=22 a smooth density alone would overclaim. The
scatter carries identity by direct labels because the palette does not clear the all-pairs
separation floors at five series.

## Running things

Corpus flags are shared (`--samples-dir --ids --limit`); `--samples-dir` is the scale knob —
point it at a 300-file directory and nothing else changes.

```bash
python -m experiments.registry                       # the matrix, live

# ── use case 1: produce reviews (each adds a row) ─────────────────────────────
python -m experiments.v0_pipeline.run --dry-run      # price it first
python -m experiments.v0_pipeline.run                # v0, the reference arm
python -m experiments.p02_g2_coreviewer_chain.run    # 1.2 · the 4-agent chain
python -m experiments.p03_g2_debias_prompt.run       # 1.2 · bias-controlled prompt
python -m experiments.p01_g1_deepreviewer_model.build_notebook   # 1.1 · GPU, see its README

# ── use case 2: measure them (each adds a column, over every arm) ─────────────
python -m experiments.p01_e1_issue_coverage issues                   # 2.1 · once per corpus
python -m experiments.p01_e1_issue_coverage coverage --arm <arm> \
    --arm-kind structured_json --reviews-dir <dir>
python -m experiments.p01_e1_issue_coverage render  --arms <arm> ...  # side-by-side markdown
python -m experiments.p01_e1_issue_coverage metrics --arms <arm> ...
python -m experiments.p01_e1_issue_coverage consensus --arms <arm> ... # concerns by source count
python -m experiments.p02_e1_review_quality.run                      # 2.1 · 0 API calls
python -m experiments.p01_e2_novelty_gate.run                        # 2.2 · 2 calls/paper
python -m experiments.p02_e2_score_recovery.run                      # 2.2 · 1 call/paper/arm
python -m experiments.p03_e2_style_bias_check.run --debias --reviews-dir <dir>   # 2.2

# ── the cross-experiment comparison ───────────────────────────────────────────
python -m experiments.compare.run
```

**Trial first, then the corpus.** Every paid harness takes `--ids` / `--limit`; run 1-2
papers, read a full result by hand, and only then spend on all 22. The trial *directory* is
then deleted — a 2-paper report beside a 22-paper one is a live hazard, and a test enforces
its absence — while what the trial found is written up in
[`TRIALS.md`](TRIALS.md). The per-paper artifacts a trial paid for survive the deletion:
they live in the harness's own cache (`gate/`, `pool/`, `recovered/`, `issues/`), keyed by
paper rather than by run, and the full run reuses them.

`--dry-run` prices a run before spending. `compare`, `render`, `metrics`,
`p02_e1_review_quality.run`, `p01_e2_novelty_gate.run --check-only` and
`p02_e2_score_recovery.run --report-only` make no API calls at all.

## Conventions that are load-bearing

**Caches are keyed by paper, run directories are disposable.** A harness's cache sits at the
experiment root (`gate/`, `pool/`, `recovered/`), never inside a run directory, so deleting a
run costs nothing and a new run id does not silently re-spend every call. Run directories
hold only the envelope and the rendered report, both regenerable for free
(`--check-only`, `--report-only`).

**A use-case-2 harness pays per paper, never per arm, wherever it can.** The p01 issue list,
the p01 novelty claims and their adjudication are all properties of the paper, so they are
computed once and every arm — including arms added later — is measured against them for
free. Only the p01 coverage judge and the p02 score-recovery judge are necessarily per-arm,
because they read the arm's own review.

**Every arm gets its own cache.** v0's `StageCache` keys only on paper stem, so two arms
sharing it would silently read each other's results and the ablation would measure nothing.
`common/cache.py` puts the arm in the path; stages genuinely identical across arms live in a
shared layer, which is why three chain arms cost ~5 LLM calls per paper, not 9.

**Arm comparisons are paired, against `v0`.** At n=22 two independent 95% intervals overlap
even when the paired difference clearly does not.

**Rates bootstrap over papers, not items.** The ~15 issues in one paper are correlated;
resampling issues would roughly halve the interval and overstate confidence.

**No bare point estimates.** Every number is `{value, ci_low, ci_high, n, method, p}`.
Underpowered estimates carry a `†` rather than being hidden — an effect size with a wide
interval is information. Suppression is reserved for cells too thin to mean anything.

**No pseudo-scores.** Where a check produces evidence on its own scale — the novelty gate's
`novelty_support`, for instance — it stays on that scale and the comparison is a
relationship. Mapping it onto 1-10 would make the mapping, not the evidence, do the work.

**Rendered markdown is deterministic** — no timestamps, fixed ordering, no re-wrapping — so
re-rendering unchanged inputs produces no diff.

**When a prior work ships code, the code is the contract.** A paper describes a method; the
released implementation is what produced its reported numbers, and the two routinely differ
in ways that change results. p01's paper gives four novelty tags and a comparability rule;
its repo (`ResearAI/DeepReviewer-v2`) adds the constraints that actually make them work — at
most three claims, performance-only claims excluded, and the rule that an unmet evidence gate
must downgrade to `unclear` rather than default to "novel". We had reimplemented from the
paper alone and got that last one backwards, which flattened the whole measure. So: **check
for a repo before implementing, quote its contract into a `REFERENCE.md` beside the code, and
record where you deviate and why.** `p01_e2_novelty_gate/REFERENCE.md` is the worked example.

**Where a prior work is under-specified, we say so.** Co-Reviewer names "conviction" and
"score–critique consistency" without defining them; our operationalization is recorded in
the results JSON under `operationalization` rather than presented as theirs.

## Known v0 issues, deliberately not fixed here

1. `review_pipeline/eval/review_scoring.py:259` hardcodes `entries = meta[200:]`, making
   `--limit` dead — why `data/human_ds.json` covers 266/300 papers and misses stem `32`.
2. `review_pipeline/eval/compare_distributions.py` reads flat scores only, so it breaks on
   the nested schema, and one of its hardcoded paths doesn't match what its producer writes.
3. *(resolved)* The OCR backend pointed at a directory that did not exist. PDF conversion
   now goes through `review_pipeline/modules/shared/pdf2md.py` (MinerU API, local `pypdf`
   fallback) and needs no GPU.
4. `main.run_pipeline_batch` swallows per-paper exceptions with no structured record.
5. `CLAUDE.md` says `eval/retrieval_overlap.py` makes no API calls; it runs Modules 1–3 live.
6. `infra.clients.llm_chat` retries a *missing* tool call but not unparseable arguments, and
   `eval.review_scoring.align_reviews_to_dimensions` has no retry at all — both drop a few
   percent of calls. `common/llm.py` works around the first; the second still loses the
   occasional paper.

## Dependencies

`pip install -r experiments/requirements.txt`. Every optional package is probed once and
recorded in each run's envelope, so a run on a machine missing one is still valid and
self-describing. Colab-only GPU dependencies live in
`p01_g1_deepreviewer_model/notebook/requirements-colab.txt`, deliberately out of the local set.
