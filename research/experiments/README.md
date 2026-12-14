# `experiments/` — prior work, put to use

**The question this layer answers:** does a technique borrowed from prior work let us check a
machine's judgement of a paper, rather than take it on trust?

## The four uses a prior work can be put to

A paper is filed by **what we use it for**, not by its topic. Two families, four slots:

| use case 1 — *generating* reviews | use case 2 — *evaluating* reviews |
|---|---|
| **1.1 external baseline** — run the paper's own model as its own arm | **2.1 review metric** — a new measure of review quality |
| **1.2 hybrid stage** — swap one of our stages for the paper's method | **2.2 score check** — a technique that verifies a dimension score |

**One paper routinely fills several slots.** That is the normal case, and hiding it was the
main defect of an earlier layout: Co-Reviewer's metrics sat inside its generation package and
were only ever computed for its own arms. Each package holds exactly one use and is named
`pNN_<slot>_<what it does>`, so the directory listing *is* the matrix.

### Use case 1 is retired

The review-generating pipeline that the 1.1 and 1.2 packages plugged into was removed from
this repo. Nothing here produces a whole prose review any more, so the packages that produced
one, and the metrics that scored one's prose, went with it: `v0_pipeline/`, `compare/`,
`p01_e1_issue_coverage/`, `p01_g1_deepreviewer_model/`, `p02_g2_coreviewer_chain/`,
`p02_e1_review_quality/`, `p02_e2_score_recovery/`, `p03_g2_debias_prompt/`,
`p03_e2_style_bias_check/`, and their `results/` directories.

Those slots stay **declared** in `registry.py` as `Status.RETIRED` with the reason, rather
than deleted. The point of the matrix is to distinguish "we looked and there is nothing there"
from "we never looked"; a third state — "we built it and then dropped it, for this reason" —
is worth more than a blank. `git log` has the code if any of it is wanted back;
[`TRIALS.md`](TRIALS.md) has what their trial runs found.

What survives is the evaluation family, and specifically the two harnesses that measure a
*score* rather than a review.

## The matrix

`python -m experiments.registry` prints this live.

| paper | 1.1 external baseline | 1.2 hybrid stage | 2.1 review metric | 2.2 score check |
|---|---|---|---|---|
| **p01** DeepReviewer 2.0 | retired | **deferred** — its ledger needs page anchors our converted markdown lacks | retired | **shipped** — `p01_e2_novelty_gate/`, and the same gate runs on the authors' own weights via its `notebook/` |
| **p02** Co-RevieweR | — no released system | retired | retired | retired |
| **p03** LLM-REVal | — no released system | retired | — its features describe the paper, not the review | retired |

Empty slots are **declared, with a reason**, not omitted. `registry.check()` enforces that,
along with the package naming rule.

`p04_e1_dim_agent_ablation/` sits outside the matrix on purpose: it belongs to no prior work.
It sweeps *our own* scoring configurations, and its arms are what `registry.scoring_arms()`
returns — the ids every `scores_<arm_id>.json` on disk is keyed by.

Supporting code: `common/` (corpus, run envelope, per-arm cache, statistics, markdown,
dimension-score lookup), `registry.py` (the matrix, as code).

## p01 · 2.2 — the novelty gate

**The first implementation was wrong, and the correction is instructive.** Built from the
paper alone, it used three tags and repaired every unsupported verdict toward `novel`. The
authors' released prompt says the opposite — *if the evidence gate is not met, do not output
`supported`; downgrade to `unclear`* — so absence of evidence was being scored as evidence of
novelty, which drove 14 of 22 papers to maximum support. The gate now implements their four
conservative tags, extracts the target's own task/dataset/metric so the comparability gate has
both sides, promotes the paper's actual baselines into the pool, and excludes work published
after submission. Every verdict is written out with both sides quoted in
`results/p01_e2_novelty_gate/matrix/<paper>.md`. Read `p01_e2_novelty_gate/REFERENCE.md`
first — it quotes the contract and lists where we deviate and why.

Corrected result on the 22-paper corpus: **78% of claims come back `unclear`**, and only 7 of
22 papers have any claim that can be decided at all — none on a fully confirmed comparability
gate. That is the conservative rule working, and it is a statement about the **candidate pool**
rather than about the papers: the pool is each paper's own citations, and abstracts rarely name
the benchmark the gate needs. Re-adjudicating every paper a second time agrees on 81% of
claims, which bounds how much any of it can mean. Headline numbers:
`results/p01_e2_novelty_gate/gate-22/report.md`.

That pool ceiling is exactly what [`novelty_rag/`](../novelty_rag/README.md) exists to attack:
a paper does not cite the work that scoops it, so this pool caps near 8% recall against a
reviewer-named oracle.

**The same gate can be run by DeepReviewer itself**, which is how that 78% gets read
correctly. `bundle.py` exports every prompt and the whole candidate pool into one file,
`notebook/deepreviewer_novelty.ipynb` runs the three steps through `WestlakeNLP/DeepReviewer-*`
on Colab, and `ingest.py` brings the raw generations back through this package's own
normalizers and repair policy. The judge is the only variable — same prompts, same pool, same
conservative downgrades — so a second judge that also says `unclear` is evidence about the
pool, and one that does not is evidence about ours. `--claims-from-gate` narrows it further to
a paired comparison of the adjudication step alone. The notebook generates and nothing else;
every judgement rule stays in the repo, where it is tested.

## p04 · the scoring ablation

Does scoring a paper with **one agent per dimension, each shown a tailored slice**, produce
different scores than **one shared context answering all seven at once** — and if so, is the
difference worth 4–6× the input? `docs/scoring-redesign.md` argued from rendered context sizes
that it is not, and `grounded` shipped as the default on that basis. That argument was never
checked against actual scores; this package checks it. See its own
[README](p04_e1_dim_agent_ablation/README.md) for the grid.

## Running things

Corpus flags are shared (`--samples-dir --ids --limit`); `--samples-dir` is the scale knob —
point it at a 300-file directory and nothing else changes.

Run from the repo root with `research/` on the path (`PYTHONPATH=research`, or let `pytest`
read it from `pyproject.toml` automatically):

```bash
PYTHONPATH=research python -m experiments.registry                       # the matrix, live

PYTHONPATH=research python -m experiments.p01_e2_novelty_gate.run --dry-run          # price it first
PYTHONPATH=research python -m experiments.p01_e2_novelty_gate.run                    # 2.2 · 2 calls/paper
PYTHONPATH=research python -m experiments.p01_e2_novelty_gate.run --check-only       # 0 calls
PYTHONPATH=research python -m experiments.p01_e2_novelty_gate.bundle --out bundle.json   # GPU path, see notebook/

PYTHONPATH=research python -m experiments.p04_e1_dim_agent_ablation.run --dry-run
PYTHONPATH=research python -m experiments.p04_e1_dim_agent_ablation.run --arms sc_grounded sc_agents
PYTHONPATH=research python -m experiments.p04_e1_dim_agent_ablation.run --report-only --run-id <id>
```

**Trial first, then the corpus.** Every paid harness takes `--ids` / `--limit`; run 1-2
papers, read a full result by hand, and only then spend on all 22. The trial *directory* is
then deleted — a 2-paper report beside a 22-paper one is a live hazard, and a test enforces
its absence — while what the trial found is written up in [`TRIALS.md`](TRIALS.md). The
per-paper artifacts a trial paid for survive the deletion: they live in the harness's own
cache (`gate/`, `pool/`, `ledger/`), keyed by paper rather than by run, and the full run
reuses them.

## Conventions that are load-bearing

**Caches are keyed by paper, run directories are disposable.** A harness's cache sits at the
experiment root (`gate/`, `pool/`, `ledger/`), never inside a run directory, so deleting a run
costs nothing and a new run id does not silently re-spend every call. Run directories hold only
the envelope and the rendered report, both regenerable for free (`--check-only`,
`--report-only`).

**A harness pays per paper, never per arm, wherever it can.** The novelty claims and their
adjudication are properties of the paper, so they are computed once and every arm — including
arms added later — is measured against them for free.

**Every arm gets its own cache.** `paperlib`'s `StageCache` keys only on paper stem, so two
arms sharing it would silently read each other's results and the ablation would measure
nothing. `common/cache.py` puts the arm in the path; stages genuinely identical across arms
live in a shared layer.

**Comparisons are paired.** At n=22 two independent 95% intervals overlap even when the paired
difference clearly does not.

**Rates bootstrap over papers, not items.** The ~15 issues in one paper are correlated;
resampling issues would roughly halve the interval and overstate confidence.

**No bare point estimates.** Every number is `{value, ci_low, ci_high, n, method, p}`.
Underpowered estimates carry a `†` rather than being hidden — an effect size with a wide
interval is information. Suppression is reserved for cells too thin to mean anything.

**No pseudo-scores.** Where a check produces evidence on its own scale — the novelty gate's
`novelty_support`, for instance — it stays on that scale and the comparison is a relationship.
Mapping it onto 1-10 would make the mapping, not the evidence, do the work.

**Rendered markdown is deterministic** — no timestamps, fixed ordering, no re-wrapping — so
re-rendering unchanged inputs produces no diff.

**When a prior work ships code, the code is the contract.** A paper describes a method; the
released implementation is what produced its reported numbers, and the two routinely differ in
ways that change results. p01's paper gives four novelty tags and a comparability rule; its
repo (`ResearAI/DeepReviewer-v2`) adds the constraints that actually make them work — at most
three claims, performance-only claims excluded, and the rule that an unmet evidence gate must
downgrade to `unclear` rather than default to "novel". We had reimplemented from the paper
alone and got that last one backwards, which flattened the whole measure. So: **check for a
repo before implementing, quote its contract into a `REFERENCE.md` beside the code, and record
where you deviate and why.** `p01_e2_novelty_gate/REFERENCE.md` is the worked example.

**Where a prior work is under-specified, we say so.** Our operationalization is recorded in the
results JSON under `operationalization` rather than presented as theirs.

## Dependencies

`pip install -r research/experiments/requirements.txt` (from the repo root). Every optional package is probed once and
recorded in each run's envelope, so a run on a machine missing one is still valid and
self-describing. Colab-only GPU dependencies live beside the notebook that needs them, in
`p01_e2_novelty_gate/notebook/`, deliberately out of the local set.
