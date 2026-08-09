# Running DeepReviewer as the novelty judge

`p01_e2_novelty_gate` reimplements DeepReviewer 2.0's novelty verification gate on a
general-purpose API model. This notebook runs the same gate through **the authors' actual
weights**, which answers the one question the reimplementation cannot ask of itself:

> Is it the contract that produces these verdicts, or the judge?

That matters here more than it usually would. On the 22-paper corpus the API judge returns
`unclear` for 78% of claims, and the package's own reading is that this is the conservative
rule working against a thin candidate pool. A second judge on the *same* pool, the *same*
prompts and the *same* repair policy is how you tell that story apart from "our judge is
timid".

---

## Licensing — read before running

DeepReviewer and CycleReviewer weights are released under custom licenses that **forbid use
for official peer review in any capacity**. They are used here purely as an offline research
baseline on ICLR submissions whose decisions are already public. No output is submitted to a
venue or shown to an author.

Both Hugging Face repos are **gated**. Visit the model page, accept the license and select an
intended use case *before* running the notebook, or the download fails.

---

## What runs where

| | where | cost |
|---|---|---|
| Section split, References parse, arXiv metadata, date cutoff, baseline promotion, prompt rendering | **local** (`bundle.py`) | free, no LLM |
| Three generations per paper: setting → claims → adjudication | **Colab GPU** (this notebook) | one session |
| Id matching, dropping invented citations, verdict repair, novelty support, the matrix | **local** (`ingest.py`) | free, no LLM |

The notebook **only generates**. It does not adjudicate. Every judgement rule — most of all
*if the evidence gate is not met, do not output `supported`* — runs locally at ingest, through
the same functions the API judge's answers went through. A second implementation of that rule
on Colab would be a second chance to get it wrong.

The consequence worth knowing: **iterating on the analysis never costs a GPU session.** The
raw generations are kept, so a change to the repair policy or the report is a re-run of
`ingest`.

---

## Steps

### 1 · Build the bundle (local, free)

```bash
python -m experiments.p01_e2_novelty_gate.bundle --out novelty_bundle.json
```

One file holds every prompt, every paper context and the whole candidate pool. **There is no
corpus directory to upload** and the notebook needs no network beyond the model download.

The command prints the adjudication prompt size per paper and warns about any that will not
fit. Read that before spending a session — `--max-candidates` lets you make the trimming
decision here, deliberately, instead of letting the runner make it under a token budget.

For a **paired comparison** of the judgement step alone — same claims, same pool, only the
judge differs — add `--claims-from-gate`. The bundle then ships the API judge's extracted
claims and DeepReviewer only adjudicates them, which is what makes a per-claim agreement rate
meaningful. Without it each judge extracts its own claims, `C01` is not the same claim on both
sides, and only paper-level quantities can be compared.

### 2 · Upload and run

Put `novelty_bundle.json` on Drive, open `deepreviewer_novelty.ipynb` in Colab, set the
runtime to **A100**, and run the cells in order. Cell 2 installs vLLM and requires a restart;
the notebook says where to resume.

Cell 4 is the only cell to edit. Cell 8 prints, per paper, how many candidates will actually
fit — check it before cell 9.

Generation writes the whole envelope to Drive after **every batch** and skips papers already
marked `ok`, so a disconnect costs one batch. Re-run cell 9 to resume.

### 3 · Ingest (local, free)

```bash
python -m experiments.p01_e2_novelty_gate.ingest --file ~/Downloads/<arm>.json
python -m experiments.p01_e2_novelty_gate.run --check-only --gate-dir gate-<arm>
```

`ingest` refuses on a corpus mismatch or a pool-version mismatch — both are failures that are
invisible afterwards and would just look like the baseline being worse. It writes gate records
to `results/p01_e2_novelty_gate/gate-<arm>/` and matrices to `matrix-<arm>/`, **beside** the
API judge's rather than over them, and prints a judge-vs-judge comparison.

---

## GPU requirements

| Colab tier | VRAM | DeepReviewer-14B |
|---|---|---|
| **A100 40GB** (Pro/Pro+) | 40 GB | ✅ bf16, batch 4. **Recommended.** |
| **L4 24GB** | 24 GB | ⚠️ 4-bit via `QUANT="bitsandbytes"`; slow. |
| **T4 16GB** (free) | 16 GB | ❌ No bf16 at compute capability 7.5. Use `DeepReviewer-7B`. |

Budget three generations per paper, the third being the long one.

---

## The caveat this run cannot avoid

DeepReviewer-14B is Phi-4 based with a **16k context**, and the adjudication prompt carries
the target's setting, its claims, a JSON schema *and* the candidate pool. So:

- the bundle ships at most **20 candidates** per paper where the pool keeps up to 40;
- the runner drops more from the **tail** if the tokenizer disagrees — the pool is ordered
  baselines → retrieved → cited, so the weakest evidence goes first, and candidates are
  dropped **whole** (a half-rendered abstract is a candidate the judge cannot assess but can
  still cite by id);
- every paper records `candidate_ids_shown`, ingest narrows the pool to exactly those before
  checking citations, and each record carries `pool.n_withheld_for_context`.

**The API judge therefore reads a larger pool than this one does.** That is a capability
confound, not a fair fight, and both the ingest summary and the generated report say so.

One further asymmetry, recorded per paper as `baseline_source`: pool *order* depends on
`setting.baseline_keys`, which is an LLM call, so the pool was ordered using the API judge's
setting extraction even though DeepReviewer extracts its own downstream.

---

## Files

| file | role |
|---|---|
| `runner.py` | **the single source of truth** for GPU-side logic |
| `deepreviewer_novelty.ipynb` | a **build artifact** — generated, never hand-edited |
| `../bundle.py` | the input bundle, and the contract on what comes back |
| `../ingest.py` | import, adjudicate, compare against the API judge |
| `../testdata/fixture_novelty_run.json` | a 2-paper run in the real output format |

Edit `runner.py`, then regenerate:

```bash
python -m experiments.p01_e2_novelty_gate.build_notebook
```

`experiments/tests/test_p01_e2_deepreviewer_notebook.py` proves the whole path against the
fixture with no GPU — including that the notebook is not stale, that its vendored validator
still matches the repo's, and that its two prompt formatters still produce byte-identical
output to `setting.py` and `gate.py`. Run it before opening Colab.
