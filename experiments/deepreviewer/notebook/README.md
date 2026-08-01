# Running the DeepReviewer baseline on Colab

This is the one part of the experiment layer that cannot run from the repo — it needs a GPU
and a Google account, and no Colab credentials are available to the agent. Everything before
and after it is automated and already verified against a fixture, so this step is purely
"press play and bring back a JSON file".

Expect **10–15 minutes of GPU time** for the 22-paper corpus on an A100.

> ### ⚠️ Licensing — read first
> DeepReviewer and CycleReviewer weights carry custom licenses that **forbid use for
> official peer review in any capacity**. Here they are an offline research baseline on ICLR
> submissions whose decisions are already public. Nothing produced goes to a venue or an
> author. The Hugging Face repos are **gated**: you must open the model page, accept the
> license and pick an intended use case before the weights will download.

## Before you start

1. **A Hugging Face token** with the license accepted for
   [`WestlakeNLP/DeepReviewer-14B`](https://huggingface.co/WestlakeNLP/DeepReviewer-14B).
2. **The corpus on Drive.** One `<stem>.md` per paper, matching
   `review_pipeline/data/samples/`. From the repo root:
   ```bash
   # copy the corpus somewhere you can upload from
   cp -r review_pipeline/data/samples ~/Desktop/apr-samples
   ```
   Upload that folder to Drive as `MyDrive/auto-paper-review/samples`.
3. **A GPU runtime.** Runtime → Change runtime type → A100. See the table in the notebook
   for what the other tiers can and cannot do; the free T4 cannot run the 14B at all.

## Running it

Open `deepreviewer_colab.ipynb` in Colab and run the cells in order.

Two things that trip people up:

- **Cell 2 installs vLLM, which reinstalls torch.** Colab must restart afterwards. That is
  expected. After restarting, resume from cell 3 — do **not** re-run cells 1–2.
- **Cell 4 is the only cell you should edit.** Everything else is generated from
  `runner.py`; edits made in Colab are lost the next time the notebook is regenerated.

If the session drops mid-run, just re-run the generation cell. It writes the whole envelope
to Drive after every batch and skips papers already marked `ok`, so you lose at most one
batch.

## Bringing the results back

The last cell validates the output against the same contract the repo enforces — so a
malformed run fails while you still have the GPU, rather than after you have gone home — and
then downloads the JSON. Locally, from the repo root:

```bash
python -m experiments.deepreviewer.ingest --file ~/Downloads/deepreviewer14b_standard.json
python -m experiments.deepreviewer.adapt  --arm deepreviewer14b_standard --score-dimensions
python -m experiments.alignment.coverage  --arm deepreviewer14b_standard \
    --arm-kind structured_json \
    --reviews-dir experiments/results/deepreviewer/parsed/deepreviewer14b_standard
python -m experiments.deepreviewer.compare --arms pipeline deepreviewer14b_standard human_holdout
```

`ingest` refuses the import if the paper text you ran differs from the local corpus — it
compares a SHA per file. That check is there because running a slightly different corpus is
easy to do and nearly impossible to notice later; it would just look like the baseline being
mysteriously worse.

## Worth running a second arm

`DeepReviewer-14B` is Phi-4 based with a **16k context**, and the corpus median is ~22k
tokens, so *every* paper gets truncated and the model sees materially less than our pipeline
does. That is recorded per paper and stated in the comparison report, but it does confound
the result.

Set `MODEL_ID = "WestlakeNLP/DeepReviewer-7B"` (Qwen2-based, longer native context) and
`ARM = "deepreviewer7b_standard"`, then run the notebook again. It costs another ~10 minutes
and gives a much less confounded comparison — arguably the more informative of the two.

## Regenerating the notebook

The `.ipynb` is a build artifact embedding `runner.py` verbatim, so the GPU-side logic is
always the reviewed logic:

```bash
python -m experiments.deepreviewer.build_notebook          # regenerate
python -m experiments.deepreviewer.build_notebook --check  # fail if stale
```

## Testing the local path without a GPU

`testdata/fixture_run.json` is a two-paper run in the real output format. The whole local
path — ingest, adapt, coverage, render, compare — is exercised against it in
`experiments/tests/test_deepreviewer.py`, so everything downstream of the notebook is known
to work before anyone opens Colab.
