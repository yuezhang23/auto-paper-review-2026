"""Generate the Colab notebook from ``notebook/runner.py``.

The notebook is a **build artifact**, never hand-edited: it embeds ``runner.py`` verbatim
via ``%%writefile``, so the logic that runs on the GPU is the logic reviewed in this repo.
Regenerate with ``python -m experiments.p01_g1_deepreviewer_model.build_notebook`` after touching the
runner.

    python -m experiments.p01_g1_deepreviewer_model.build_notebook [--check]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

NOTEBOOK_DIR = Path(__file__).resolve().parent / "notebook"
RUNNER_PATH = NOTEBOOK_DIR / "runner.py"
NOTEBOOK_PATH = NOTEBOOK_DIR / "deepreviewer_colab.ipynb"

VRAM_TABLE = """\
| Colab tier | VRAM | DeepReviewer-14B |
|---|---|---|
| **A100 40GB** (Pro/Pro+) | 40 GB | ✅ bf16, batch 4-8. **Recommended.** Weights ≈ 29 GB, leaving ~6 GB for KV cache. ~10-15 min for 22 papers. |
| **L4 24GB** | 24 GB | ⚠️ bf16 does not fit. 4-bit via `QUANT="bitsandbytes"` works but is slow (~2-4 min/paper). |
| **T4 16GB** (free) | 16 GB | ❌ Compute capability 7.5 has no bf16 and fp16 weights are 29 GB. Use `DeepReviewer-7B` instead. |
"""


def _md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def _code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(keepends=True)}


def build_cells(runner_source: str) -> list[dict]:
    return [
        _md(f"""\
# DeepReviewer — open-weight baseline for `auto-paper-review-2026`

Runs `WestlakeNLP/DeepReviewer-*` over the project corpus and returns raw generations for
local analysis. This notebook does **GPU work only** — mapping the output into our review
shape and scoring dimensions happens locally, so iterating on that never costs a GPU session.

> ### ⚠️ Licensing — read before running
> DeepReviewer and CycleReviewer weights are released under custom licenses that **forbid
> use for official peer review in any capacity**. This notebook uses them purely as an
> offline research baseline on ICLR submissions whose decisions are already public. No
> output is submitted to a venue or shown to an author.
>
> Both Hugging Face repos are **gated**: visit the model page, accept the license and select
> an intended use case before running cell 4, or the download will fail.

### What you need to do
1. Runtime → Change runtime type → **A100 GPU** (see the table below for other tiers).
2. Run cells in order. Cell 3 installs vLLM and **requires a runtime restart** — the
   notebook tells you when and where to resume.
3. Put the corpus markdown (`<stem>.md`, one per paper) on Drive and set `CORPUS_DIR`.
4. When it finishes, download the JSON and run the local ingest command the last cell prints.

### GPU requirements
{VRAM_TABLE}
### Important caveat this run cannot avoid
DeepReviewer-14B is Phi-4 based with a **16k context**. The corpus median is ~22k tokens, so
**every paper is truncated** — the model sees strictly less of each paper than our pipeline
does. That is recorded per paper and repeated in the comparison report; it is a capability
confound, not a fair fight. Running `DeepReviewer-7B` (Qwen2, longer context) as a second
arm is strongly recommended for that reason.

**Do not edit the code cells.** They are generated from
`experiments/deepreviewer/notebook/runner.py`; edit there and re-run
`python -m experiments.p01_g1_deepreviewer_model.build_notebook`.
"""),
        _md("## 1 · Check the GPU"),
        _code("""\
!nvidia-smi

import subprocess
_out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                       "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
print("\\nDetected:", _out or "no GPU — set Runtime > Change runtime type > GPU")
assert _out, "No GPU attached. Runtime > Change runtime type > A100 (or L4/T4), then re-run."
_VRAM_MB = int(_out.split(",")[-1].strip().split()[0])
print(f"VRAM: {_VRAM_MB/1024:.0f} GB")
if _VRAM_MB < 30000:
    print("\\n*** WARNING: under 30 GB. DeepReviewer-14B in bf16 will not fit.\\n"
          "    Either set QUANT='bitsandbytes' in the config cell, or switch MODEL_ID to\\n"
          "    'WestlakeNLP/DeepReviewer-7B'. ***")
"""),
        _md("## 2 · Install\n\n"
            "vLLM reinstalls torch, so Colab **must restart** afterwards. That is expected — "
            "when the runtime restarts, resume from cell 3."),
        _code("""\
%pip install -q vllm huggingface_hub
print("\\n*** Now: Runtime > Restart session, then continue from the NEXT cell. ***")
"""),
        _md("## 3 · Hugging Face auth\n\n"
            "Add your token as a Colab secret named `HF_TOKEN` (🔑 in the left sidebar), and "
            "make sure you have accepted the model licence on its Hugging Face page — the "
            "repos are gated and the download fails silently-late otherwise."),
        _code("""\
from huggingface_hub import login
try:
    from google.colab import userdata
    login(userdata.get("HF_TOKEN"))
except Exception as exc:
    print("Colab secret HF_TOKEN not found:", exc)
    from getpass import getpass
    login(getpass("HF token: "))
print("authenticated")
"""),
        _md("## 4 · Configuration\n\n**This is the only cell you should edit.**"),
        _code('''\
# --- model -------------------------------------------------------------------
MODEL_ID   = "WestlakeNLP/DeepReviewer-14B"   # or "WestlakeNLP/DeepReviewer-7B"
ARM        = "deepreviewer14b_standard"       # names the results directory locally
MODE       = "Standard Mode"                  # Fast | Standard | Best
REVIEWER_NUM = 4
QUANT      = None                             # None for bf16; "bitsandbytes" for 4-bit

# "Best Mode" calls a local OpenScholar service on 127.0.0.1:38015 that does not exist on
# Colab; upstream swallows the failure and silently degrades. Standard Mode is honest.

# --- context budget ----------------------------------------------------------
MAX_MODEL_LEN     = 16384    # Phi-4's real context; do NOT raise for the 14B
MAX_INPUT_TOKENS  = 11000    # leaves room for the system prompt and the generation
MAX_OUTPUT_TOKENS = 5000

# --- run ---------------------------------------------------------------------
BATCH_SIZE = 4               # drop to 1-2 on a 24 GB card
SEED = 0
TEMPERATURE, TOP_P = 0.4, 0.95

# --- io ----------------------------------------------------------------------
CORPUS_DIR = "/content/drive/MyDrive/auto-paper-review/samples"
OUT_PATH   = f"/content/drive/MyDrive/auto-paper-review/{ARM}.json"
'''),
        _md("## 5 · Mount Drive and load the corpus\n\n"
            "Output goes to **Drive, not `/content`** — Colab disconnects, and the run loop "
            "resumes from whatever is already on disk."),
        _code("""\
from google.colab import drive
drive.mount("/content/drive")

import os, glob
paths = sorted(glob.glob(os.path.join(CORPUS_DIR, "*.md")))
assert paths, f"No .md files under {CORPUS_DIR}. Upload the corpus or fix CORPUS_DIR."
print(f"{len(paths)} papers found; first few: {[os.path.basename(p) for p in paths[:5]]}")
"""),
        _md("## 6 · The runner\n\n"
            "Generated from `experiments/deepreviewer/notebook/runner.py` — do not edit here."),
        _code("%%writefile runner.py\n" + runner_source),
        _md("## 7 · Load the model"),
        _code("""\
import importlib, runner
importlib.reload(runner)
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
llm = runner.build_engine(MODEL_ID, dtype="bfloat16", max_model_len=MAX_MODEL_LEN,
                          quantization=QUANT, seed=SEED)
print("engine ready")
"""),
        _md("## 8 · Truncation report\n\n"
            "Every paper over the budget is cut: references and appendix first, then the "
            "head. Check the numbers before spending the GPU time — they belong in the "
            "write-up."),
        _code("""\
corpus = runner.load_corpus(CORPUS_DIR)
prepared = {s: runner.truncate_paper(md, tokenizer, MAX_INPUT_TOKENS)
            for s, md in corpus.items()}
n_trunc = sum(1 for p in prepared.values() if p["input_truncated"])
orig = [p["orig_input_tokens"] for p in prepared.values()]
print(f"{n_trunc}/{len(corpus)} papers truncated to {MAX_INPUT_TOKENS} tokens")
print(f"original length: median {sorted(orig)[len(orig)//2]:,} tokens, max {max(orig):,}")
print("\\nDeepReviewer therefore sees LESS of each paper than the pipeline it is compared "
      "against. This is recorded per paper and must be stated in the comparison.")
"""),
        _md("## 9 · Generate\n\n"
            "Writes the whole envelope to Drive after **every batch**, and skips papers "
            "already marked `ok`, so a disconnect costs one batch at most. Re-run this cell "
            "to resume."),
        _code("""\
config = {
    "arm": ARM, "model_id": MODEL_ID, "mode": MODE, "reviewer_num": REVIEWER_NUM,
    "dtype": "bfloat16", "quantization": QUANT,
    "max_model_len": MAX_MODEL_LEN, "max_input_tokens": MAX_INPUT_TOKENS,
    "max_output_tokens": MAX_OUTPUT_TOKENS,
    "temperature": TEMPERATURE, "top_p": TOP_P, "seed": SEED,
    "corpus": {"n": len(corpus), "stems": sorted(corpus),
               "markdown_sha256": {s: runner.sha256(md) for s, md in corpus.items()}},
    "env": {"gpu": _out if "_out" in dir() else "unknown"},
    "runner_version": "1",
}
envelope = runner.run(llm, tokenizer, corpus, config, OUT_PATH, batch_size=BATCH_SIZE)
print("\\n", envelope["summary"])
"""),
        _md("## 10 · Validate and download\n\n"
            "Validation runs the **same check the repo runs at ingest**, so a malformed run "
            "fails here — while the GPU session still exists — rather than after you get home."),
        _code("""\
problems = runner.validate(envelope)
if problems:
    print("PROBLEMS — fix before downloading:")
    for p in problems[:20]:
        print(" -", p)
else:
    print("valid ✅")

for stem, paper in sorted(envelope["papers"].items()):
    print(f"  {stem:>6} {paper['status']:<12} "
          f"in={paper.get('input_tokens', 0):>6} out={paper.get('output_tokens', 0):>6} "
          f"{'TRUNCATED' if paper.get('input_truncated') else ''}")

from google.colab import files
files.download(OUT_PATH)

print(f'''
Then, locally, from the repo root:

  python -m experiments.p01_g1_deepreviewer_model.ingest --file ~/Downloads/{ARM}.json
  python -m experiments.p01_g1_deepreviewer_model.adapt  --arm {ARM} --score-dimensions
  python -m experiments.p01_e1_issue_coverage.coverage  --arm {ARM} --arm-kind structured_json \\\\
      --reviews-dir experiments/results/deepreviewer/parsed/{ARM}
  python -m experiments.p01_g1_deepreviewer_model.compare --arms pipeline {ARM} human_holdout
''')
"""),
    ]


def build_notebook(runner_source: str) -> dict:
    return {
        "cells": build_cells(runner_source),
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "A100"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="Exit non-zero if the notebook is stale, without rewriting it.")
    args = parser.parse_args(argv)

    import json

    runner_source = RUNNER_PATH.read_text(encoding="utf-8")
    notebook = build_notebook(runner_source)
    rendered = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"

    if args.check:
        current = NOTEBOOK_PATH.read_text(encoding="utf-8") if NOTEBOOK_PATH.exists() else ""
        if current != rendered:
            print(f"{NOTEBOOK_PATH} is stale; run "
                  f"`python -m experiments.p01_g1_deepreviewer_model.build_notebook`", file=sys.stderr)
            return 1
        print("notebook is up to date")
        return 0

    NOTEBOOK_PATH.write_text(rendered, encoding="utf-8")
    print(f"wrote {NOTEBOOK_PATH} ({len(notebook['cells'])} cells, "
          f"runner embedded verbatim: {len(runner_source):,} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
