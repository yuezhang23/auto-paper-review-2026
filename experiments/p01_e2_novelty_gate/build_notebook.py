"""Generate the novelty-gate Colab notebook from ``notebook/runner.py``.

The notebook is a **build artifact**, never hand-edited: it embeds ``runner.py`` verbatim via
``%%writefile``, so the logic that runs on the GPU is the logic reviewed in this repo.
Regenerate after touching the runner:

    python -m experiments.p01_e2_novelty_gate.build_notebook [--check]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

NOTEBOOK_DIR = Path(__file__).resolve().parent / "notebook"
RUNNER_PATH = NOTEBOOK_DIR / "runner.py"
NOTEBOOK_PATH = NOTEBOOK_DIR / "deepreviewer_novelty.ipynb"

VRAM_TABLE = """\
| Colab tier | VRAM | DeepReviewer-14B |
|---|---|---|
| **A100 40GB** (Pro/Pro+) | 40 GB | ✅ bf16, batch 4. **Recommended.** Weights ≈ 29 GB, leaving ~6 GB for KV cache. Budget ~3 generations per paper. |
| **L4 24GB** | 24 GB | ⚠️ bf16 does not fit. 4-bit via `QUANT="bitsandbytes"` works but is slow. |
| **T4 16GB** (free) | 16 GB | ❌ Compute capability 7.5 has no bf16 and fp16 weights are 29 GB. Use `DeepReviewer-7B`. |
"""


def _md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def _code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": source.splitlines(keepends=True)}


def build_cells(runner_source: str) -> list[dict]:
    return [
        _md(f"""\
# DeepReviewer as the novelty judge — `p01_e2_novelty_gate`

`experiments/p01_e2_novelty_gate/` reimplements DeepReviewer 2.0's **novelty verification
gate** on a general-purpose API model. This notebook runs the same gate through the authors'
**actual weights**, which answers the one question the reimplementation cannot ask of itself:
*is it the contract that makes the verdicts, or the judge?*

Three staged generations per paper — **setting → claims → adjudication** — the same three
steps, from the same prompts, over the same candidate pool.

> ### ⚠️ Licensing — read before running
> DeepReviewer and CycleReviewer weights are released under custom licenses that **forbid
> use for official peer review in any capacity**. This notebook uses them purely as an
> offline research baseline on ICLR submissions whose decisions are already public. No
> output is submitted to a venue or shown to an author.
>
> Both Hugging Face repos are **gated**: visit the model page, accept the license and select
> an intended use case before running cell 4, or the download will fail.

### What you need to do
1. **Locally**, build the input bundle and upload it to Drive:
   ```bash
   python -m experiments.p01_e2_novelty_gate.bundle --out novelty_bundle.json
   ```
   That one file holds every prompt, every paper context and the whole candidate pool. There
   is **no corpus directory to upload** and the notebook needs no network beyond the model
   download.
2. Runtime → Change runtime type → **A100 GPU** (see the table below for other tiers).
3. Run cells in order. Cell 2 installs vLLM and **requires a runtime restart** — the notebook
   says where to resume.
4. When it finishes, download the JSON and run the local ingest command the last cell prints.

### GPU requirements
{VRAM_TABLE}
### What this notebook does *not* do
It does not adjudicate. It generates, parses JSON out of the generations, and stops. Claim
ids are matched, hallucinated candidate citations are dropped, verdicts are repaired toward
`unclear` and novelty support is computed **locally at ingest**, by the same functions the
API judge's records went through. The conservative repair rule — *if the evidence gate is not
met, do not output `supported`* — is the contract this whole package is about, and a second
implementation of it here would be a second chance to get it wrong.

### The caveat this run cannot avoid
DeepReviewer-14B is Phi-4 based with a **16k context**, and the adjudication prompt carries
the target's setting, its claims, a JSON schema and the candidate pool. The bundle therefore
ships at most 20 candidates per paper (the pool keeps up to 40) and the runner drops more from
the **tail** if the tokenizer disagrees — the pool is ordered baselines → retrieved → cited, so
the weakest evidence goes first. Every paper records `candidate_ids_shown`, and the ingest
report states how many papers were trimmed. **The API judge sees a larger pool than this one
does**; that is a capability confound, not a fair fight, and it belongs in the write-up.

**Do not edit the code cells.** They are generated from
`experiments/p01_e2_novelty_gate/notebook/runner.py`; edit there and re-run
`python -m experiments.p01_e2_novelty_gate.build_notebook`.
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
            "when the runtime restarts, resume from the next cell."),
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
ARM        = "deepreviewer14b_novelty"        # names the results directory locally
QUANT      = None                             # None for bf16; "bitsandbytes" for 4-bit

# --- context budget ----------------------------------------------------------
MAX_MODEL_LEN     = 16384    # Phi-4's real context; do NOT raise for the 14B
MAX_INPUT_TOKENS  = 11000    # leaves room for the system prompt and the generation
MAX_OUTPUT_TOKENS = 4000     # the adjudication answer is the long one

# --- run ---------------------------------------------------------------------
BATCH_SIZE = 4               # drop to 1-2 on a 24 GB card
SEED = 0
# Lower than the review notebook's 0.4: this asks for structured JSON, not prose, and the
# package already measures how much the verdicts move under resampling (81% agreement on the
# API judge). Adding sampling noise here would confound a judge difference with that churn.
TEMPERATURE, TOP_P = 0.3, 0.95

# --- io ----------------------------------------------------------------------
BUNDLE_PATH = "/content/drive/MyDrive/auto-paper-review/novelty_bundle.json"
OUT_PATH    = f"/content/drive/MyDrive/auto-paper-review/{ARM}.json"
'''),
        _md("## 5 · Mount Drive and load the bundle\n\n"
            "Output goes to **Drive, not `/content`** — Colab disconnects, and the run loop "
            "resumes from whatever is already on disk."),
        _code("""\
from google.colab import drive
drive.mount("/content/drive")

import json, os
assert os.path.exists(BUNDLE_PATH), (
    f"No bundle at {BUNDLE_PATH}. Locally run:\\n"
    "  python -m experiments.p01_e2_novelty_gate.bundle --out novelty_bundle.json\\n"
    "then upload it to Drive.")
with open(BUNDLE_PATH, encoding="utf-8") as fh:
    _peek = json.load(fh)
print(f"{len(_peek['papers'])} papers · bundle {_peek['bundle_version']} · "
      f"pool {_peek['pool_version']} · claims from {_peek['claims_source']}")
print("prompt versions:", _peek["prompt_versions"])
"""),
        _md("## 6 · The runner\n\n"
            "Generated from `experiments/p01_e2_novelty_gate/notebook/runner.py` — do not "
            "edit here."),
        _code("%%writefile runner.py\n" + runner_source),
        _md("## 7 · Load the model"),
        _code("""\
import importlib, runner
importlib.reload(runner)
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
bundle = runner.load_bundle(BUNDLE_PATH)
llm = runner.build_engine(MODEL_ID, dtype="bfloat16", max_model_len=MAX_MODEL_LEN,
                          quantization=QUANT, seed=SEED)
print("engine ready")
"""),
        _md("## 8 · Fit report\n\n"
            "How many candidates each paper's adjudication prompt can actually hold. Check "
            "this **before** spending the GPU time: a paper shown 4 of its 20 candidates has "
            "a thinner pool than the API judge had, and the comparison has to say so."),
        _code("""\
rows = []
for stem, paper in sorted(bundle["papers"].items()):
    prompt = runner.build_prompt(bundle, stem, "setting", {}, tokenizer, MAX_INPUT_TOKENS)
    fitted, shown, dropped = runner.fit_candidates(
        paper["candidate_blocks"], paper["candidate_ids"], tokenizer, MAX_INPUT_TOKENS - 3000)
    rows.append((stem, len(paper["candidate_ids"]), len(shown), dropped,
                 prompt["input_truncated"]))

n_dropped = sum(1 for r in rows if r[3])
print(f"{'paper':>8} {'in bundle':>10} {'will fit':>9}  notes")
for stem, have, fit, dropped, setting_trunc in rows:
    notes = []
    if dropped:
        notes.append("CANDIDATES DROPPED")
    if setting_trunc:
        notes.append("setting context truncated")
    print(f"{stem:>8} {have:>10} {fit:>9}  {', '.join(notes)}")
print(f"\\n{n_dropped}/{len(rows)} papers lose candidates to the context window. "
      f"This is recorded per paper and must be stated in the comparison.")
"""),
        _md("## 9 · Generate\n\n"
            "Three staged passes — setting, claims, adjudication — because the third is built "
            "from the model's own answers to the first two. Writes the whole envelope to "
            "Drive after **every batch** and skips papers already marked `ok`, so a "
            "disconnect costs one batch at most. Re-run this cell to resume."),
        _code("""\
config = {
    "arm": ARM, "model_id": MODEL_ID, "dtype": "bfloat16", "quantization": QUANT,
    "max_model_len": MAX_MODEL_LEN, "max_input_tokens": MAX_INPUT_TOKENS,
    "max_output_tokens": MAX_OUTPUT_TOKENS,
    "temperature": TEMPERATURE, "top_p": TOP_P, "seed": SEED,
    "bundle_version": bundle["bundle_version"],
    "prompt_versions": bundle["prompt_versions"],
    "pool_version": bundle["pool_version"],
    "claims_source": bundle["claims_source"],
    "max_candidates": bundle["max_candidates"],
    "corpus": bundle["corpus"],
    "env": {"gpu": _out if "_out" in dir() else "unknown"},
    "runner_version": "1",
}
envelope = runner.run(llm, tokenizer, bundle, config, OUT_PATH, batch_size=BATCH_SIZE)
print("\\n", json.dumps(envelope["summary"], indent=2))
"""),
        _md("## 10 · Validate and download\n\n"
            "Validation runs the **same check the repo runs at ingest**, so a malformed run "
            "fails here — while the GPU session still exists — rather than after you get "
            "home."),
        _code("""\
problems = runner.validate(envelope)
if problems:
    print("PROBLEMS — fix before downloading:")
    for p in problems[:20]:
        print(" -", p)
else:
    print("valid ✅")

for stem, paper in sorted(envelope["papers"].items()):
    stages = " ".join(f"{name[:4]}={(paper['stages'].get(name) or {}).get('status', '-')}"
                      for name in ("setting", "claims", "adjudicate"))
    shown = paper.get("candidate_ids_shown")
    print(f"  {stem:>6} {paper['status']:<8} {stages}  "
          f"candidates={len(shown) if shown is not None else '-'}")

from google.colab import files
files.download(OUT_PATH)

print(f'''
Then, locally, from the repo root:

  python -m experiments.p01_e2_novelty_gate.ingest --file ~/Downloads/{ARM}.json
  python -m experiments.p01_e2_novelty_gate.run --check-only --gate-dir gate-{ARM}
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

    runner_source = RUNNER_PATH.read_text(encoding="utf-8")
    notebook = build_notebook(runner_source)
    rendered = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"

    if args.check:
        current = NOTEBOOK_PATH.read_text(encoding="utf-8") if NOTEBOOK_PATH.exists() else ""
        if current != rendered:
            print(f"{NOTEBOOK_PATH} is stale; run "
                  f"`python -m experiments.p01_e2_novelty_gate.build_notebook`", file=sys.stderr)
            return 1
        print("notebook is up to date")
        return 0

    NOTEBOOK_PATH.write_text(rendered, encoding="utf-8")
    print(f"wrote {NOTEBOOK_PATH} ({len(notebook['cells'])} cells, "
          f"runner embedded verbatim: {len(runner_source):,} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
