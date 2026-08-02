# Prior work

Papers that drive the experiments in `experiments/`. PDFs are git-ignored (~30 MB of
published papers); this index records where each came from and what it contributes.

**Files are numbered `pNN_*.pdf`, and every experiment package carries the same prefix**, so
the mapping is readable off the directory listing. A paper contributing two different things
gets two packages under the same index — see `p01`.

| # | PDF | Paper | Contributes | Experiment package |
|---|---|---|---|---|
| **p01** | `p01_deepreviewer2.pdf` | Weng et al., *DeepReviewer 2.0: A Traceable Agentic System for Auditable Scientific Peer Review*, [arXiv:2604.09590](https://arxiv.org/abs/2604.09590) | **protocol** — strict issue-coverage evaluation (canonical issue list → binary coverage judge; overall/major/minor, critical miss, category coverage, paper-level bootstrap) | `experiments/p01_coverage_protocol/` |
| | | *(same paper)* | **external baseline** — the open-weight DeepReviewer-7B/14B models | `experiments/p01_model_baseline/` |
| **p02** | `p02_coreviewer.pdf` | Bharti, Dalal & Panchal, *Co-RevieweR: can AI review like a human?*, Scientometrics (2026), [doi:10.1007/s11192-026-05557-6](https://doi.org/10.1007/s11192-026-05557-6) | **pipeline ablation** — a generate → critique → flag → refine chain replacing single-pass Stage 9a, plus informativeness / conviction / leniency metrics | `experiments/p02_coreviewer_chain/` |
| **p03** | `p03_llm_reval.pdf` | Anonymous, *LLM-REVal: Can We Trust LLM Reviewers Yet?*, ICLR 2026 submission | **diagnostic + mitigation** — linguistic-style and critical-topic bias audit, and a bias-controlled review arm | `experiments/p03_bias_audit/` |

`python -m experiments.registry` prints this mapping together with which arms each paper
currently has on disk.

## Adding the next paper

1. Save it as `prior_work/p04_<short-name>.pdf` and add a row above.
2. Decide what it contributes, using the taxonomy in `experiments/registry.py`:
   *protocol* (how we measure), *pipeline ablation* (a new way to produce reviews),
   *diagnostic* (an audit of pipeline behaviour), or *external baseline* (a system to
   compare against).
3. Create `experiments/p04_<name>/` and register its arms in `experiments/registry.py`.
   Everything downstream — the coverage judge, the side-by-side render, the cross-experiment
   comparison and its charts — picks the arm up with no further wiring.

## Contributions deliberately not adopted (yet)

- **DeepReviewer 2.0's full traceable-review pipeline** — the claim–evidence–risk ledger,
  investigation agenda, matched-setting novelty gate and export gate. The most substantial
  available ablation of our Stage 9a, but it needs page/paragraph anchors our OCR'd markdown
  does not carry. Its *evaluation protocol* is adopted in full.
- **Co-Reviewer's BLEURT metric** — a large checkpoint for a measurement ROUGE and the
  optional BERTScore/SBERT extras already cover.
- **LLM-REVal's research-agent simulation** (LLM writes a paper, LLM reviews it, LLM
  revises) — out of scope: our corpus is real ICLR submissions with real decisions.

## Licensing note

The DeepReviewer and CycleReviewer model weights used in `experiments/p01_model_baseline/`
carry custom licenses that **forbid use for official peer review in any capacity**. They are
used here only as an offline research baseline on submissions whose decisions are already
public; no output is submitted to a venue or shown to an author.
