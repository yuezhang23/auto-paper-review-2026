# Prior work

Papers that drive the experiments in `experiments/`. The PDFs themselves are git-ignored
(~30 MB of published papers); this index records where each came from, what it contributes,
and which experiment consumes it.

**Adding a paper:** drop the PDF in this directory, add a row below, and either turn its
contribution into a new `experiments/<name>/` instance (an ablation that replaces a pipeline
step) or wire it in as an external baseline for comparison.

| PDF | Paper | Contributes | Consumed by |
|---|---|---|---|
| `2026-co-reviewer.pdf` | Bharti, Dalal, Panchal — *Co-RevieweR: can AI review like a human? An agentic framework for LLM–human alignment in peer review*, Scientometrics (2026), [doi:10.1007/s11192-026-05557-6](https://doi.org/10.1007/s11192-026-05557-6) | A 4-agent deliberation loop replacing single-pass review generation, plus review-quality metrics (informativeness, hedge, conviction, sentiment–rating correlation, score–critique consistency, leniency) | `experiments/coreviewer/` — **ablation of Stage 9a** |
| `LLM-REVal.pdf` | Anonymous — *LLM-REVal: Can We Trust LLM Reviewers Yet?*, ICLR 2026 submission | Two measured LLM-reviewer biases: a linguistic-feature bias (rewards concise, lexically diverse, high-FKG prose) and an aversion to critical statements (penalizes papers foregrounding risk/bias/fairness) | `experiments/bias_audit/` — **bias audit + de-biasing arms** |
| `2604.09590v1.pdf` | Weng et al. — *DeepReviewer 2.0: A Traceable Agentic System for Auditable Scientific Peer Review*, [arXiv:2604.09590](https://arxiv.org/abs/2604.09590) | The strict issue-coverage evaluation protocol (canonical issue list → strict binary coverage judge; overall/major/minor coverage, critical miss rate, per-category coverage, paper-level bootstrap CIs) | `experiments/alignment/` — **the human↔AI alignment metric**. Its DeepReviewer-14B/7B open weights are the external baseline in `experiments/deepreviewer/` |

## Contributions deliberately not adopted (yet)

- **DeepReviewer 2.0's full traceable-review pipeline** — the claim–evidence–risk ledger,
  investigation agenda, matched-setting novelty gate, and export gate. It is the most
  substantial available ablation of our Stage 9a, but it needs page/paragraph anchors that
  our OCR'd markdown does not carry, so it is scoped out of the first pass. Its *evaluation
  protocol* is adopted in full.
- **Co-Reviewer's BLEURT metric** — needs a large checkpoint for a metric that ROUGE and
  optional BERTScore/SBERT already cover.
- **LLM-REVal's research-agent simulation loop** (LLM writes a paper, LLM reviews it,
  LLM revises) — out of scope here, since our corpus is real ICLR submissions with real
  decisions.

## Licensing note

The DeepReviewer and CycleReviewer model weights used in `experiments/deepreviewer/` are
released under custom licenses that **forbid use for any formal or official peer review**.
They are used here only as an offline research baseline on already-decided submissions, and
no output is submitted to a venue or shown to an author.
