# auto-paper-review-2026

Automated, ICLR-style peer review and quality scoring for research papers.
Feed it a machine-learning paper as markdown (or a PDF, which it converts) and
it produces either a full prose review with a rating + confidence, or integer
1–10 scores across 7 quality dimensions.

The work lives in the top-level [`review_pipeline/`](review_pipeline/) package.
See [`CLAUDE.md`](CLAUDE.md) for the full architecture reference.

## What it does

`review_pipeline/main.py` orchestrates a fixed sequence of cached stages:

1. **Markdown** — the paper as markdown. Supplying a `.md` file directly is the
   normal path and costs nothing; a PDF or arXiv ID is converted first (see below).
2. **Section parsing** — a deterministic, LLM-free split into major sections.
3. **Query generation → search → metadata → relevance ranking** — find and rank
   related arXiv papers (Tavily + the paper's own bibliography), gated on the
   target's submission date so retrieval never returns work from the future.
4. **Summarization** — per-paper related-work summaries.
5. **Review or Score** — an ICLR-style prose review, *or* a 7-dimension quality
   score built from a verified evidence ledger.

## PDF → markdown

Markdown is the pipeline's real input. When you hand it a PDF or an arXiv ID
instead, `review_pipeline/modules/shared/pdf2md.py` converts it with one of two
backends:

- **[MinerU](https://mineru.net)** — a hosted document-parsing API. Set
  `MINERU_API_TOKEN` in `.env` to use it. This is the good path, and the only one
  that handles a scanned PDF.
- **Local text layer** — `pypdf` plus heading-recognition-by-shape. No key, no
  network, no cost, but it only works on digital-native PDFs and produces rougher
  markdown.

The local backend is a **fallback**: it takes over when MinerU has no token or a
call fails, so a missing key degrades a run instead of ending it. Every fallback
is logged and surfaced in the stage output. Set
`MINERU_ALLOW_LOCAL_FALLBACK=0` to make those failures raise instead — worth
doing for an experiment sweep, where a silently degraded paper would enter the
results as though it were comparable.

## Setup

Python 3.12. Put secrets in `.env` at the repo root (git-ignored):

```bash
pip install -r review_pipeline/requirements.txt
```

Required: `TAVILY_API_KEY`, plus a key for the generation model
(`DEEPSEEK_API_KEY` by default). `ANTHROPIC_API_KEY` is needed only for the
Stage 9b `agents` scoring backend. `MINERU_API_TOKEN` is optional and only
matters for PDF input. See `review_pipeline/infra/config.py` for every override.

## Running

All commands run from the repo root:

```bash
# Single markdown file → one review
python -m review_pipeline.main --markdown review_pipeline/test_files/505.md --output out/505.md

# Batch: every .md under a dir, parallelized
python -m review_pipeline.main --markdown-dir review_pipeline/data/mds_a --output-dir out/

# 7-dimension quality scores instead of a prose review
python -m review_pipeline.main --markdown-dir review_pipeline/data/mds_a --output-dir out/ --score-dimensions

# Single PDF (converted via MinerU, or the local text layer)
python -m review_pipeline.main --pdf paper.pdf --output out/paper.md
```

Add `--force-rerun` when iterating on a stage — every stage is cached by paper
ID, so a logic change alone will not invalidate old output.

## Related directories

- [`experiments/`](experiments/) — the arm-based experiment harness and its results.
- [`dashboard/`](dashboard/) — a read-mostly browser view over the pipeline and
  the experiment results (`python -m dashboard`).
- [`.claude/`](.claude/scoring-agents/README.md) — for the Stage 9b `agents` backend this
  directory *is* the implementation: one markdown file per scoring dimension.
