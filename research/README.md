# `research/` — the two benchmarks

Research code for one question: **when a machine judges a paper, can you tell whether the
judgement is grounded?** Two benchmarks answer versions of it, both built on `paperlib/` — the
shared library one level up, outside `research/`, because `saas/` needs it too.

```
research/
  novelty_rag/     does retrieval find the work a reviewer said anticipated this paper?
  experiments/     do techniques from prior work let us check a dimension score?
  dashboard/       a read-mostly browser view over experiments/results/
  docs/            design proposals: scoring-redesign.md, llm-routing.md
  prior_work/      the papers experiments/ borrows from (PDFs git-ignored, index tracked)
  data/            the corpus (git-ignored): metadata_300.json, samples/, human_ds.json
  out/             stray cwd-relative script output (git-ignored, not written to by current code)
  step_outputs/    frozen history from a removed pipeline (git-ignored; read-only, see CLAUDE.md)
```

| subsystem | authoritative doc |
| --- | --- |
| the novelty benchmark | `novelty_rag/README.md` |
| experiment packages, arms, conventions | `experiments/README.md`, `experiments/TRIALS.md` |
| why `grounded` is the default scoring backend | `docs/scoring-redesign.md` |
| the browser view | `dashboard/README.md` |

See the repo root's [`CLAUDE.md`](../CLAUDE.md) for the full architecture map, including
`paperlib/` and `saas/`.

## Why these packages are nested here and `paperlib/` is not

`novelty_rag/`, `experiments/` and `dashboard/` are imported only from inside `research/` (and,
for `novelty_rag`, by its own tests) — nothing in `saas/` reaches into them except through a
lazy import in `saas/novelty/` for the premium novelty checker. `paperlib/` is different: both
benchmarks here *and* `saas/` depend on it directly, so it sits at the true repo root as a
sibling of `research/` and `saas/` rather than being owned by either.

## Setup

All packages here are imported unqualified (`novelty_rag.X`, `experiments.X`, `dashboard.X`),
so anything that isn't `pytest` (which reads `pythonpath = ["research"]` from the repo root's
`pyproject.toml` automatically) needs `research/` on the path:

```bash
pip install -r experiments/requirements.txt
pip install -r dashboard/requirements.txt
export PYTHONPATH=research   # from the repo root, for any bare `python -m ...` invocation
```

The corpus in `data/` is git-ignored real reviewer data; tests that need it skip when absent —
`experiments/tests/test_corpus.py` asserts a 22-paper sample set, so it fails rather than skips
on a *partial* local corpus.
