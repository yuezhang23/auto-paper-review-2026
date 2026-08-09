# auto-paper-review-2026

Research code for one question: **when a machine judges a paper, can you tell whether the
judgement is grounded?**

Two benchmarks answer versions of it, and one shared library holds what they both need.

| directory | what it is |
| --- | --- |
| [`novelty_rag/`](novelty_rag/README.md) | Reviewers who called a paper unoriginal *named the work that anticipated it*. Does a retrieval system find that work on its own? A frozen oracle, a tunable system, and a loop that optimizes one against the other. |
| [`experiments/`](experiments/README.md) | Techniques borrowed from prior work, each turned into a measurement over the same 22-paper corpus: a novelty gate on the originality score, and an ablation over how a scoring agent is given context. |
| [`paperlib/`](paperlib/) | The shared primitives both depend on — section splitting, span and title matching, submission-date cutoffs, arXiv/bibliography metadata, API clients, and the dimension scorer. A library, with no entry point of its own. |
| [`dashboard/`](dashboard/README.md) | A read-mostly browser view over `experiments/results/`. `python -m dashboard`. |
| [`.claude/`](.claude/scoring-agents/README.md) | For the `agents` scoring backend this directory *is* the implementation: one markdown file per dimension. |

There is **no review-generating pipeline here any more.** An earlier version of this repo
produced whole ICLR-style prose reviews and compared arms of that pipeline against each other;
that machinery was removed once the interesting questions turned out to be about grounding
rather than generation. `experiments/registry.py` keeps the retired slots declared, with the
reason, so the record of what was tried outlives the code that tried it.

## Setup

Python 3.12. Secrets go in `.env` at the repo root (git-ignored):

```bash
pip install -r paperlib/requirements.txt          # the shared library
pip install -r experiments/requirements.txt       # + the experiment harness
pip install -r dashboard/requirements.txt         # + the browser view
```

Required: `TAVILY_API_KEY` and `DEEPSEEK_API_KEY`. `ANTHROPIC_API_KEY` is needed only for the
`agents` scoring backend, `MINERU_API_TOKEN` only for PDF input. Every override lives in
`paperlib/config.py`.

The corpus (`data/metadata_300.json`, `data/samples/`) is git-ignored — it is real reviewer
data we did not create. Tests that need it skip when it is absent.

## Running

```bash
# the novelty benchmark: build the oracle, run the system, score it
python -m novelty_rag.bench.run build --papers-dir data/samples
python -m novelty_rag.system.run --split dev
python -m novelty_rag.loop.run --rounds 5

# the experiments
python -m experiments.p01_e2_novelty_gate.run --help
python -m experiments.p04_e1_dim_agent_ablation.run --help
python -m experiments.registry                    # the prior-work × use matrix

# the scoring control plane — free, no API call
python -m paperlib.scoring --validate-agents

# the browser view
python -m dashboard                               # http://127.0.0.1:8000
```

See [`CLAUDE.md`](CLAUDE.md) for the architecture reference, and each package's own README for
the details that matter before editing it.
