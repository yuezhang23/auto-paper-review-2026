# auto-paper-review-2026

Research code for one question: **when a machine judges a paper, can you tell whether the
judgement is grounded?**

Two benchmarks answer versions of it, over a shared library of primitives. The repo splits into
three top-level pieces:

| directory | what it is |
| --- | --- |
| [`paperlib/`](paperlib/) | The shared primitives `research/` and `saas/` both depend on — section splitting, span and title matching, submission-date cutoffs, arXiv/bibliography metadata, API clients, and the dimension scorer. A library, with no entry point of its own. Top-level, not nested under either half, because both need it. |
| [`research/`](research/README.md) | The two benchmarks — [`novelty_rag/`](research/novelty_rag/README.md) (does retrieval find the work a reviewer said anticipated this paper?) and [`experiments/`](research/experiments/README.md) (do techniques from prior work let us check a dimension score?) — plus [`dashboard/`](research/dashboard/README.md), a read-mostly browser view over `experiments/results/`. |
| [`saas/`](saas/README.md) | The multi-user product built on top of the above: accounts, billing, a chatbot, and review/presubmission/novelty-check jobs. Its own restored CLI review pipeline is vendored inside it at `saas/review/pipeline/`. |
| [`.claude/`](.claude/scoring-agents/README.md) | For the `agents` scoring backend this directory *is* the implementation: one markdown file per dimension. |

There is **no review-generating pipeline in the research half.** An earlier version of this repo
produced whole ICLR-style prose reviews and compared arms of that pipeline against each other;
that machinery was removed once the interesting questions turned out to be about grounding
rather than generation. It was later restored, verbatim, as the CLI batch tool `saas/` wraps for
review generation and OCR — `research/experiments/registry.py` still keeps the original retired
slots declared, with the reason, so the record of what was tried outlives the code that tried it.

## How each `saas/` feature is implemented

One static frontend, four decoupled feature packages, one shared model gateway. A feature's
`router.py` and `service.py` are the only files other code may import; the chatbot reaches the
other three features by calling their `service.py` in-process, never back through its own HTTP
layer. Full detail in [`saas/README.md`](saas/README.md).

```mermaid
flowchart LR
    UI["static/app.html + app.js<br/>(chat + report canvas)"]

    subgraph Chat["Chatbot"]
        direction TB
        C1["chat/router.py"] --> C2["toolrag/<br/>top-K tool retrieval"]
        C2 --> C3["chat/agent.py<br/>Claude Agent SDK"]
    end

    subgraph Pre["Pre-submission triage"]
        direction TB
        P1["presubmission/router.py"] --> P2["presubmission/service.py"]
        P2 --> P3["paperlib.scoring.ledger<br/>evidence ledger, no search, answers in &lt;1min"]
    end

    subgraph Rev["Full review"]
        direction TB
        R1["review/router.py"] --> R2[("jobs.py<br/>arq queue")]
        R2 --> R3["review/service.py"]
        R3 -->|"paper over LONG_PAPER_CHARS"| R4["_compact_paper:<br/>paperlib.scoring.context + ledger"]
        R3 --> R5["review/pipeline/<br/>vendored CLI generate_review"]
    end

    subgraph Nov["Novelty check (premium)"]
        direction TB
        N1["novelty/router.py"] --> N2[("jobs.py<br/>arq queue")]
        N2 --> N3["novelty/service.py"]
        N3 --> N4["research/novelty_rag/system/<br/>(never bench/, which stays frozen)"]
    end

    UI --> C1
    UI --> P1
    UI --> R1
    UI --> N1

    C3 -->|"in-process tool call"| P2
    C3 -->|"in-process tool call"| R3
    C3 -->|"in-process tool call"| N3

    P3 & R3 & R5 & N3 --> G["llm/gateway.py<br/>vendor auto-failover + vision switch"]
    G --> V[("DeepSeek / OpenAI / Anthropic")]

    P2 & R3 & N3 & C3 --> U["usage.py<br/>UsageEvent log"]
    U --> UD["usage_ui/<br/>/api/usage — per paper, per stage"]
```

Every feature-processing request shares the same cross-cutting infra rather than each
reimplementing it: `papers.py` caches ingestion by the paper's **content hash**
(`paperlib.cache.StageCache`), `cache.py` rate-limits per account and locks per paper to block
concurrent regeneration, and `jobs.py` returns `429` once `JOB_QUEUE_BACKPRESSURE_DEPTH`
in-flight jobs are queued. See `saas/README.md`'s "8 infra problems" section for where each one
lives in code.

## Setup

Python 3.12. Secrets go in `.env` at the repo root (git-ignored):

```bash
pip install -r paperlib/requirements.txt                    # the shared library
pip install -r research/experiments/requirements.txt        # + the experiment harness
pip install -r research/dashboard/requirements.txt          # + the browser view
pip install -r saas/requirements.txt                        # + the product layer
pip install -r saas/review/pipeline/requirements.txt        # + its vendored review pipeline
```

Required: `TAVILY_API_KEY` and `DEEPSEEK_API_KEY`. `ANTHROPIC_API_KEY` is needed only for the
`agents` scoring backend, `MINERU_API_TOKEN` only for PDF input. Every override lives in
`paperlib/config.py`.

`paperlib/` resolves as a top-level package with no extra setup, since the repo root is already
on `sys.path`. `research/`'s packages (`novelty_rag`, `experiments`, `dashboard`) are imported
unqualified too, so running them directly needs `export PYTHONPATH=research` first — `pytest`
already reads this from `pyproject.toml`.

The corpus (`research/data/metadata_300.json`, `research/data/samples/`) is git-ignored — it is
real reviewer data we did not create. Tests that need it skip when it is absent.

## Running

```bash
# the novelty benchmark: build the oracle, run the system, score it
PYTHONPATH=research python -m novelty_rag.bench.run build --papers-dir research/data/samples
PYTHONPATH=research python -m novelty_rag.system.run --split dev
PYTHONPATH=research python -m novelty_rag.loop.run --rounds 5

# the experiments
PYTHONPATH=research python -m experiments.p01_e2_novelty_gate.run --help
PYTHONPATH=research python -m experiments.p04_e1_dim_agent_ablation.run --help
PYTHONPATH=research python -m experiments.registry        # the prior-work × use matrix

# the scoring control plane — free, no API call
python -m paperlib.scoring --validate-agents

# the browser view
PYTHONPATH=research python -m dashboard                    # http://127.0.0.1:8000

# the saas/ product (see saas/README.md for the full stack)
docker compose up -d
```

See [`CLAUDE.md`](CLAUDE.md) for the architecture reference, and each package's own README for
the details that matter before editing it.
