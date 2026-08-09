"""
``paperlib`` — the shared utilities that `experiments/` and `novelty_rag/` are built on.

This is a **library, not a pipeline**. It has no orchestrator, no entry point and no opinion
about what you do with a paper; every module here is a primitive that at least two callers
would otherwise have re-implemented, which is the only reason it lives in a shared package
rather than beside its one consumer.

Four groups:

- **Paper text** — ``sections`` (deterministic ``##`` split, no LLM) over ``paper_prep``, and
  ``pdf2md`` for the PDF → markdown conversion that precedes it.
- **Deterministic matching** — ``textmatch`` (locate a verbatim span, carry an offset map),
  ``titlematch`` (are these two titles the same work), ``baselines`` (does this name refer to
  that paper), ``cutoff`` (when was the target written). Shared because a second implementation
  would silently disagree with the first, and the disagreement would be invisible in the
  numbers.
- **Bibliography and metadata** — ``references`` (the paper's own cited works),
  ``citation_match``, ``arxiv_client``.
- **Infrastructure** — ``config`` (all keys and tunables, loaded from ``.env``), ``clients``
  (the only place an API client is constructed), ``tools`` (function-calling schemas +
  the canonical ``DIMENSIONS``), ``cache``, ``utils``.

``paperlib.scoring`` holds the dimension scorer, the one piece here that is a
multi-step procedure rather than a primitive; it is swept by
``experiments/p04_e1_dim_agent_ablation``.

**Import direction is one-way.** ``paperlib`` imports nothing first-party. ``experiments`` and
``novelty_rag`` import ``paperlib`` and never each other.
"""
