"""Decoupled experiment layer for auto-paper-review-2026.

Each sub-package under ``experiments/`` is a self-contained experiment derived from a paper in
``prior_work/``: a technique that **measures** something about a paper's assessment, run over
the corpus and reported with an interval rather than a point.

Design rules that hold across the whole layer:

- **``paperlib`` is read-only.** It is imported, never modified. Anything an experiment needs
  to vary, it varies in its own arms.
- **Lazy library imports.** Reaching into ``paperlib`` pulls in the API SDKs (``anthropic``,
  ``claude_agent_sdk``, ``openai``, ``tavily``) and a tokenizer, so anything that needs it
  imports it *inside* a function. That keeps ``--help``, rendering and metrics offline and
  instant.
- **One results convention.** Every run writes the ``{config, papers, summary}`` envelope
  from :mod:`experiments.common.envelope` into ``experiments/results/<experiment>/``.
- **Experiments talk through files, never imports.** One experiment reads another's run
  directory; it never imports its modules.

The review-*generating* half of this layer — the v0 pipeline arm, the hybrid-stage ablations
and the metrics that scored their prose — was removed with the pipeline it measured. The
retired slots stay declared in :mod:`experiments.registry` with the reason, so the record of
what was tried survives the code that tried it.
"""
