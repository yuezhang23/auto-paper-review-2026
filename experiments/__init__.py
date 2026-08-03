"""Decoupled experiment layer for auto-paper-review-2026.

Each sub-package under ``experiments/`` is a self-contained experiment instance derived
from a paper in ``prior_work/``: either an *ablation* that swaps one step of the
``review_pipeline`` baseline, or an *external baseline* to compare the pipeline against.

Design rules that hold across the whole layer:

- **The baseline is read-only.** ``review_pipeline`` is imported, never modified. Module
  swaps go through attribute assignment on a ``ReviewPipeline`` instance and new cache
  stage keys go through :mod:`experiments.common.cache`, so no baseline file changes.
- **Lazy pipeline imports.** Reaching into ``review_pipeline.modules.*`` pulls in the API
  SDKs (``anthropic``, ``claude_agent_sdk``, ``openai``, ``tavily``), so anything that needs
  the baseline imports it *inside* a function. That keeps ``--help``, rendering and metrics
  offline and instant.
- **One results convention.** Every run writes the ``{config, papers, summary}`` envelope
  from :mod:`experiments.common.envelope` into ``experiments/results/<experiment>/``.
- **Experiments talk through files, never imports.** One experiment reads another's run
  directory; it never imports its modules.
"""
