"""
Dimension scoring — a paper to an integer 1–10 on each of the 7 ``tools.DIMENSIONS``.

Four modules in dependency order; each one is a stage, and each imports only from the ones
above it::

    rubric        the fixed vocabulary. What a section *is* (`section_role`), how Pass A
                  shards the paper (`SHARDS`), what each 1-10 band means per dimension
                  (`DIMENSION_ANCHORS`). No LLM, no I/O, no dependencies.
      │
    context       the paper rendered for a judge: card, body (each section raw / a visible
                  stub / omitted), reference facts. Shared verbatim by both backends.
      │
    ledger        Pass A — one read of the paper into checkable evidence, every record
                  pinned to a quote located character-for-character in the markdown. Built
                  once per paper, shared by both backends. Owns `audit_citations`, which
                  resolves the citations either backend produces.
      │
    scorer        Pass B and the router. Holds the default `grounded` backend inline (one
      │           context, one call, every dimension) and dispatches to:
      │
    agent_scorer  the `agents` backend — the `.claude/scoring-agents/` control plane and the
                  Agent SDK dispatcher that runs one agent per dimension.

Both backends score from the same ledger, so their outputs are comparable, and both audit
their citations through ``ledger.audit_citations``, so ``grounded`` and ``defaulted`` mean the
same thing in both artifacts. Nothing here is imported at package level: the Agent SDK and the
API clients are expensive to import, and most callers want one module.

The sweep over the ablation variants is ``experiments/p04_e1_dim_agent_ablation``.
"""
