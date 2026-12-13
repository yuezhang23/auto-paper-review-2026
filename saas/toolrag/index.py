"""Top-K retrieval over the tool registry — the real Tool-RAG layer (infra problem: cutting
per-call tool-schema tokens).

At the tool count this platform starts with (a dozen or so, growing slowly), a vector database
is the wrong tool for the job: embedding ~30 short descriptions and doing a brute-force cosine
over a small in-memory numpy array is microseconds, and ``ToolEmbedding`` (one row per tool,
cached by a hash of its description) means a process restart never re-embeds anything that
hasn't changed. If the registry ever grows into the hundreds, the one thing that changes is
swapping the numpy scan in :func:`_rank` for a real ANN index — the embedding cache and the
``top_k`` call site stay the same.

This is what actually cuts tokens: only the top-K tool schemas go into a chat turn's
``ClaudeAgentOptions`` instead of the whole registry, and :mod:`saas.chat.service` logs both
figures to ``UsageEvent`` so the saving is measured, not assumed.
"""
from __future__ import annotations

import hashlib
import logging

import numpy as np
from openai import OpenAI

from saas import settings
from saas.db.models import ToolEmbedding
from saas.db.session import session_scope
from saas.toolrag.registry import ToolSpec, all_tools, ensure_loaded

logger = logging.getLogger(__name__)

#: A cheap, widely-available embedding model. DeepSeek has no embeddings endpoint, so this
#: specific call goes to OpenAI regardless of the user's generation-vendor preference — it is
#: a few dozen short strings, re-embedded only when a description changes, not a cost driver.
_EMBED_MODEL = "text-embedding-3-small"


def _description_hash(description: str) -> str:
    return hashlib.sha256(description.encode("utf-8")).hexdigest()


def _embed(texts: list[str]) -> list[list[float]]:
    import os

    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        # No embedding key configured: fall back to a deterministic bag-of-words vector so the
        # top-K mechanism still works end to end in a DeepSeek-only dev setup, just without
        # real semantic similarity. Never raises — a missing optional key must degrade, not fail.
        return [_hash_vector(t) for t in texts]
    client = OpenAI(api_key=api_key)
    resp = client.embeddings.create(model=_EMBED_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def _hash_vector(text: str, dims: int = 64) -> list[float]:
    vec = np.zeros(dims)
    for tok in text.lower().split():
        vec[hash(tok) % dims] += 1.0
    norm = np.linalg.norm(vec)
    return (vec / norm if norm else vec).tolist()


def _load_or_embed(tools: list[ToolSpec]) -> dict[str, list[float]]:
    db = session_scope()
    try:
        cached = {row.tool_name: row for row in db.query(ToolEmbedding).all()}
        stale = [t for t in tools if (
            t.name not in cached or cached[t.name].description_hash != _description_hash(t.description)
        )]
        if stale:
            vectors = _embed([t.description for t in stale])
            for tool, vec in zip(stale, vectors):
                row = cached.get(tool.name) or ToolEmbedding(tool_name=tool.name, vector=[], description_hash="")
                row.vector = vec
                row.description_hash = _description_hash(tool.description)
                db.merge(row)
            db.commit()
            cached = {row.tool_name: row for row in db.query(ToolEmbedding).all()}
        return {name: row.vector for name, row in cached.items()}
    finally:
        db.close()


def top_k_tools(query: str, k: int | None = None) -> list[ToolSpec]:
    """The ``k`` tools most relevant to ``query`` (the user's latest chat message), by cosine
    similarity of embedded descriptions. Falls back to the full registry if embedding fails,
    so a transient vendor outage degrades to "send everything" rather than "send nothing"."""
    ensure_loaded()
    tools = all_tools()
    k = k or settings.TOOLRAG_TOP_K
    if len(tools) <= k:
        return tools
    try:
        vectors = _load_or_embed(tools)
        query_vec = np.array(_embed([query])[0])
        scored = []
        for tool in tools:
            vec = vectors.get(tool.name)
            if vec is None:
                continue
            v = np.array(vec)
            denom = (np.linalg.norm(query_vec) * np.linalg.norm(v)) or 1.0
            scored.append((float(np.dot(query_vec, v) / denom), tool))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [tool for _, tool in scored[:k]]
    except Exception as exc:  # noqa: BLE001 — retrieval must degrade, never block the chatbot
        logger.warning("[toolrag] top-k retrieval failed, sending full registry: %s", exc)
        return tools
