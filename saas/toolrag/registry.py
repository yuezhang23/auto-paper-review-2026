"""Every tool the chatbot can call, as a schema + a one-line description.

This is the registry half of the Tool-RAG layer (``saas/toolrag/index.py`` is the retrieval
half). A handler here calls straight into the owning feature's ``service.py`` function — never
back through this process's own HTTP layer — which is what keeps features decoupled on the
server while still letting the chatbot act across all of them.

Registered once at import, starting around a dozen tools; nothing about the mechanism assumes
a particular count, so it scales as features are added without the chatbot's system prompt
growing — the top-K retrieval in ``index.py`` is exactly what keeps it from growing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    #: ``async (user, payload) -> dict``, awaited from the chat agent's tool-use loop
    #: (``saas/chat/agent.py``). Blocking work inside a handler (DB session, LLM call) must
    #: wrap itself in ``anyio.to_thread.run_sync`` rather than block the event loop directly.
    handler: Callable[[Any, dict], Awaitable[dict]]


_REGISTRY: dict[str, ToolSpec] = {}


def register(spec: ToolSpec) -> None:
    _REGISTRY[spec.name] = spec


def all_tools() -> list[ToolSpec]:
    return list(_REGISTRY.values())


def get(name: str) -> ToolSpec | None:
    return _REGISTRY.get(name)


def _lazy_register_all() -> None:
    """Imported by ``saas/chat/agent.py`` after every feature module has had a chance to
    import (and thereby register) its own tools. Importing feature services here directly
    would make ``toolrag`` depend on every feature, inverting the dependency the plan is
    built around — so the features register themselves, and this module only stores them."""
    from saas.billing import tools as _billing_tools  # noqa: F401
    from saas.llm import tools as _llm_tools  # noqa: F401
    from saas.novelty import tools as _novelty_tools  # noqa: F401
    from saas.presubmission import tools as _presubmission_tools  # noqa: F401
    from saas.review import tools as _review_tools  # noqa: F401


def ensure_loaded() -> None:
    if not _REGISTRY:
        _lazy_register_all()
