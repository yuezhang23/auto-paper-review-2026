"""
Shared helpers for the stage implementations.

Small, dependency-light utilities that several stages (and the module-inlined
stages in ``modules/``) would otherwise duplicate. Kept here — next to the
stages — because they are consumed by multiple modules; see the ``stages/``
note in CLAUDE.md.
"""
from __future__ import annotations

import json
from typing import Any

from review_pipeline.infra.clients import LLMVendor, get_tool_call


def call_tool_json(
    vendor: LLMVendor,
    tool: dict,
    system: str,
    user: str,
    max_tokens: int = 1024,
    **chat_kwargs: Any,
) -> dict:
    """Run one function-calling chat turn and return the tool call's parsed arguments.

    Collapses the ``vendor.chat(..., tools=[tool]) → get_tool_call → json.loads``
    boilerplate shared by every structured-output stage. Extra keyword arguments
    (e.g. ``thinking=False``) are forwarded to ``vendor.chat``.
    """
    response = vendor.chat(
        system=system, user=user, max_tokens=max_tokens, tools=[tool], **chat_kwargs
    )
    tool_call = get_tool_call(response)
    return json.loads(tool_call.function.arguments)


def build_related_work_context(summaries: dict) -> str:
    """Render related-work summaries into a prompt block (empty string when none).

    Accepts a mapping whose values are either dicts or objects exposing
    ``title`` / ``summary``, so it serves both the review generator (dict
    summaries) and the scorer (which may see either).
    """
    if not summaries:
        return ""
    lines = ["=== RELATED WORK SUMMARIES ===\n"]
    for i, (arxiv_id, info) in enumerate(summaries.items(), 1):
        if isinstance(info, dict):
            title = info.get("title", arxiv_id)
            summary = info.get("summary", "")
        else:
            title = getattr(info, "title", arxiv_id)
            summary = getattr(info, "summary", "")
        lines.append(f"[{i}] {title} (arXiv:{arxiv_id})\n{summary}\n")
    return "\n".join(lines)
