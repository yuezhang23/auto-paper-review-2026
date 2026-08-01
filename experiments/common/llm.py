"""LLM call helper for the experiments layer.

Wraps the baseline's ``call_tool_json`` with a retry on *malformed tool-call arguments*.
``infra.clients.llm_chat`` already retries when a response contains no tool call at all,
but not when the tool call is present and its ``arguments`` string fails to parse — and
that is the failure actually seen here: long structured outputs (a 12-issue canonical list
with verbatim quotes) come back truncated mid-string.

Observed rate is a few percent per call, which is negligible once, and near-certain across
the few hundred calls an experiment sweep makes. Retrying is safe: these calls are pure
functions of their prompt, and the caller caches the result.
"""
from __future__ import annotations

import json
import time
from typing import Any

#: Errors worth retrying: the model produced something, it just wasn't parseable.
_RETRYABLE = (json.JSONDecodeError, ValueError)


def call_tool_json(
    vendor,
    tool: dict,
    system: str,
    user: str,
    *,
    max_tokens: int = 4096,
    retries: int = 3,
    backoff: float = 2.0,
    label: str = "",
    **chat_kwargs: Any,
) -> dict:
    """One structured LLM turn, retried on unparseable output. Raises on final failure."""
    from review_pipeline.modules.shared.utils import call_tool_json as _base

    last: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        try:
            result = _base(vendor, tool, system, user, max_tokens=max_tokens, **chat_kwargs)
            if not isinstance(result, dict):
                # Occasionally the arguments parse as a bare JSON string or list rather than
                # the object the schema demands. Caught here rather than downstream, because
                # a caller caching the malformed value poisons every later reuse of it.
                raise ValueError(
                    f"tool call returned {type(result).__name__}, expected an object")
            return result
        except _RETRYABLE as exc:
            last = exc
            if attempt < max(1, retries):
                where = f"{label} " if label else ""
                print(f"    {where}attempt {attempt} returned unparseable output "
                      f"({type(exc).__name__}); retrying")
                time.sleep(backoff * attempt)
    raise RuntimeError(
        f"{label or 'tool call'} produced unparseable output after {retries} attempts: {last}"
    ) from last
