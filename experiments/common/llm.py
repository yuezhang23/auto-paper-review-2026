"""LLM call helper for the experiments layer.

v0's ``call_tool_json`` is ``vendor.chat → get_tool_call → json.loads``, and
``infra.clients.llm_chat`` retries when a response contains *no* tool call at all. Neither
handles the two failures this layer actually hits, both of which get more likely the longer
the structured output is — and an evaluation harness asks for long structured output by
nature (a 12-issue canonical list with verbatim quotes, a per-claim adjudication with
reasoning).

1. **Truncation.** The arguments string ends mid-value. Nothing to do but retry; these calls
   are pure functions of their prompt and the caller caches the result.
2. **Trailing data.** The model emits a complete object and then starts a second one, so
   ``json.loads`` raises ``Extra data: line 1 column 3150``. Retrying does *not* help — it is
   a stable property of the prompt, and the novelty-gate adjudicator hit it on three
   consecutive attempts for the same paper. But the first object is complete and valid, so
   the right response is to take it and record that something was discarded.

Handling (2) means parsing the arguments here rather than delegating, which is why this
duplicates the three-line body of v0's helper instead of wrapping it.
"""
from __future__ import annotations

import json
import time
from typing import Any

#: Errors worth retrying: the model produced something, it just wasn't parseable.
_RETRYABLE = (json.JSONDecodeError, ValueError)

#: Set when a call's arguments carried trailing junk after a complete object. Counted rather
#: than silently swallowed — a rising rate means the prompt is asking for too much at once.
TRAILING_DATA_RECOVERIES = 0


def parse_arguments(raw: str) -> dict:
    """Parse a tool call's ``arguments``, tolerating a second object glued on the end.

    Raises when the *first* object is itself incomplete — that is truncation, which is
    genuinely retryable, and quietly returning a partial object would poison the cache.
    """
    global TRAILING_DATA_RECOVERIES
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        if "Extra data" not in str(exc):
            raise
        value, end = json.JSONDecoder().raw_decode(raw)
        TRAILING_DATA_RECOVERIES += 1
        discarded = len(raw) - end
        print(f"    tool call carried {discarded} trailing characters after a complete "
              f"object; using the first object")
    if not isinstance(value, dict):
        # Occasionally the arguments parse as a bare JSON string or list rather than the
        # object the schema demands. Caught here rather than downstream, because a caller
        # caching the malformed value poisons every later reuse of it.
        raise ValueError(f"tool call returned {type(value).__name__}, expected an object")
    return value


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
    from review_pipeline.infra.clients import get_tool_call

    last: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        try:
            response = vendor.chat(system=system, user=user, max_tokens=max_tokens,
                                   tools=[tool], **chat_kwargs)
            return parse_arguments(get_tool_call(response).function.arguments)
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
