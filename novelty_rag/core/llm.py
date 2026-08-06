"""One structured LLM turn, with the two recovery behaviours this repo learned the hard way.

A port of ``experiments/common/llm.py``. Its docstring records why it exists rather than
wrapping v0's ``call_tool_json``, and both reasons still apply here — more so, because gold-set
mining asks for long structured output (every argument a reviewer made, each with a verbatim
quote) and both failures get likelier the longer the output is:

1. **Truncation** — the arguments string ends mid-value. Retry; the call is a pure function of
   its prompt and the caller caches the result.
2. **Trailing data** — the model emits a complete object then starts a second one, so
   ``json.loads`` raises ``Extra data: line 1 column 3150``. Retrying does *not* help: this
   repo's trial log records the novelty-gate adjudicator hitting it three consecutive times
   with the same error on the same paper, which is a stable property of the prompt, not a flake.
   The first object is complete and valid, so take it and count the recovery.

The counter matters. A rising trailing-data rate means the prompt is asking for too much at
once, and that is information about the prompt rather than noise to swallow.

Added here beyond the port: a ``CallLedger`` so every call is counted per stage. The loop
prices iterations in calls, and ``--dry-run`` claims to be exact about them, so nothing may
issue a call without it being recorded.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any

#: Errors worth retrying: the model produced something, it just wasn't parseable.
_RETRYABLE = (json.JSONDecodeError, ValueError)


@dataclass
class CallLedger:
    """Counts of what a run actually spent. Reported in calls and tokens, never dollars.

    Dollars would be wrong by construction: the Agent SDK's CLI prices whatever endpoint it is
    pointed at using Anthropic's rates, and this package's workhorse vendor is DeepSeek.
    """

    calls: int = 0
    calls_by_stage: dict[str, int] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    trailing_data_recoveries: int = 0
    retries: int = 0
    failures: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, stage: str, *, input_tokens: int = 0, output_tokens: int = 0) -> None:
        with self._lock:
            self.calls += 1
            self.calls_by_stage[stage] = self.calls_by_stage.get(stage, 0) + 1
            self.input_tokens += int(input_tokens or 0)
            self.output_tokens += int(output_tokens or 0)

    def note(self, what: str) -> None:
        with self._lock:
            if what == "trailing_data":
                self.trailing_data_recoveries += 1
            elif what == "retry":
                self.retries += 1
            elif what == "failure":
                self.failures += 1

    def to_dict(self) -> dict:
        return {
            "calls": self.calls,
            "calls_by_stage": dict(sorted(self.calls_by_stage.items())),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "trailing_data_recoveries": self.trailing_data_recoveries,
            "retries": self.retries,
            "failures": self.failures,
        }


#: Process-wide default, so a stage that forgets to thread a ledger through still counts.
LEDGER = CallLedger()


def parse_arguments(raw: str, *, ledger: CallLedger | None = None) -> dict:
    """Parse a tool call's ``arguments``, tolerating a second object glued on the end.

    Raises when the *first* object is itself incomplete — that is truncation, which is genuinely
    retryable, and quietly returning a partial object would poison the cache.
    """
    led = ledger or LEDGER
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        if "Extra data" not in str(exc):
            raise
        value, end = json.JSONDecoder().raw_decode(raw)
        led.note("trailing_data")
        discarded = len(raw) - end
        print(f"    tool call carried {discarded} trailing characters after a complete "
              f"object; using the first object")
    if not isinstance(value, dict):
        # Occasionally the arguments parse as a bare JSON string or list rather than the object
        # the schema demands. Caught here, because a caller caching the malformed value poisons
        # every later reuse of it.
        raise ValueError(f"tool call returned {type(value).__name__}, expected an object")
    return value


def _usage(response) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0
    return (
        int(getattr(usage, "prompt_tokens", 0) or getattr(usage, "input_tokens", 0) or 0),
        int(getattr(usage, "completion_tokens", 0) or getattr(usage, "output_tokens", 0) or 0),
    )


def call_tool_json(
    vendor,
    tool: dict,
    system: str,
    user: str,
    *,
    stage: str = "unknown",
    max_tokens: int = 4096,
    retries: int = 3,
    backoff: float = 2.0,
    label: str = "",
    ledger: CallLedger | None = None,
    **chat_kwargs: Any,
) -> dict:
    """One structured LLM turn, retried on unparseable output. Raises on final failure."""
    from review_pipeline.infra.clients import get_tool_call

    led = ledger or LEDGER
    last: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        try:
            response = vendor.chat(system=system, user=user, max_tokens=max_tokens,
                                   tools=[tool], **chat_kwargs)
            prompt_tokens, completion_tokens = _usage(response)
            led.record(stage, input_tokens=prompt_tokens, output_tokens=completion_tokens)
            return parse_arguments(get_tool_call(response).function.arguments, ledger=led)
        except _RETRYABLE as exc:
            last = exc
            if attempt < max(1, retries):
                led.note("retry")
                where = f"{label} " if label else ""
                print(f"    {where}attempt {attempt} returned unparseable output "
                      f"({type(exc).__name__}); retrying")
                time.sleep(backoff * attempt)
    led.note("failure")
    raise RuntimeError(
        f"{label or 'tool call'} produced unparseable output after {retries} attempts: {last}"
    ) from last


#: Our stage names mapped onto v0's fixed ``config.LLM_STAGES``. v0 only knows
#: ``query/relevance/plan/summary/review/score``, so an unmapped name would silently fall back
#: to the global default and make ``LLM_<STAGE>_*`` routing a no-op for that stage.
#: ``mine`` and ``adjudicate`` route through ``review`` because they are the long
#: structured-output calls, which is what that stage's token ceiling is tuned for.
STAGE_ALIASES: dict[str, str] = {
    "mine": "review",
    "adjudicate": "review",
    "claims": "review",
    "setting": "summary",
    "resolve": "relevance",
    "query": "query",
    "hyde": "query",
}


def vendor_for(stage: str, *, vendor: str | None = None):
    """The ``LLMVendor`` for one of *our* stages, optionally pinned to a named vendor.

    Imports lazily: ``review_pipeline.infra.config`` loads a HuggingFace tokenizer at import
    time, so a module-level import would make even ``--dry-run`` and the offline tests pay for
    it — and the point of this package is that most loop iterations cost nothing at all.

    With ``vendor=None`` this follows v0's own resolution (``LLM_<STAGE>_*`` then the global
    default), matching ``p01_e2_novelty_gate``. With ``vendor`` set it builds the target
    explicitly from the vendor preset, matching ``p04_e1_dim_agent_ablation`` — and raises when
    that vendor has no key rather than falling back, because a sweep that silently ran on the
    default vendor would compare two arms that are not different.
    """
    from review_pipeline.infra import clients

    v0_stage = STAGE_ALIASES.get(stage, stage)
    if not vendor:
        return clients.LLMVendor.for_stage(v0_stage)

    preset_key = clients.resolve_vendor(vendor)
    preset = clients._VENDOR_PRESETS[preset_key]
    api_key = clients.vendor_key(preset)
    if not api_key:
        raise SystemExit(
            f"vendor {preset_key!r} has no API key — set {preset['env_var']} in .env"
        )
    return clients.LLMVendor(
        provider=preset["provider"],
        model=preset["model"],
        base_url=preset["base_url"],
        api_key=api_key,
        max_tokens=int(clients._num(preset.get("max_tokens"), 0)),
        timeout=clients._num(preset.get("timeout"), 0),
    )
