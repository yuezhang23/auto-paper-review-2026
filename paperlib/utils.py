"""
Shared helpers for the stage implementations.

Small, dependency-light utilities that several stages (and the module-inlined
stages in ``modules/``) would otherwise duplicate. Kept here — next to the
stages — because they are consumed by multiple modules; see the ``stages/``
note in CLAUDE.md.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from paperlib.clients import LLMVendor, get_tool_call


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
    return loads_tool_arguments(tool_call.function.arguments)


def loads_tool_arguments(arguments: str) -> dict:
    """Parse a tool call's arguments, repairing the ways a wide schema comes back broken.

    On the 7-dimension score tool, ``deepseek-v4-pro`` closes the outer object one brace too
    early — ``{"originality": {…}}, "importance_…": {…}, …`` — so the first dimension parses
    and the other six sit at the wrong nesting level. A bare ``json.loads`` raises "Extra
    data" and the whole (expensive) call is lost. Worse, the obvious repair of decoding the
    first complete object keeps one dimension out of seven and *looks* like an answer.

    Strategies are tried in order of how much they recover, and a well-formed object takes
    the fast path untouched, so this can only ever rescue a parse that would otherwise have
    raised or half-succeeded.
    """
    try:
        return json.loads(arguments)
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()

    # Strategy 1 — recover `"key": {...}` pairs wherever they appear.
    #
    # The observed failure on a wide schema is not concatenated objects but an outer object
    # closed one brace too early: `{"originality": {...}}, "importance_...": {...}, ...`.
    # Everything after that stray brace is well-formed and simply at the wrong nesting
    # level, so keying off the property names recovers all of it. Scanning for bare `{`
    # instead would pick up the *inner* objects and produce a dict keyed by
    # `rationale`/`score`, which looks like a partial answer rather than a broken one.
    keyed: dict = {}
    for match in re.finditer(r'"([A-Za-z_][A-Za-z0-9_]*)"\s*:\s*(?=[{\[])', arguments):
        try:
            value, _ = decoder.raw_decode(arguments, match.end())
        except json.JSONDecodeError:
            continue
        keyed.setdefault(match.group(1), value)
    if keyed:
        return keyed

    # Strategy 2 — genuinely concatenated top-level objects.
    merged: dict = {}
    index = 0
    while (start := arguments.find("{", index)) >= 0:
        try:
            obj, end = decoder.raw_decode(arguments, start)
        except json.JSONDecodeError:
            index = start + 1
            continue
        if isinstance(obj, dict):
            merged.update(obj)
        index = end
    if merged:
        return merged
    raise ValueError(f"tool arguments were not valid JSON: {arguments[:200]!r}")


#: Every root a a related-work run may have mirrored ``summaries.json`` to.
#: The pipeline that wrote the first is gone; ``experiments.common.cache.ArmStageCache``
#: writes the second. Both are read-only history now. ``paperlib/`` is a top-level package
#: (sibling to ``research/``, which holds both), so these reach into ``research/`` explicitly
#: rather than via a parent of ``__file__``.
_STEP_OUTPUT_ROOTS = (
    Path(__file__).resolve().parents[1] / "research" / "step_outputs",
    Path(__file__).resolve().parents[1] / "research" / "experiments" / "step_outputs",
)


def load_cached_summaries(stem: str) -> dict:
    """Related-work summaries a previous related-work run left on disk, or ``{}``.

    Exists because the two fast iteration loops — ``score_one`` and the p04 ablation harness —
    both passed a hard-coded ``{}`` for ``summaries``. That is not a small gap: the
    ``related_work`` context flag is what distinguishes the two prior-art agents from the other
    five, and the ``norelated`` ablation variant exists precisely to turn it off. With an empty
    dict on both sides, `norelated` and `default` render byte-identical prompts, so **every
    `norelated` number produced through those entry points measured nothing**.

    Callers that require summaries should check the result rather than trusting it: a silent
    empty dict is exactly how the no-op went unnoticed.
    """
    for root in _STEP_OUTPUT_ROOTS:
        if not root.exists():
            continue
        for path in sorted(root.rglob(f"{stem}/summaries.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if isinstance(payload, dict) and payload:
                return payload
    return {}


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
