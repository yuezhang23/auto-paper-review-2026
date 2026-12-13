"""The customer-service chatbot, as one Claude Agent SDK agent per turn.

Mirrors the pattern ``.claude/scoring-agents/score-<dim>.md`` uses for dimension scoring —
one autonomous agent, its tools declared up front — but this agent is defined in code, not in
``.claude/scoring-agents/``, because it is product code rather than a scoring rubric (that
directory's whole point, per its own README, is Python contributing no judgment of its own;
here the chatbot *is* the judgment).

The tool set sent to the SDK is **not** the full registry — that's the real Tool-RAG layer.
``saas/toolrag/index.py`` picks the top-K tools relevant to the user's latest message, and
only those are wrapped as SDK MCP tools for this turn. A tool's SDK handler calls straight into
its owning feature's ``service.py`` (via ``ToolSpec.handler``, looked up in the registry) —
never back through this process's own HTTP layer — and is bound to the requesting ``user`` by
closure, built fresh per turn rather than registered once at import, since authorization
(whose papers a tool may touch) is per-request, not global.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ResultMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    create_sdk_mcp_server,
    tool as sdk_tool,
)

from saas import usage, vendor as vendor_mod
from saas.db.models import User
from saas.toolrag.index import top_k_tools
from saas.toolrag.registry import ToolSpec

logger = logging.getLogger(__name__)

_MCP_SERVER_NAME = "saas"

_SYSTEM_PROMPT = (
    "You are the customer-service assistant for an AI paper-review platform. You help "
    "authors run pre-submission checks, generate and revise peer reviews, run the premium "
    "novelty checker, search for related work, and manage their subscription. Use the tools "
    "given to you rather than describing what you would do. If a tool reports an error "
    "(including a premium-feature paywall), relay it plainly and, for a paywall, offer the "
    "checkout link. Keep replies short — this is a chat widget, not a report."
)


def _bind_sdk_tool(spec: ToolSpec, user: User):
    """Wraps one ``ToolSpec`` as an SDK ``@tool``-decorated handler bound to this turn's user.

    The SDK calls this with the model's parsed arguments and expects the MCP tool-result
    shape back (``{"content": [{"type": "text", "text": ...}]}``) — ``ToolSpec.handler``
    returns a plain dict, so that's the one piece of translation this function does.
    """
    async def _handler(args: dict[str, Any]) -> dict[str, Any]:
        result = await spec.handler(user, args)
        return {"content": [{"type": "text", "text": json.dumps(result)}]}

    return sdk_tool(spec.name, spec.description, spec.input_schema)(_handler)


async def run_turn(user: User, message: str, history: list[dict]) -> dict:
    """One chat turn. Returns ``{"reply", "tools_offered", "tools_used"}`` — the last two are
    what the usage dashboard reads to show the Tool-RAG token saving (how many tools were
    offered this turn vs. the full registry) and what actually got called.
    """
    offered = top_k_tools(message)
    server = create_sdk_mcp_server(
        name=_MCP_SERVER_NAME, tools=[_bind_sdk_tool(spec, user) for spec in offered]
    )
    allowed = [f"mcp__{_MCP_SERVER_NAME}__{spec.name}" for spec in offered]

    model, env = vendor_mod.agent_sdk_target_for(user.preferred_vendor)
    options = ClaudeAgentOptions(
        system_prompt=_SYSTEM_PROMPT,
        model=model,
        env=env,
        mcp_servers={_MCP_SERVER_NAME: server},
        allowed_tools=allowed,
        max_turns=6,
    )

    prompt = _render_prompt(message, history)
    reply_text: list[str] = []
    tool_calls: dict[str, dict] = {}  # tool_use_id -> {"name", "input"}
    tools_used: list[dict] = []
    start = time.monotonic()

    async with ClaudeSDKClient(options=options) as client:
        await client.query(prompt)
        async for msg in client.receive_response():
            if isinstance(msg, AssistantMessage):
                for block in msg.content:
                    if isinstance(block, TextBlock):
                        reply_text.append(block.text)
                    elif isinstance(block, ToolUseBlock):
                        tool_calls[block.id] = {"name": block.name, "input": block.input}
            elif isinstance(msg, UserMessage) and isinstance(msg.content, list):
                for block in msg.content:
                    if isinstance(block, ToolResultBlock):
                        call = tool_calls.get(block.tool_use_id, {})
                        tools_used.append({
                            "name": call.get("name"), "input": call.get("input"),
                            "result": block.content, "is_error": bool(block.is_error),
                        })
            elif isinstance(msg, ResultMessage):
                break

    latency_ms = int((time.monotonic() - start) * 1000)
    usage.log_usage_event(
        feature="chat", stage="turn", vendor="anthropic", model=model,
        tokens_in=(len(prompt) + sum(len(json.dumps(c["input"] or {})) for c in tool_calls.values())) // 4,
        tokens_out=sum(len(t) for t in reply_text) // 4, latency_ms=latency_ms, user_id=user.id,
    )
    return {
        "reply": "\n".join(reply_text).strip() or "(no text reply — see tool results)",
        "tools_offered": [spec.name for spec in offered],
        "tools_used": tools_used,
    }


def _render_prompt(message: str, history: list[dict]) -> str:
    if not history:
        return message
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in history[-10:])
    return f"Conversation so far:\n{transcript}\n\nuser: {message}"
