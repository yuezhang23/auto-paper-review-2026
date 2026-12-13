"""The chatbot's own window into the model gateway: what vendors are configured, which are
vision-capable, and (soon) which the Router currently considers healthy. Lets the agent answer
"what models can you use?" or "why did that run on OpenAI instead of DeepSeek?" by calling a
tool instead of the answer being baked into its system prompt, same as every other feature's
chat tools."""
from __future__ import annotations

import anyio

from saas.db.models import User
from saas.llm import registry
from saas.toolrag.registry import ToolSpec, register


async def _handle_list_available_models(_user: User, _payload: dict) -> dict:
    return await anyio.to_thread.run_sync(registry.describe)


register(ToolSpec(
    name="list_available_models",
    description=(
        "List which LLM vendors are currently configured for plain text generation and which "
        "are vision-capable (for chat image attachments), and the group names 'auto' vendor "
        "mode fails over across."
    ),
    input_schema={"type": "object", "properties": {}},
    handler=_handle_list_available_models,
))
