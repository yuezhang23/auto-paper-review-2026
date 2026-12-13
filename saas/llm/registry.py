"""Which vendor backs which model group, in LiteLLM's own deployment shape.

A "group" (LiteLLM's ``model_name``) is what the rest of this platform asks for —
``"text-default"`` or ``"vision-default"`` — never a bare model string. Every deployment under
a group uses its *own* vendor's key, read from :mod:`paperlib.config` at call time (the same
source ``paperlib.clients._VENDOR_PRESETS`` reads), so adding, removing or reordering a vendor
here never touches a call site, and one vendor's outage or exhausted quota can never masquerade
as another's by sharing a key.

Only vendors with a configured key are listed — an unconfigured vendor is absent, not present
with an empty key that would fail every call it's tried on.
"""
from __future__ import annotations

from paperlib import config

#: Deployments backing the Claude-Agent-SDK chat agent's own text generation are deliberately
#: NOT here — that agent shells out to the Claude Code CLI, which only speaks the Anthropic
#: Messages API (native or Anthropic-compatible), so it is routed by
#: ``paperlib.clients.agent_sdk_target`` / ``saas.vendor.agent_sdk_target_for``, not this
#: gateway. This registry is for the platform's own plain completion calls — presubmission,
#: review, revise_section, novelty's claim/adjudication steps — and for chat image description.
TEXT_GROUP = "text-default"
VISION_GROUP = "vision-default"

#: litellm model ids that accept an ``image_url`` content block — used to label the registry
#: for introspection (the ``list_available_models`` chat tool), not to gate anything at
#: call time (an unsupported model would just error, same as any other provider failure).
VISION_CAPABLE: frozenset[str] = frozenset({"openai/gpt-4o-mini", "openai/gpt-4o", "anthropic/" + config.CLAUDE_MODEL})


def _deployment(model_name: str, litellm_model: str, api_key: str, api_base: str | None = None) -> dict:
    params: dict[str, object] = {"model": litellm_model, "api_key": api_key}
    if api_base:
        params["api_base"] = api_base
    return {"model_name": model_name, "litellm_params": params}


def text_deployments() -> list[dict]:
    """Every configured text vendor, native litellm provider prefixes where one exists
    (``deepseek/``, ``anthropic/``) and the generic OpenAI-compatible-endpoint form
    (``openai/<model>`` + ``api_base``) for the two custom endpoints (Kimi, Qwen) litellm has
    no dedicated provider id for in this installed version."""
    out: list[dict] = []
    if config.DEEPSEEK_API_KEY:
        out.append(_deployment(TEXT_GROUP, f"deepseek/{config.DEEPSEEK_MODEL}", config.DEEPSEEK_API_KEY))
    if config.OPENAI_API_KEY:
        out.append(_deployment(TEXT_GROUP, f"openai/{config.GPT4_MODEL}", config.OPENAI_API_KEY))
    if config.ANTHROPIC_API_KEY:
        out.append(_deployment(TEXT_GROUP, f"anthropic/{config.CLAUDE_MODEL}", config.ANTHROPIC_API_KEY))
    if config.KIMI_API_KEY:
        out.append(_deployment(TEXT_GROUP, f"openai/{config.KIMI_MODEL}", config.KIMI_API_KEY, config.KIMI_BASE_URL))
    if config.QWEN_API_KEY:
        out.append(_deployment(TEXT_GROUP, f"openai/{config.QWEN_MODEL}", config.QWEN_API_KEY, config.QWEN_BASE_URL))
    return out


def vision_deployments() -> list[dict]:
    """Vision-capable deployments only — a small, deliberately short list: this platform never
    sends a paper's own figures to a model (CLAUDE.md: images are stripped before any text
    reaches a model), so this group exists solely for a user attaching an image in chat."""
    out: list[dict] = []
    if config.OPENAI_API_KEY:
        out.append(_deployment(VISION_GROUP, "openai/gpt-4o-mini", config.OPENAI_API_KEY))
    if config.ANTHROPIC_API_KEY:
        out.append(_deployment(VISION_GROUP, f"anthropic/{config.CLAUDE_MODEL}", config.ANTHROPIC_API_KEY))
    return out


def model_list() -> list[dict]:
    deployments = text_deployments() + vision_deployments()
    if not deployments:
        raise RuntimeError(
            "No LLM vendor has a configured API key — set at least one of "
            "DEEPSEEK_API_KEY/OPENAI_API_KEY/ANTHROPIC_API_KEY/MOONSHOT_API_KEY/"
            "DASHSCOPE_API_KEY in .env."
        )
    return deployments


def describe() -> dict:
    """Human-readable registry snapshot — the ``list_available_models`` chat tool's data
    source and ``GET /api/llm/models``'s."""
    text = text_deployments()
    vision = vision_deployments()
    return {
        "text_group": TEXT_GROUP,
        "vision_group": VISION_GROUP,
        "text_models": [d["litellm_params"]["model"] for d in text],
        "vision_models": [d["litellm_params"]["model"] for d in vision],
    }
