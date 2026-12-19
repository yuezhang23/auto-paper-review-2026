"""Per-user model switching (infra problem #8) — an independent ``LLMVendor`` for a given
stage + vendor name, built without mutating process-wide env vars.

``paperlib.clients.stage_env_for`` exists for exactly this kind of vendor selection but writes
into ``os.environ``, which is fine for one experiment arm run start-to-finish but unsafe here:
two concurrent jobs for two users who each picked a different vendor would race on the same
global state. Building the ``LLMVendor`` directly from the preset table sidesteps that.
"""
from __future__ import annotations

from paperlib.clients import _VENDOR_PRESETS, LLMVendor, agent_sdk_target, resolve_vendor, vendor_key

from saas import settings
from saas.llm.gateway import LiteLLMChatClient, model_group_for


def vendor_for(preferred_vendor: str | None, stage: str) -> LLMVendor:
    """``stage`` is one of ``paperlib.config.LLM_STAGES`` ("score", "review", ...); used only
    as the fallback when the preferred vendor can't be resolved, via ``LLMVendor.for_stage``.

    ``preferred_vendor == "auto"`` routes through ``saas.llm.gateway``'s LiteLLM Router
    instead of one pinned vendor: every call site below this function is unaware of the
    difference, since what travels is still a plain ``LLMVendor`` — only its ``_client`` is a
    multi-vendor shim instead of one vendor's raw OpenAI client.
    """
    name = preferred_vendor or settings.DEFAULT_VENDOR
    group = model_group_for(name)
    if group is not None:
        vendor = LLMVendor(provider="auto", model=group, base_url="", api_key="")
        vendor._client = LiteLLMChatClient(model_name=group)
        return vendor
    try:
        key = resolve_vendor(name)
    except ValueError:
        key = resolve_vendor(settings.DEFAULT_VENDOR)
    preset = _VENDOR_PRESETS[key]
    if preset["kind"] != "openai":
        # The native-Anthropic preset doesn't fit the OpenAI-compatible shape the review/
        # scoring call sites use; fall back to that stage's configured default instead.
        return LLMVendor.for_stage(stage)
    return LLMVendor(
        provider=preset["provider"],
        model=preset["model"],
        base_url=preset["base_url"],
        api_key=vendor_key(preset),
        max_tokens=int(preset.get("max_tokens") or 0),
        timeout=float(preset.get("timeout") or 0),
    )


def agent_sdk_target_for(preferred_vendor: str | None) -> tuple[str, dict[str, str], str]:
    """``(model, env, vendor)`` for the Claude Agent SDK's underlying CLI, honoring a user's
    model preference where the Agent SDK can actually reach it.

    ``paperlib.clients.agent_sdk_target`` only knows ``"deepseek"`` and ``"anthropic"`` — the
    Agent SDK's CLI speaks the Anthropic Messages API, so a plain OpenAI preference (which has
    no Anthropic-compatible endpoint) falls back to the platform default agent vendor rather
    than failing the whole chat turn over an orthogonal model choice.

    ``vendor`` is the resolved vendor key that actually ends up driving the call (after the
    alias/fallback resolution below) — callers must log *this*, not a hardcoded "anthropic":
    the Agent SDK's ``env`` override can point its CLI at a completely different vendor's
    endpoint (DeepSeek's Anthropic-compatible one, by default), so "which vendor served this
    call" and "which protocol the SDK speaks" are two different questions.
    """
    name = preferred_vendor or settings.DEFAULT_VENDOR
    try:
        model, env = agent_sdk_target(name)
    except ValueError:
        name = settings.DEFAULT_VENDOR
        model, env = agent_sdk_target(name)
    resolved = name.strip().lower()
    resolved = {"claude": "anthropic", "gpt": "openai"}.get(resolved, resolved)
    return model, env, resolved
