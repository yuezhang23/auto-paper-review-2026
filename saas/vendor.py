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


def vendor_for(preferred_vendor: str | None, stage: str) -> LLMVendor:
    """``stage`` is one of ``paperlib.config.LLM_STAGES`` ("score", "review", ...); used only
    as the fallback when the preferred vendor can't be resolved, via ``LLMVendor.for_stage``."""
    name = preferred_vendor or settings.DEFAULT_VENDOR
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


def agent_sdk_target_for(preferred_vendor: str | None) -> tuple[str, dict[str, str]]:
    """``(model, env)`` for the Claude Agent SDK's underlying CLI, honoring a user's model
    preference where the Agent SDK can actually reach it.

    ``paperlib.clients.agent_sdk_target`` only knows ``"deepseek"`` and ``"anthropic"`` — the
    Agent SDK's CLI speaks the Anthropic Messages API, so a plain OpenAI preference (which has
    no Anthropic-compatible endpoint) falls back to the platform default agent vendor rather
    than failing the whole chat turn over an orthogonal model choice.
    """
    name = preferred_vendor or settings.DEFAULT_VENDOR
    try:
        return agent_sdk_target(name)
    except ValueError:
        return agent_sdk_target(settings.DEFAULT_VENDOR)
