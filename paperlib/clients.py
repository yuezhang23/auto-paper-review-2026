"""
Initialized API clients for the review pipeline.

PipelineClients is created once in main.py from CLI-supplied keys and passed
through run_pipeline to each stage function.  No module outside this file
should construct API clients directly.

The generation/scoring LLM is reached through the OpenAI-compatible Chat
Completions API, so any vendor exposing such an endpoint works without code
changes — see config.LLM_* (provider, base URL, model, api key). DeepSeek is
the default; OpenAI, OpenRouter, Together, Groq, Fireworks, Mistral, xAI and
local servers (vLLM, Ollama, LM Studio) all speak the same protocol.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

import anthropic
from openai import OpenAI
from tavily import TavilyClient

from paperlib import config

logger = logging.getLogger(__name__)


def build_llm_client(
    api_key: str | None = None,
    base_url: str | None = None,
    timeout: float | None = None,
) -> OpenAI:
    """Construct the OpenAI-compatible client for the configured LLM vendor.

    Centralizes the api_key/base_url resolution so every entry point (the
    pipeline and the standalone analysis scripts) talks to the same vendor.
    Falls back to config.LLM_* (which themselves fall back to the legacy
    DEEPSEEK_* values).

    ``timeout`` overrides the SDK default of a 600s read timeout with 2 retries — which,
    against a model that thinks for minutes, means ~30 minutes of waiting per call before
    anything surfaces. Reasoning vendors set this from their preset.
    """
    kwargs: dict[str, Any] = {
        "api_key": api_key or config.LLM_API_KEY,
        "base_url": base_url or config.LLM_BASE_URL,
    }
    if timeout:
        kwargs["timeout"] = float(timeout)
    return OpenAI(**kwargs)


def _num(value: Any, default: float = 0.0) -> float:
    """Parse a possibly-empty setting string. Unparseable reads as unset, never as an error."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def build_anthropic_client(api_key: str | None = None) -> anthropic.Anthropic:
    """Construct the native Anthropic SDK client (Messages API).

    Used by the standalone analysis scripts when LLM_VENDOR=anthropic, so they
    talk to Claude natively rather than through the OpenAI-compatible shim.
    Falls back to config.ANTHROPIC_API_KEY.
    """
    return anthropic.Anthropic(api_key=api_key or config.ANTHROPIC_API_KEY)


# ── Vendor presets ───────────────────────────────────────────────────────────
# One table mapping a user-facing vendor name to how to reach it. Used by the
# standalone analysis scripts' --vendor flag and by stage_env_for(), which routes
# a whole experiment arm at one vendor.
#   kind     — "openai" (Chat Completions) or "anthropic" (native Messages API)
#   provider — config.LLM_PROVIDER value (shapes reasoning params, openai path)
#   base_url — endpoint (openai path only; the Anthropic SDK carries its own)
#   model    — model to request
#   key_attr — the config attribute holding this vendor's key, read at call time
#              so each vendor authenticates with its own credential
#   env_var  — the .env variable behind key_attr, named so a missing key can say what to set
#   max_tokens / timeout — optional budgets, for models that reason inside the output budget
_VENDOR_PRESETS: dict[str, dict[str, str]] = {
    "deepseek": {
        "kind": "openai",
        "provider": "deepseek",
        "base_url": config.DEEPSEEK_BASE_URL,
        "model": config.DEEPSEEK_MODEL,
        "key_attr": "DEEPSEEK_API_KEY",
        "env_var": "DEEPSEEK_API_KEY",
    },
    "openai": {
        "kind": "openai",
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "model": config.GPT4_MODEL,
        "key_attr": "OPENAI_API_KEY",
        "env_var": "OPENAI_API_KEY",
    },
    "kimi": {
        "kind": "openai",
        "provider": "moonshot",
        "base_url": config.KIMI_BASE_URL,
        "model": config.KIMI_MODEL,
        "key_attr": "KIMI_API_KEY",
        "env_var": "MOONSHOT_API_KEY",
        # kimi-k3 reasons before answering and charges it to the output budget, so a review
        # written under a 4096 ceiling loses its tail to the thinking. Measured: 730
        # reasoning tokens on a one-sentence prompt. It is also slow — 41s for a 471-token
        # prompt — so the SDK's 600s read timeout is not enough for a 26k-token paper.
        "max_tokens": "16384",
        "timeout": "1800",
    },
    "qwen": {
        "kind": "openai",
        "provider": "dashscope",
        "base_url": config.QWEN_BASE_URL,
        "model": config.QWEN_MODEL,
        "key_attr": "QWEN_API_KEY",
        "env_var": "DASHSCOPE_API_KEY",
        # qwen3.8-max also reasons inside the output budget (18 reasoning tokens on a
        # two-word prompt), so it gets the same headroom as kimi rather than the review
        # stage's 4096.
        "max_tokens": "16384",
        "timeout": "1800",
    },
    "anthropic": {
        "kind": "anthropic",
        "provider": "anthropic",
        "base_url": "",
        "model": config.CLAUDE_MODEL,
        "key_attr": "ANTHROPIC_API_KEY",
        "env_var": "ANTHROPIC_API_KEY",
    },
}
# Accepted --vendor aliases → canonical preset key.
_VENDOR_ALIASES: dict[str, str] = {
    "deepseek": "deepseek",
    "openai": "openai",
    "gpt": "openai",
    "kimi": "kimi",
    "moonshot": "kimi",
    "qwen": "qwen",
    "dashscope": "qwen",
    "anthropic": "anthropic",
    "claude": "anthropic",
}


def resolve_vendor(vendor: str | None) -> str:
    """Map a --vendor value (or alias) to a canonical preset key.

    Falls back to DeepSeek when unset. Raises ValueError on an unknown name so
    a typo fails loudly instead of silently using the default.
    """
    name = (vendor or "deepseek").strip().lower()
    if name not in _VENDOR_ALIASES:
        raise ValueError(
            f"Unknown vendor {vendor!r}. Choose one of: "
            f"{', '.join(sorted(_VENDOR_ALIASES))}."
        )
    return _VENDOR_ALIASES[name]


def vendor_key(preset: dict[str, str]) -> str:
    """This vendor's own API key, read from config at call time."""
    return getattr(config, preset["key_attr"], "") or ""


def stage_env_for(vendor: str) -> dict[str, str]:
    """``LLM_<STAGE>_*`` overrides that route **every** pipeline stage at one vendor.

    This is the per-arm form of vendor selection, for ``experiments/common/driver.py``'s
    ``ArmSpec.env``. It writes the *per-stage* variables rather than the global ``LLM_*``
    ones deliberately: ``config.LLM_MODEL`` and friends are resolved once at import, so
    setting them in ``os.environ`` after the fact changes nothing, whereas
    ``config.llm_stage_settings()`` re-reads ``LLM_<STAGE>_*`` on every call.

    Raises ValueError for a vendor with no key configured — a run that would produce 22
    authentication failures should not start.
    """
    key = resolve_vendor(vendor)
    preset = _VENDOR_PRESETS[key]
    if preset["kind"] != "openai":
        raise ValueError(
            f"Vendor {key!r} speaks the native Anthropic API, which the pipeline stages do "
            "not use. Route it through an OpenAI-compatible endpoint instead."
        )
    api_key = vendor_key(preset)
    if not api_key:
        raise ValueError(
            f"Vendor {key!r} has no API key — set {preset['env_var']} in your .env."
        )

    env: dict[str, str] = {}
    for stage in config.LLM_STAGES:
        s = stage.upper()
        env[f"LLM_{s}_PROVIDER"] = preset["provider"]
        env[f"LLM_{s}_API_KEY"] = api_key
        env[f"LLM_{s}_BASE_URL"] = preset["base_url"]
        env[f"LLM_{s}_MODEL"] = preset["model"]
        for budget in ("max_tokens", "timeout"):
            if preset.get(budget):
                env[f"LLM_{s}_{budget.upper()}"] = preset[budget]
    return env


# ── Claude Agent SDK target (multi-agent scorer) ────────────────────
# The Agent SDK runs the Claude Code CLI as a subprocess that speaks the Anthropic
# Messages API. To drive the scorer with a non-Anthropic vendor we point the CLI at
# that vendor's Anthropic-compatible endpoint via env vars merged into
# ClaudeAgentOptions.env. DeepSeek is the default; "anthropic" runs Claude natively.
def agent_sdk_target(vendor: str | None = None) -> tuple[str, dict[str, str]]:
    """Resolve ``(model, env)`` for the Claude Agent SDK given a vendor name.

    Returns the model to request and an env dict to merge into
    ``ClaudeAgentOptions.env`` so the underlying Claude Code CLI talks to the chosen
    vendor's Anthropic-compatible endpoint. DeepSeek is the default; ``"anthropic"``/
    ``"claude"`` runs natively (empty env, native ``ANTHROPIC_API_KEY``).

    Reads ``config.*`` at call time so runtime ``apply_llm_overrides`` is honored.
    Any vendor with an Anthropic-compatible endpoint can be driven without code edits
    via ``SCORE_AGENT_BASE_URL`` / ``SCORE_AGENT_API_KEY`` (override on top of the
    resolved preset). Raises ``ValueError`` on an unknown vendor name.
    """
    name = (vendor or "deepseek").strip().lower()
    name = {"claude": "anthropic", "gpt": "openai"}.get(name, name)

    if name == "anthropic":
        return config.CLAUDE_MODEL, {}

    presets: dict[str, dict[str, str]] = {
        "deepseek": {
            "base_url": f"{config.DEEPSEEK_BASE_URL.rstrip('/')}/anthropic",
            "api_key": config.DEEPSEEK_API_KEY,
            # The Anthropic-compatible endpoint serves "deepseek-chat"/"deepseek-reasoner";
            # config.DEEPSEEK_MODEL (used by the OpenAI chat path) may name a model that the
            # Anthropic endpoint silently returns empty for, so use a known-good default here.
            "model": os.getenv("DEEPSEEK_AGENT_MODEL", "deepseek-chat"),
        },
    }
    preset = presets.get(name)
    if preset is None and not os.getenv("SCORE_AGENT_BASE_URL"):
        raise ValueError(
            f"Unknown agent-SDK vendor {vendor!r}. Choose 'deepseek' or 'anthropic', "
            "or set SCORE_AGENT_BASE_URL/SCORE_AGENT_API_KEY for a custom "
            "Anthropic-compatible endpoint."
        )
    preset = preset or {"base_url": "", "api_key": config.LLM_API_KEY, "model": config.LLM_MODEL}

    base_url = os.getenv("SCORE_AGENT_BASE_URL") or preset["base_url"]
    api_key = os.getenv("SCORE_AGENT_API_KEY") or preset["api_key"]
    model = preset["model"]

    env = {
        "ANTHROPIC_BASE_URL": base_url,
        "ANTHROPIC_AUTH_TOKEN": api_key,
        # Empty out any inherited native key so it can't override the vendor token,
        # and mirror the model so CLI builds that read ANTHROPIC_MODEL agree with
        # options.model.
        "ANTHROPIC_API_KEY": "",
        "ANTHROPIC_MODEL": model,
    }
    return model, env


def setup_analysis_client(
    vendor: str | None = None,
    api_key: str | None = None,
    verify: bool = True,
) -> tuple[OpenAI | anthropic.Anthropic | None, str]:
    """Resolve a (vendor, api_key) pair into a ready, optionally-verified client.

    This is the single entry point the standalone analysis scripts use to honor
    their --vendor / --api flags. It:
      1. resolves the vendor (DeepSeek default; gpt/openai or anthropic/claude),
      2. folds the choice into config (so config.LLM_VENDOR and the OpenAI-path
         globals stay consistent for downstream llm_chat calls),
      3. builds the matching client, and
      4. if ``verify`` is set, makes one cheap, no-token call (models.list) to
         confirm the key actually authenticates.

    Returns ``(client, kind)`` where kind is ``"openai"`` or ``"anthropic"``.
    For the anthropic kind the returned client is an ``anthropic.Anthropic``;
    review_scoring's anthropic path builds its own client lazily, but returning
    it here lets callers verify setup uniformly. Raises RuntimeError if no key
    is available or verification fails.
    """
    key = resolve_vendor(vendor)
    preset = _VENDOR_PRESETS[key]
    kind = preset["kind"]

    if kind == "anthropic":
        config.apply_llm_overrides(vendor="anthropic", anthropic_api_key=api_key)
        if not config.ANTHROPIC_API_KEY:
            raise RuntimeError(
                "vendor=anthropic but no API key (pass --api or set "
                "ANTHROPIC_API_KEY in your .env / environment)."
            )
        client: OpenAI | anthropic.Anthropic = build_anthropic_client()
    else:
        # OpenAI-compatible path (DeepSeek default, or OpenAI/gpt/Kimi). Without an
        # explicit --api, use *this vendor's* key: config.LLM_API_KEY falls back to
        # DEEPSEEK_API_KEY, so inheriting it would send the DeepSeek key to OpenAI.
        config.apply_llm_overrides(
            vendor="openai",
            provider=preset["provider"],
            api_key=api_key or vendor_key(preset),
            base_url=preset["base_url"],
            model=preset["model"],
        )
        if not config.LLM_API_KEY:
            raise RuntimeError(
                f"vendor={key} but no API key (pass --api or set the relevant "
                "key in your .env / environment)."
            )
        client = build_llm_client()

    if verify:
        verify_client(client, kind)
    logger.info(
        "LLM client ready: vendor=%s kind=%s model=%s%s",
        key, kind,
        config.CLAUDE_MODEL if kind == "anthropic" else config.LLM_MODEL,
        "" if kind == "anthropic" else f" @ {config.LLM_BASE_URL}",
    )
    return client, kind


def verify_client(client: OpenAI | anthropic.Anthropic, kind: str) -> None:
    """Confirm a built client authenticates, via one cheap models.list() call.

    Both the OpenAI and Anthropic SDKs expose ``models.list()``, which costs no
    tokens but exercises auth + connectivity. Re-raises as RuntimeError with a
    clear message so a bad key surfaces at setup rather than mid-run.
    """
    try:
        client.models.list()
    except Exception as exc:  # auth error, bad base_url, network, …
        raise RuntimeError(
            f"{kind} client failed verification (models.list): {exc}"
        ) from exc


def _apply_thinking(kwargs: dict[str, Any], provider: str, want: bool) -> None:
    """Request or explicitly suppress reasoning, appropriate to the vendor.

    Vendors differ in how they expose chain-of-thought:
      - deepseek: `reasoning_effort` + `extra_body={"thinking": {...}}`. Some DeepSeek model
        ids reason by *default* with no params sent at all — observed on ``deepseek-v4-pro``,
        which returned non-empty `reasoning_content` (burning the completion budget) on a
        plain call with no thinking params, unlike ``deepseek-chat``, which defaults to none.
        So turning thinking off must be sent as `{"type": "disabled"}`, never just omitted —
        omitting it only suppresses thinking for models that already default to it off, and
        silently does nothing for one that defaults to it on, which is exactly how a
        ``thinking=False`` call still exhausted its budget on reasoning before ever reaching
        the requested tool call (seen on paperlib.scoring.ledger's evidence shard and
        saas/review/pipeline's generate_review, both already passing thinking=False).
      - openai (and most reasoning models): plain `reasoning_effort` when wanted; nothing to
        send to turn it off, since these don't default to reasoning either way.
    """
    if provider == "deepseek":
        kwargs["extra_body"] = {"thinking": {"type": "enabled" if want else "disabled"}}
    if want:
        kwargs["reasoning_effort"] = "medium"  # Controls the thinking depth


def _thinking_requested(thinking: bool, provider: str, mode: str) -> bool:
    """Decide whether thinking should be requested *on*, given the thinking mode."""
    if mode == "off" or not thinking:
        return False
    if mode == "on":
        return True
    # "auto": only providers known to accept reasoning params.
    return provider in config.LLM_THINKING_PROVIDERS


def llm_chat(
    client: OpenAI,
    system: str,
    user: str,
    max_tokens: int,
    tools: list[dict] | None = None,
    tool_choice: Any = "auto",
    thinking: bool = True,
    max_retries: int = 3,
    model: str | None = None,
    provider: str | None = None,
    thinking_mode: str | None = None,
):
    """Vendor-agnostic wrapper around client.chat.completions.create with retry.

    Works with any OpenAI-compatible vendor; the model and provider default to
    config.LLM_MODEL / config.LLM_PROVIDER but can be overridden per call.
    Prefer LLMVendor.chat() in pipeline stages — it binds the right client,
    model, provider, and thinking mode together so callers can't mismatch them.

    Args:
        tools:        Pass a list to enable function calling; omit or None to skip.
        tool_choice:  Only used when tools is provided. Defaults to "auto".
        thinking:     True requests chain-of-thought; whether it's actually sent
                      depends on the provider and the thinking mode.
        max_retries:  When tools are provided and the model returns no tool call,
                      retry up to this many times before raising.
        model:        Override the model name (default config.LLM_MODEL).
        provider:     Override the vendor key used to shape reasoning params
                      (default config.LLM_PROVIDER).
        thinking_mode: "auto"/"on"/"off" (default config.LLM_THINKING).
    """
    model = model or config.LLM_MODEL
    provider = (provider or config.LLM_PROVIDER).strip().lower()
    thinking_mode = (thinking_mode or config.LLM_THINKING).strip().lower()

    kwargs: dict[str, Any] = dict(
        model=model,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    if tools is not None:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = tool_choice
    want_thinking = _thinking_requested(thinking, provider, thinking_mode)
    # Always call this for deepseek, even when thinking is unwanted — see _apply_thinking's
    # docstring on why omitting the "disabled" flag is not equivalent to sending it.
    if provider == "deepseek" or want_thinking:
        _apply_thinking(kwargs, provider, want_thinking)

    for attempt in range(1, max_retries + 1):
        response = client.chat.completions.create(**kwargs)
        if tools is None:
            return response
        tool_calls = response.choices[0].message.tool_calls
        if tool_calls:
            return response
        logger.warning(
            "Model returned no tool call (attempt %d/%d). Content: %s",
            attempt, max_retries,
            (response.choices[0].message.content or "")[:200],
        )
        if attempt < max_retries:
            time.sleep(2 ** attempt)

    raise ValueError(
        f"Model did not return a tool call after {max_retries} attempts. "
        f"Last content: {(response.choices[0].message.content or '')[:300]}"
    )


# Backward-compatible alias: existing stages import `deepseek_chat`.
deepseek_chat = llm_chat


def get_tool_call(response):
    """Extract the first tool call from a response, raising clearly if absent."""
    tool_calls = response.choices[0].message.tool_calls
    if not tool_calls:
        content = (response.choices[0].message.content or "")[:300]
        raise ValueError(f"Model returned no tool call. Content: {content}")
    return tool_calls[0]


@dataclass
class LLMVendor:
    """One OpenAI-compatible LLM target: client + model + provider + reasoning.

    Bundling these together means a pipeline stage never has to guess which
    model a bare client points at, or which reasoning params the vendor accepts
    — everything needed for a call travels with the object. Each stage gets its
    own LLMVendor (see PipelineClients), so stages can run on different vendors.
    """
    provider: str
    model: str
    base_url: str
    api_key: str = field(default="", repr=False)
    thinking: str = "auto"  # auto / on / off
    #: Output ceiling and request timeout; 0 means "whatever the call site asks for".
    max_tokens: int = 0
    timeout: float = 0.0
    _client: OpenAI | None = field(default=None, init=False, repr=False)

    @property
    def client(self) -> OpenAI:
        """Lazily construct (and reuse) the underlying OpenAI-compatible client."""
        if self._client is None:
            self._client = build_llm_client(api_key=self.api_key, base_url=self.base_url,
                                            timeout=self.timeout)
        return self._client

    @classmethod
    def default(cls) -> "LLMVendor":
        """The global default vendor (config.LLM_*)."""
        return cls(
            provider=config.LLM_PROVIDER,
            model=config.LLM_MODEL,
            base_url=config.LLM_BASE_URL,
            api_key=config.LLM_API_KEY,
            thinking=config.LLM_THINKING,
            max_tokens=int(_num(config.LLM_MAX_TOKENS)),
            timeout=_num(config.LLM_TIMEOUT),
        )

    @classmethod
    def for_stage(cls, stage: str) -> "LLMVendor":
        """Resolve the vendor for a named stage (LLM_<STAGE>_* with global fallback)."""
        s = config.llm_stage_settings(stage)
        return cls(
            provider=s["provider"],
            model=s["model"],
            base_url=s["base_url"],
            api_key=s["api_key"],
            thinking=s["thinking"],
            max_tokens=int(_num(s["max_tokens"])),
            timeout=_num(s["timeout"]),
        )

    def chat(
        self,
        system: str,
        user: str,
        max_tokens: int,
        tools: list[dict] | None = None,
        tool_choice: Any = "auto",
        thinking: bool = True,
        max_retries: int = 3,
    ):
        """Run a chat completion on this vendor. See llm_chat for arg semantics.

        A configured ``max_tokens`` wins over the stage's own value: the stage picks a budget
        for the answer it wants, but only the routing layer knows the model spends part of
        that budget reasoning first.
        """
        return llm_chat(
            self.client,
            system=system,
            user=user,
            max_tokens=self.max_tokens or max_tokens,
            tools=tools,
            tool_choice=tool_choice,
            thinking=thinking,
            max_retries=max_retries,
            model=self.model,
            provider=self.provider,
            thinking_mode=self.thinking,
        )

    def describe(self) -> str:
        """Human-readable one-liner for logging which vendor a stage uses."""
        return f"{self.provider}:{self.model} @ {self.base_url}"


@dataclass
class PipelineClients:
    """Holds all initialized API clients for one pipeline run.

    Stage assignment (default):
      vendors — one LLMVendor per LLM stage (3, 6, 7, 8, 9); each can target a
                different OpenAI-compatible vendor via config.LLM_<STAGE>_*.
      tavily  — Stage 4                (arXiv search)
      claude  — available for override if needed
    """
    claude: anthropic.Anthropic
    tavily: TavilyClient
    vendors: dict[str, LLMVendor]  # keyed by stage name; "default" is the fallback

    def vendor(self, stage: str) -> LLMVendor:
        """Return the LLMVendor for a stage, falling back to the default vendor."""
        return self.vendors.get(stage) or self.vendors["default"]

    @property
    def llm(self) -> OpenAI:
        """Backward-compatible default OpenAI client."""
        return self.vendors["default"].client

    @property
    def deepseek(self) -> OpenAI:
        """Backward-compatible alias for the default LLM client."""
        return self.llm

    @classmethod
    def build(
        cls,
        anthropic_key: str | None = None,
        tavily_key: str | None = None,
        llm_key: str | None = None,
        llm_base_url: str | None = None,
        deepseek_key: str | None = None,  # legacy alias for llm_key
    ) -> "PipelineClients":
        """Construct clients from config (apply any CLI overrides via
        config.apply_llm_overrides first). Legacy global key/base-url overrides
        passed here are folded into config for backward compatibility."""
        config.apply_llm_overrides(
            api_key=llm_key or deepseek_key,
            base_url=llm_base_url,
        )
        vendors = {"default": LLMVendor.default()}
        for stage in config.LLM_STAGES:
            vendors[stage] = LLMVendor.for_stage(stage)
        return cls(
            claude=anthropic.Anthropic(
                api_key=anthropic_key or config.ANTHROPIC_API_KEY
            ),
            tavily=TavilyClient(api_key=tavily_key or config.TAVILY_API_KEY),
            vendors=vendors,
        )
