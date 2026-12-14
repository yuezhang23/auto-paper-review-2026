"""The actual routing: a LiteLLM ``Router`` wearing the one face every paperlib call site
already expects (``client.chat.completions.create(**kwargs)``), plus the one new capability
this gateway exists for — switching to a vision-capable model when the caller actually has
image content, which no text-only vendor preset here could ever do.

Two groups, two very different reasons to exist:

- ``text-default`` is **auto-failover**: every deployment in the group answers the same
  question, so when one vendor errors, rate-limits or times out, the Router's own cooldown
  book-keeping tries the next one in the group on the *next* call — this is "model-agnostic
  and auto-switching" for plain completions. :func:`model_group_for` is the only new decision
  a caller makes: pin a vendor (unchanged behavior, reuses the existing
  ``paperlib.clients`` presets outside this module entirely) or say ``"auto"`` and let this
  gateway choose.
- ``vision-default`` is **capability-switching**: a user attaches an image in chat, so the
  turn needs a model that can see it — a decision based on the *content* of one request, not
  on vendor health, so it is its own group rather than a fallback inside ``text-default``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import litellm
from litellm import Router

from saas.llm import registry

logger = logging.getLogger(__name__)

# One vendor's unrecognized kwarg (e.g. a reasoning/thinking param another vendor's preset
# adds) is dropped silently rather than turned into a 400 — the same "fails open" posture
# paperlib.clients already takes with thinking-mode params per provider.
litellm.drop_params = True

_router: Router | None = None


def _get_router() -> Router:
    global _router
    if _router is None:
        _router = Router(
            model_list=registry.model_list(),
            num_retries=2,
            # One failure is enough to try the next deployment in the group on the next
            # call; a short cooldown rather than a permanent blacklist, since a vendor's
            # rate limit or blip is usually transient.
            allowed_fails=1,
            cooldown_time=30,
        )
    return _router


def reset_router() -> None:
    """Test/ops hook: drop the cached Router so the next call rebuilds it from the current
    registry (e.g. after an API key changes in .env during local dev)."""
    global _router
    _router = None


class _Completions:
    def __init__(self, model_name: str):
        self._model_name = model_name

    def create(self, **kwargs: Any):
        # ``model`` in kwargs is whatever paperlib.clients.LLMVendor.chat filled in
        # (vendor.model, here a placeholder like "text-default") — the group, not a call
        # site, decides the real model, so it's discarded rather than forwarded.
        kwargs.pop("model", None)
        return _get_router().completion(model=self._model_name, **kwargs)


class _Chat:
    def __init__(self, model_name: str):
        self.completions = _Completions(model_name)


@dataclass
class LiteLLMChatClient:
    """Duck-types the one slice of the OpenAI SDK client that
    ``paperlib.clients.LLMVendor.chat`` → ``llm_chat`` actually calls
    (``self.client.chat.completions.create(**kwargs)``), backed by a LiteLLM Router model
    group instead of a single vendor's raw endpoint. Assigning an instance of this to an
    ``LLMVendor``'s private ``_client`` field (see ``saas/vendor.py``) makes every existing
    call site's auto-fallback-free single-vendor call into a multi-vendor one, with zero
    changes to paperlib, saas.review.pipeline or novelty_rag.
    """
    model_name: str
    chat: _Chat = field(init=False)

    def __post_init__(self) -> None:
        self.chat = _Chat(self.model_name)


def model_group_for(vendor_name: str) -> str | None:
    """``"auto"`` → the failover group name; anything else → ``None``, meaning "don't use this
    gateway, build the usual single-vendor ``LLMVendor`` instead" (``saas/vendor.py`` reads
    this return value to decide)."""
    return registry.TEXT_GROUP if vendor_name == "auto" else None


def describe_image(image_data_url: str, question: str) -> dict:
    """One vision-model call: ``image_data_url`` is a ``data:image/...;base64,...`` URL (what
    a browser's ``FileReader.readAsDataURL`` produces, and what every vision-capable provider
    litellm fronts accepts as an ``image_url`` content block — litellm translates it to each
    provider's native image format). Returns ``{"text", "model"}``; raises on total failure
    (every deployment in the vision group exhausted) — the caller decides how to degrade.
    """
    response = _get_router().completion(
        model=registry.VISION_GROUP,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": question or "Describe this image."},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ],
        }],
        max_tokens=1024,
    )
    return {
        "text": response.choices[0].message.content or "",
        "model": response.model,
    }
