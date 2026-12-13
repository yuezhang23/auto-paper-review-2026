"""Chatbot tools for billing. ``start_checkout`` can only return a URL for the browser to
redirect to — Stripe Checkout cannot be completed purely inside a chat turn."""
from __future__ import annotations

import anyio

from saas.billing import service
from saas.db.models import User
from saas.db.session import session_scope
from saas.toolrag.registry import ToolSpec, register


async def _handle_start_checkout(user: User, _payload: dict) -> dict:
    def _run() -> dict:
        db = session_scope()
        try:
            fresh = db.get(type(user), user.id)
            try:
                url = service.create_checkout_session(db, fresh)
            except RuntimeError as exc:
                return {"error": str(exc)}
            return {"checkout_url": url}
        finally:
            db.close()

    return await anyio.to_thread.run_sync(_run)


async def _handle_check_subscription(user: User, _payload: dict) -> dict:
    def _run() -> dict:
        db = session_scope()
        try:
            fresh = db.get(type(user), user.id)
            return service.subscription_status(fresh)
        finally:
            db.close()

    return await anyio.to_thread.run_sync(_run)


register(ToolSpec(
    name="start_checkout",
    description="Start a Stripe Checkout session for the premium subscription; returns a URL for the user's browser.",
    input_schema={"type": "object", "properties": {}},
    handler=_handle_start_checkout,
))

register(ToolSpec(
    name="check_subscription_status",
    description="Report the user's current subscription tier and status.",
    input_schema={"type": "object", "properties": {}},
    handler=_handle_check_subscription,
))
