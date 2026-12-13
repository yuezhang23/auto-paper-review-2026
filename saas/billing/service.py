"""Stripe test-mode integration: Checkout for the premium subscription, and the webhook that
flips ``Subscription.tier`` when it completes. Real Stripe SDK calls against sandbox keys —
no real money moves, but the flow and the code are production-shaped, per the decision made
with the user before building this (no mocked tier flag).
"""
from __future__ import annotations

import datetime as dt
import logging

import stripe
from sqlalchemy.orm import Session

from saas import settings
from saas.db.models import Subscription, User

logger = logging.getLogger(__name__)

stripe.api_key = settings.STRIPE_SECRET_KEY


def _require_configured() -> None:
    if not settings.STRIPE_SECRET_KEY:
        raise RuntimeError(
            "STRIPE_SECRET_KEY is not set — billing needs Stripe test-mode credentials in .env "
            "(sk_test_..., a webhook secret, and a recurring Price id for the premium plan)."
        )


def create_checkout_session(db: Session, user: User) -> str:
    """Creates (or reuses) a Stripe customer for this user, then a Checkout Session for the
    premium subscription. Returns the URL the frontend redirects the browser to."""
    _require_configured()
    sub = user.subscription
    if sub is None:
        sub = Subscription(user_id=user.id, tier="free", status="inactive")
        db.add(sub)
        db.flush()

    if not sub.stripe_customer_id:
        customer = stripe.Customer.create(email=user.email, metadata={"user_id": user.id})
        sub.stripe_customer_id = customer.id
        db.commit()

    session = stripe.checkout.Session.create(
        customer=sub.stripe_customer_id,
        mode="subscription",
        line_items=[{"price": settings.STRIPE_PRICE_ID_PREMIUM, "quantity": 1}],
        success_url=settings.BILLING_SUCCESS_URL,
        cancel_url=settings.BILLING_CANCEL_URL,
        metadata={"user_id": user.id},
    )
    return session.url


def handle_webhook_event(db: Session, payload: bytes, sig_header: str) -> None:
    """Verifies the Stripe signature, then applies the subset of events the ``subscriptions``
    table cares about. Unknown event types are ignored, not errors — Stripe sends many more
    event types than this product reads."""
    _require_configured()
    event = stripe.Webhook.construct_event(payload, sig_header, settings.STRIPE_WEBHOOK_SECRET)
    obj = event["data"]["object"]
    event_type = event["type"]

    if event_type == "checkout.session.completed":
        user_id = (obj.get("metadata") or {}).get("user_id")
        _apply_subscription_change(
            db, user_id=user_id, customer_id=obj.get("customer"),
            subscription_id=obj.get("subscription"), tier="premium", status="active",
        )
    elif event_type in ("customer.subscription.updated", "customer.subscription.created"):
        sub_row = db.query(Subscription).filter(
            Subscription.stripe_customer_id == obj.get("customer")
        ).first()
        if sub_row is not None:
            sub_row.status = "active" if obj.get("status") == "active" else obj.get("status")
            sub_row.stripe_subscription_id = obj.get("id")
            period_end = obj.get("current_period_end")
            if period_end:
                sub_row.current_period_end = dt.datetime.fromtimestamp(period_end, tz=dt.timezone.utc)
            db.commit()
    elif event_type == "customer.subscription.deleted":
        sub_row = db.query(Subscription).filter(
            Subscription.stripe_customer_id == obj.get("customer")
        ).first()
        if sub_row is not None:
            sub_row.tier = "free"
            sub_row.status = "cancelled"
            db.commit()
    else:
        logger.debug("[billing] ignoring unhandled Stripe event type %r", event_type)


def _apply_subscription_change(
    db: Session, *, user_id: str | None, customer_id: str | None,
    subscription_id: str | None, tier: str, status: str,
) -> None:
    if not user_id:
        logger.warning("[billing] checkout.session.completed with no user_id metadata")
        return
    sub_row = db.query(Subscription).filter(Subscription.user_id == user_id).first()
    if sub_row is None:
        sub_row = Subscription(user_id=user_id)
        db.add(sub_row)
    sub_row.tier = tier
    sub_row.status = status
    sub_row.stripe_customer_id = customer_id or sub_row.stripe_customer_id
    sub_row.stripe_subscription_id = subscription_id
    db.commit()


def subscription_status(user: User) -> dict:
    sub = user.subscription
    if sub is None:
        return {"tier": "free", "status": "inactive"}
    return {
        "tier": sub.tier,
        "status": sub.status,
        "current_period_end": sub.current_period_end.isoformat() if sub.current_period_end else None,
    }
