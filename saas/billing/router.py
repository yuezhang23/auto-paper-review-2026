from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from saas.auth.deps import get_current_user
from saas.billing import service
from saas.db.models import User
from saas.db.session import get_db

router = APIRouter(prefix="/api/billing", tags=["billing"])


class CheckoutOut(BaseModel):
    checkout_url: str


@router.post("/checkout-session", response_model=CheckoutOut)
def checkout_session(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> CheckoutOut:
    try:
        url = service.create_checkout_session(db, user)
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    return CheckoutOut(checkout_url=url)


@router.get("/status")
def status_(user: User = Depends(get_current_user)) -> dict:
    return service.subscription_status(user)


@router.post("/webhook", include_in_schema=False)
async def webhook(request: Request, db: Session = Depends(get_db)) -> dict:
    payload = await request.body()
    sig_header = request.headers.get("stripe-signature", "")
    try:
        service.handle_webhook_event(db, payload, sig_header)
    except Exception as exc:  # noqa: BLE001 — Stripe needs a clear 4xx, not a stack trace
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"webhook error: {exc}") from exc
    return {"received": True}
