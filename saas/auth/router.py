from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session

from saas.auth import service
from saas.auth.deps import get_current_user
from saas.db.models import User
from saas.db.session import get_db

router = APIRouter(prefix="/api/auth", tags=["auth"])


class Credentials(BaseModel):
    email: EmailStr
    password: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserOut(BaseModel):
    id: str
    email: str
    tier: str
    preferred_vendor: str
    preferred_chat_vendor: str


def _user_out(user: User) -> UserOut:
    tier = user.subscription.tier if user.subscription else "free"
    return UserOut(
        id=user.id, email=user.email, tier=tier,
        preferred_vendor=user.preferred_vendor, preferred_chat_vendor=user.preferred_chat_vendor,
    )


@router.post("/signup", response_model=TokenOut)
def signup(body: Credentials, db: Session = Depends(get_db)) -> TokenOut:
    try:
        user = service.signup(db, body.email, body.password)
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return TokenOut(access_token=service.issue_token(user.id))


@router.post("/login", response_model=TokenOut)
def login(body: Credentials, db: Session = Depends(get_db)) -> TokenOut:
    user = service.authenticate(db, body.email, body.password)
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid email or password")
    return TokenOut(access_token=service.issue_token(user.id))


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)) -> UserOut:
    return _user_out(user)
