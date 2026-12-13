"""Password hashing and JWT issue/verify. Minimal on purpose — email+password, no OAuth."""
from __future__ import annotations

import datetime as dt

import bcrypt
import jwt
from sqlalchemy.orm import Session

from saas import settings
from saas.db.models import Subscription, User


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def issue_token(user_id: str) -> str:
    now = dt.datetime.now(dt.timezone.utc)
    payload = {
        "sub": user_id,
        "iat": now,
        "exp": now + dt.timedelta(minutes=settings.JWT_EXPIRE_MINUTES),
    }
    return jwt.encode(payload, settings.JWT_SECRET, algorithm=settings.JWT_ALGORITHM)


def decode_token(token: str) -> str | None:
    """Returns the user id, or None for an invalid/expired token — never raises."""
    try:
        payload = jwt.decode(token, settings.JWT_SECRET, algorithms=[settings.JWT_ALGORITHM])
        return payload.get("sub")
    except jwt.PyJWTError:
        return None


def signup(db: Session, email: str, password: str) -> User:
    if db.query(User).filter(User.email == email).first() is not None:
        raise ValueError("an account with this email already exists")
    user = User(email=email, password_hash=hash_password(password))
    db.add(user)
    db.flush()
    db.add(Subscription(user_id=user.id, tier="free", status="active"))
    db.commit()
    db.refresh(user)
    return user


def authenticate(db: Session, email: str, password: str) -> User | None:
    user = db.query(User).filter(User.email == email).first()
    if user is None or not verify_password(password, user.password_hash):
        return None
    return user
