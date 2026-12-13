"""Engine + session factory. One engine per process, created lazily so importing this module
never opens a connection (useful for tooling that only wants the models)."""
from __future__ import annotations

from collections.abc import Generator
from functools import lru_cache

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from saas import settings


@lru_cache(maxsize=1)
def get_engine():
    return create_engine(settings.DATABASE_URL, pool_pre_ping=True)


@lru_cache(maxsize=1)
def _session_factory() -> sessionmaker:
    return sessionmaker(bind=get_engine(), autoflush=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency: one session per request, closed when the request ends."""
    db = _session_factory()()
    try:
        yield db
    finally:
        db.close()


def session_scope() -> Session:
    """A session for non-request code (arq jobs, scripts). Caller closes it."""
    return _session_factory()()
