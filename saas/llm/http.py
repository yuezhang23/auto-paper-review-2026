"""The gateway's one HTTP surface — read-only introspection for the frontend's vendor picker
and usage page. Switching a user's own vendor stays in ``saas/usage_ui/router.py``'s
``PATCH /api/me/vendor`` (it's a user-preference endpoint, not a gateway one); this router only
answers "what's configured."""
from __future__ import annotations

from fastapi import APIRouter, Depends

from saas.auth.deps import get_current_user
from saas.db.models import User
from saas.llm import registry

router = APIRouter(prefix="/api/llm", tags=["llm"])


@router.get("/models")
def models(_user: User = Depends(get_current_user)) -> dict:
    return registry.describe()
