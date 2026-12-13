from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from saas.auth.deps import get_current_user
from saas.cache import rate_limit
from saas.chat import service
from saas.db.models import User
from saas.db.session import get_db
from saas.settings import CHAT_RATE_LIMIT, CHAT_RATE_WINDOW_SECONDS

router = APIRouter(prefix="/api/chat", tags=["chat"])


class MessageIn(BaseModel):
    message: str
    session_id: str | None = None
    paper_id: str | None = None
    #: ``data:image/...;base64,...`` URLs — what a browser's FileReader.readAsDataURL
    #: produces. Presence of any entry here is what makes this turn switch to a
    #: vision-capable model for the image-description step (saas/llm/gateway.py).
    images: list[str] | None = None


class MessageOut(BaseModel):
    session_id: str
    reply: str
    tools_offered: list[str]
    tools_used: list[dict]
    vision_model: str | None = None


@router.post("/message", response_model=MessageOut)
async def send(body: MessageIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> MessageOut:
    allowed, retry_after = rate_limit(f"chat:{user.id}", CHAT_RATE_LIMIT, CHAT_RATE_WINDOW_SECONDS)
    if not allowed:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS, "too many chat messages; slow down",
            headers={"Retry-After": str(retry_after)},
        )
    session = service.get_or_create_session(db, user, body.session_id, body.paper_id)
    result = await service.send_message(db, user, session, body.message, images=body.images)
    return MessageOut(session_id=session.id, **result)


@router.get("/history/{session_id}")
def history(session_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> dict:
    from saas.db.models import ChatSession

    session = db.get(ChatSession, session_id)
    if session is None or session.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "chat session not found")
    return {"session_id": session_id, "messages": service.history_for(db, session)}
