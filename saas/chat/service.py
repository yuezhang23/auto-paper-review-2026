"""Persists chat turns and calls the agent. Kept separate from ``agent.py`` so the SDK
plumbing and the DB plumbing can each be read (and tested) without the other.
"""
from __future__ import annotations

import logging
import time

import anyio
from sqlalchemy.orm import Session

from saas import usage
from saas.chat.agent import run_turn
from saas.db.models import ChatMessage, ChatSession, User

logger = logging.getLogger(__name__)


def get_or_create_session(db: Session, user: User, session_id: str | None, paper_id: str | None) -> ChatSession:
    if session_id:
        session = db.get(ChatSession, session_id)
        if session is not None and session.user_id == user.id:
            return session
    session = ChatSession(user_id=user.id, paper_id=paper_id)
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def history_for(db: Session, session: ChatSession) -> list[dict]:
    rows = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session.id)
        .order_by(ChatMessage.created_at.asc())
        .all()
    )
    return [{"role": r.role, "content": r.content} for r in rows]


async def send_message(
    db: Session, user: User, session: ChatSession, message: str, *, images: list[str] | None = None,
) -> dict:
    history = history_for(db, session)
    db.add(ChatMessage(session_id=session.id, role="user", content=message))
    db.commit()

    vision_model = None
    if images:
        # A capability switch, not a vendor failover: the text agent (Claude Agent SDK)
        # cannot see an image passed through its string prompt, so this is a direct gateway
        # call to a vision-capable model *before* the text turn, and its description is
        # folded into the prompt the agent actually sees — one user turn, two models.
        vision_model, message = await _describe_images_into_message(user, images, message, session.paper_id)

    result = await run_turn(user, message, history, session.paper_id)
    result["vision_model"] = vision_model

    db.add(ChatMessage(
        session_id=session.id, role="assistant", content=result["reply"],
        tool_calls=result["tools_used"] or None, tools_offered=result["tools_offered"],
    ))
    db.commit()
    return result


async def _describe_images_into_message(
    user: User, images: list[str], message: str, paper_id: str | None = None,
) -> tuple[str | None, str]:
    from saas.llm.gateway import describe_image

    def _run() -> dict:
        # Only the first image: one vision call per turn keeps latency and cost bounded: a
        # user asking about several images in one turn is rare enough not to design for yet.
        return describe_image(images[0], message or "Describe this image.")

    try:
        start = time.monotonic()
        described = await anyio.to_thread.run_sync(_run)
        latency_ms = int((time.monotonic() - start) * 1000)
    except Exception:
        logger.exception("vision model call failed; continuing text-only")
        return None, message

    usage.log_usage_event(
        feature="chat", stage="vision", vendor="auto", model=described["model"],
        tokens_in=len(message) // 4, tokens_out=len(described["text"]) // 4,
        latency_ms=latency_ms, user_id=user.id, paper_id=paper_id,
    )
    annotated = f'[image attached — {described["model"]} sees: "{described["text"]}"]\n{message}'
    return described["model"], annotated
