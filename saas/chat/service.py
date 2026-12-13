"""Persists chat turns and calls the agent. Kept separate from ``agent.py`` so the SDK
plumbing and the DB plumbing can each be read (and tested) without the other.
"""
from __future__ import annotations

from sqlalchemy.orm import Session

from saas.chat.agent import run_turn
from saas.db.models import ChatMessage, ChatSession, User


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


async def send_message(db: Session, user: User, session: ChatSession, message: str) -> dict:
    history = history_for(db, session)
    db.add(ChatMessage(session_id=session.id, role="user", content=message))
    db.commit()

    result = await run_turn(user, message, history)

    db.add(ChatMessage(
        session_id=session.id, role="assistant", content=result["reply"],
        tool_calls=result["tools_used"] or None, tools_offered=result["tools_offered"],
    ))
    db.commit()
    return result
