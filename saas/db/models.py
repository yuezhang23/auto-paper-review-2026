"""SQLAlchemy models for the SaaS layer.

Kept in one file — the schema is small (8 tables) and every feature's ``service.py`` only ever
imports the one or two models it owns; nothing here depends on a feature package, which is what
keeps ``saas.db`` a leaf the features import rather than the reverse.
"""
from __future__ import annotations

import datetime as dt
import uuid

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)
    #: Per-user model-switch preference (saas/settings.AVAILABLE_VENDORS), for review,
    #: pre-submission and novelty generation (every call through saas.vendor.vendor_for).
    #: Lives on the user row rather than a separate settings table — it's a per-user
    #: preference, not a global config knob.
    preferred_vendor: Mapped[str] = mapped_column(String(32), default="deepseek")
    #: Separate preference for the chat agent (saas.vendor.agent_sdk_target_for) — kept apart
    #: from preferred_vendor above because the chat path (Claude Agent SDK, native
    #: Anthropic-compatible endpoint) and the generation path (OpenAI-compatible Chat
    #: Completions) are different wire protocols with different vendor sets; one picker used
    #: to drive both, so switching your review vendor silently switched your chat vendor too.
    preferred_chat_vendor: Mapped[str] = mapped_column(String(32), default="deepseek")

    subscription: Mapped["Subscription | None"] = relationship(
        back_populates="user", uselist=False, cascade="all, delete-orphan"
    )


class Subscription(Base):
    __tablename__ = "subscriptions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), unique=True)
    tier: Mapped[str] = mapped_column(String(16), default="free")  # "free" | "premium"
    status: Mapped[str] = mapped_column(String(32), default="inactive")
    stripe_customer_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    stripe_subscription_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    current_period_end: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)

    user: Mapped[User] = relationship(back_populates="subscription")

    @property
    def is_premium(self) -> bool:
        return self.tier == "premium" and self.status == "active"


class Paper(Base):
    __tablename__ = "papers"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    title: Mapped[str | None] = mapped_column(String(512), nullable=True)
    arxiv_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    #: sha256 of the current markdown — the cross-user, cross-row cache key (infra problem #5).
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(32), default="ready")  # ready|processing|error
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class PaperVersion(Base):
    """One markdown snapshot of a paper. v1 is the original upload; later versions are
    partial revisions the chatbot's ``revise_section`` tool produces."""

    __tablename__ = "paper_versions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.id"), index=True)
    version_num: Mapped[int] = mapped_column(Integer)
    content_hash: Mapped[str] = mapped_column(String(64), index=True)
    #: Markdown lives on disk under paperlib's StageCache (keyed by content_hash), not here —
    #: this row is the pointer plus what changed.
    revised_section: Mapped[str | None] = mapped_column(String(128), nullable=True)
    diff_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Review(Base):
    __tablename__ = "reviews"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.id"), index=True)
    version_id: Mapped[str | None] = mapped_column(ForeignKey("paper_versions.id"), nullable=True)
    mode: Mapped[str] = mapped_column(String(16))  # "review" | "presubmission"
    template: Mapped[str] = mapped_column(String(32), default="iclr")
    status: Mapped[str] = mapped_column(String(16), default="queued")  # queued|running|done|error
    job_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    review_md: Mapped[str | None] = mapped_column(Text, nullable=True)
    structured: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    wall_clock_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)
    finished_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class NoveltyCheck(Base):
    __tablename__ = "novelty_checks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.id"), index=True)
    status: Mapped[str] = mapped_column(String(16), default="queued")
    job_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    graph: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)
    finished_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    paper_id: Mapped[str | None] = mapped_column(ForeignKey("papers.id"), nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    session_id: Mapped[str] = mapped_column(ForeignKey("chat_sessions.id"), index=True)
    role: Mapped[str] = mapped_column(String(16))  # user|assistant|tool
    content: Mapped[str] = mapped_column(Text)
    tool_calls: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    #: Which tool schemas the Tool-RAG index actually sent for this turn — lets the usage
    #: dashboard show the token saving directly (infra problem #8 / registry size).
    tools_offered: Mapped[list | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now)


class UsageEvent(Base):
    """One row per LLM call, across every feature — the token-usage dashboard's source."""

    __tablename__ = "usage_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.id"), nullable=True, index=True)
    #: Indexed — the usage dashboard filters and groups by this (per-paper tracking, not just
    #: per-feature totals).
    paper_id: Mapped[str | None] = mapped_column(ForeignKey("papers.id"), nullable=True, index=True)
    feature: Mapped[str] = mapped_column(String(32))  # chat|presubmission|review|novelty|scoring
    stage: Mapped[str] = mapped_column(String(64))
    vendor: Mapped[str] = mapped_column(String(32))
    model: Mapped[str] = mapped_column(String(64))
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    #: Anthropic-rate estimate, same caveat as paperlib/scoring's cost reporting: labelled, not
    #: trusted as ground truth on a non-Anthropic vendor.
    cost_usd_estimate: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)


class ToolEmbedding(Base):
    """One cached embedding per registered tool — the Tool-RAG index's persisted store.

    Re-embedding every tool on every process start would be harmless but wasteful; this table
    is the cache :mod:`saas.toolrag.index` checks before calling the embedding API.
    """

    __tablename__ = "tool_embeddings"

    tool_name: Mapped[str] = mapped_column(String(64), primary_key=True)
    #: Hash of the description embedded, so an edited tool description re-embeds automatically.
    description_hash: Mapped[str] = mapped_column(String(64))
    vector: Mapped[list] = mapped_column(JSON)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)
