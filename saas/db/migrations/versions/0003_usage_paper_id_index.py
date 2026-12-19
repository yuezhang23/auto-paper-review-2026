"""index usage_events.paper_id for per-paper usage tracking

Revision ID: 0003_usage_paper_id_index
Revises: 0002_chat_vendor
Create Date: 2026-12-18
"""
from __future__ import annotations

from alembic import op

revision = "0003_usage_paper_id_index"
down_revision = "0002_chat_vendor"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index("ix_usage_events_paper_id", "usage_events", ["paper_id"])


def downgrade() -> None:
    op.drop_index("ix_usage_events_paper_id", table_name="usage_events")
