"""decouple chat vendor from the generation (review/novelty/presubmission) vendor

Revision ID: 0002_chat_vendor
Revises: 0001_init
Create Date: 2026-12-13
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0002_chat_vendor"
down_revision = "0001_init"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column("preferred_chat_vendor", sa.String(32), nullable=False, server_default="deepseek"),
    )


def downgrade() -> None:
    op.drop_column("users", "preferred_chat_vendor")
