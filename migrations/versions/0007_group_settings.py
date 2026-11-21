"""group settings: group_sessions.max_turns / reply_max_messages

Revision ID: 0007_group_settings
Revises: 0006_skills_reminders
Create Date: 2026-11-21

P1-2：给群会话加每群轮数与每位发言人条数上限。纯加性变更：
旧群默认 3 轮、每人 1 条，不破坏既有数据。
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0007_group_settings"
down_revision: str | None = "0006_skills_reminders"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "group_sessions",
        sa.Column("max_turns", sa.Integer(), nullable=False, server_default="3"),
    )
    op.add_column(
        "group_sessions",
        sa.Column(
            "reply_max_messages", sa.Integer(), nullable=False, server_default="1"
        ),
    )


def downgrade() -> None:
    op.drop_column("group_sessions", "reply_max_messages")
    op.drop_column("group_sessions", "max_turns")
