"""group settings defaults: restore legacy 10 turns / 3 messages

Revision ID: 0008_group_defaults
Revises: 0007_group_settings
Create Date: 2026-11-21

P1-2 验收要求“老群行为不变”：0007 曾把默认值设为 3/1，会改变既有群的发言上限。
本迁移把列默认值改回旧行为（10 轮 / 每位最多 3 条）；消费者预设会诊仍显式传 3/1。
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0008_group_defaults"
down_revision: str | None = "0007_group_settings"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.alter_column(
        "group_sessions",
        "max_turns",
        existing_type=sa.Integer(),
        existing_nullable=False,
        server_default="10",
    )
    op.alter_column(
        "group_sessions",
        "reply_max_messages",
        existing_type=sa.Integer(),
        existing_nullable=False,
        server_default="3",
    )


def downgrade() -> None:
    op.alter_column(
        "group_sessions",
        "max_turns",
        existing_type=sa.Integer(),
        existing_nullable=False,
        server_default="3",
    )
    op.alter_column(
        "group_sessions",
        "reply_max_messages",
        existing_type=sa.Integer(),
        existing_nullable=False,
        server_default="1",
    )
