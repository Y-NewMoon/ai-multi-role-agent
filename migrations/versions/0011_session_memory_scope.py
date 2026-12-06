"""session memory scope: per-session vs per-agent memory namespace

Revision ID: 0011_session_memory_scope
Revises: 0010_admission_records
Create Date: 2026-11-23

R3：会话可声明记忆范围。`agent` = 旧行为（同角色跨会话共享），
`session` = 每个会话独立命名空间。迁移时把已有会话回填为 `session`，
让现存演示对话立即获得隔离（历史 agent 级记忆不删除，只是不再被这些会话读取）。
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0011_session_memory_scope"
down_revision: str | None = "0010_admission_records"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "sessions",
        sa.Column(
            "memory_scope",
            sa.String(length=20),
            nullable=False,
            server_default="agent",
        ),
    )
    op.execute("UPDATE sessions SET memory_scope = 'session'")


def downgrade() -> None:
    op.drop_column("sessions", "memory_scope")
