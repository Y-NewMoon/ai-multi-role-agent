"""agent metadata: domain / province / year / data_version

Revision ID: 0009_agent_metadata
Revises: 0008_group_defaults
Create Date: 2026-11-23

P1-5：专家卡展示“适用方向/省/年/资料版本”。四个字段全部可空，
旧角色与旧客户端不传即为空，不改变任何既有行为；downgrade 直接删列。
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0009_agent_metadata"
down_revision: str | None = "0008_group_defaults"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("agents", sa.Column("domain", sa.String(length=50), nullable=True))
    op.add_column("agents", sa.Column("province", sa.String(length=50), nullable=True))
    op.add_column("agents", sa.Column("year", sa.Integer(), nullable=True))
    op.add_column("agents", sa.Column("data_version", sa.String(length=50), nullable=True))


def downgrade() -> None:
    op.drop_column("agents", "data_version")
    op.drop_column("agents", "year")
    op.drop_column("agents", "province")
    op.drop_column("agents", "domain")
