"""admission records: generic province/year/batch/school/major/subject table

Revision ID: 0010_admission_records
Revises: 0009_agent_metadata
Create Date: 2026-11-23

P2-2：结构化招生记录（先导入构造样例，后续可接真实数据）。纯新增表，
不改动任何既有表；downgrade 直接删表。
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0010_admission_records"
down_revision: str | None = "0009_agent_metadata"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "admission_records",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("province", sa.String(length=32), nullable=False),
        sa.Column("year", sa.Integer(), nullable=False),
        sa.Column("batch", sa.String(length=32), nullable=False),
        sa.Column("school", sa.String(length=128), nullable=False),
        sa.Column("major", sa.String(length=128), nullable=False),
        sa.Column(
            "subject", sa.String(length=32), nullable=False, server_default=""
        ),
        sa.Column("min_score", sa.Integer(), nullable=False),
        sa.Column("min_rank", sa.Integer(), nullable=True),
        sa.Column("source", sa.String(length=64), nullable=False),
        sa.Column("source_ref", sa.String(length=255), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "year >= 2000 AND year <= 2100", name="ck_admission_records_year"
        ),
        sa.CheckConstraint(
            "min_score >= 0 AND min_score <= 750",
            name="ck_admission_records_min_score",
        ),
        sa.CheckConstraint(
            "min_rank IS NULL OR min_rank >= 1",
            name="ck_admission_records_min_rank",
        ),
    )
    op.create_index(
        "ix_admission_records_filter",
        "admission_records",
        ["province", "year", "batch", "subject"],
    )
    op.create_index(
        "ix_admission_records_school_major",
        "admission_records",
        ["school", "major"],
    )


def downgrade() -> None:
    op.drop_index("ix_admission_records_school_major", table_name="admission_records")
    op.drop_index("ix_admission_records_filter", table_name="admission_records")
    op.drop_table("admission_records")
