"""admission_records: add admission_count

Revision ID: 0012_admission_count
Revises: 0011_session_memory_scope
Create Date: 2026-11-23

山东 2025 年投档表含分专业计划数，2026 年官方不再公布该列；
统一落到 admission_count 字段，允许为空，并在导入时标注来源口径。
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0012_admission_count"
down_revision: str | None = "0011_session_memory_scope"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("admission_records", sa.Column("admission_count", sa.Integer(), nullable=True))
    op.create_check_constraint(
        "ck_admission_records_admission_count",
        "admission_records",
        "admission_count IS NULL OR admission_count >= 0",
    )


def downgrade() -> None:
    op.drop_constraint(
        "ck_admission_records_admission_count", "admission_records", type_="check"
    )
    op.drop_column("admission_records", "admission_count")
