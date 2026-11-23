"""P2-2 导入脚本：CSV 校验、来源字段与幂等重导。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from sqlalchemy import delete, func, select

from app.db.models import AdmissionRecord

ROOT = Path(__file__).resolve().parent.parent


def _load_import_module():
    spec = importlib.util.spec_from_file_location(
        "import_admissions", ROOT / "scripts" / "import_admissions.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


imp = _load_import_module()
TEST_SOURCE = "测试-导入样例"


def test_load_default_sample() -> None:
    rows = imp.load_rows(imp.DEFAULT_CSV, imp.DEFAULT_SOURCE)
    assert len(rows) == 16
    assert {row["source"] for row in rows} == {imp.DEFAULT_SOURCE}
    assert all(row["source_ref"] for row in rows)
    # 至少一条无位次，覆盖“待核”边界
    assert any(row["min_rank"] is None for row in rows)


def test_parse_row_rejects_missing_field() -> None:
    with pytest.raises(ValueError, match="province"):
        imp.parse_row({"year": "2027", "batch": "本科批", "school": "A",
                       "major": "B", "min_score": "500"}, 2, "构造样例")


def test_parse_row_rejects_out_of_range() -> None:
    base = {"province": "广东", "batch": "本科批", "school": "A",
            "major": "B", "subject": "物理", "min_score": "500"}
    with pytest.raises(ValueError, match="year"):
        imp.parse_row({**base, "year": "1999"}, 2, "构造样例")
    with pytest.raises(ValueError, match="min_score"):
        imp.parse_row({**base, "year": "2027", "min_score": "751"}, 2, "构造样例")
    with pytest.raises(ValueError, match="min_rank"):
        imp.parse_row({**base, "year": "2027", "min_rank": "0"}, 2, "构造样例")


async def _clean(factory) -> None:
    async with factory() as db:
        await db.execute(delete(AdmissionRecord).where(AdmissionRecord.source == TEST_SOURCE))
        await db.commit()


async def test_import_is_idempotent(real_session_factory) -> None:
    factory = real_session_factory
    await _clean(factory)
    rows = imp.load_rows(imp.DEFAULT_CSV, TEST_SOURCE)
    for row in rows:
        row["source"] = TEST_SOURCE
    try:
        deleted_first, imported_first = await imp.import_rows(
            rows, TEST_SOURCE, session_factory=factory
        )
        assert (deleted_first, imported_first) == (0, 16)

        deleted_second, imported_second = await imp.import_rows(
            rows, TEST_SOURCE, session_factory=factory
        )
        assert (deleted_second, imported_second) == (16, 16)

        async with factory() as db:
            total = (
                await db.execute(
                    select(func.count())
                    .select_from(AdmissionRecord)
                    .where(AdmissionRecord.source == TEST_SOURCE)
                )
            ).scalar_one()
        assert total == 16
    finally:
        await _clean(factory)
