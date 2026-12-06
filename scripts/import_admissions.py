"""导入招生记录 CSV（P2-2）。

本期默认导入 `demo/admissions/admission_records.sample.csv`（构造样例）。
按来源幂等：先删除同一 `source` 的旧记录，再批量插入；校验失败不写半成品。

用法：
    .\\.venv\\Scripts\\python.exe scripts\\import_admissions.py
    .\\.venv\\Scripts\\python.exe scripts\\import_admissions.py --csv path.csv --source "某省考试院"
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import sys
from pathlib import Path

from sqlalchemy import delete

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from app.config import get_settings  # noqa: E402
from app.db.base import create_engine, create_session_factory  # noqa: E402
from app.db.models import AdmissionRecord  # noqa: E402

DEFAULT_CSV = ROOT / "demo" / "admissions" / "admission_records.sample.csv"
DEFAULT_SOURCE = "构造样例"
REQUIRED_FIELDS = ("province", "batch", "school", "major", "min_score")


def parse_row(row: dict[str, str], line_no: int, default_source: str) -> dict:
    """校验并转换一行；失败抛 ValueError（带行号）。"""
    province = (row.get("province") or "").strip()
    batch = (row.get("batch") or "").strip()
    school = (row.get("school") or "").strip()
    major = (row.get("major") or "").strip()
    subject = (row.get("subject") or "").strip()
    for field in REQUIRED_FIELDS:
        if not (row.get(field) or "").strip():
            raise ValueError(f"第 {line_no} 行缺少必填字段 {field}")

    try:
        year = int((row.get("year") or "").strip())
    except ValueError as exc:
        raise ValueError(f"第 {line_no} 行 year 不是整数") from exc
    if not 2000 <= year <= 2100:
        raise ValueError(f"第 {line_no} 行 year 超出 2000–2100")

    try:
        min_score = int((row.get("min_score") or "").strip())
    except ValueError as exc:
        raise ValueError(f"第 {line_no} 行 min_score 不是整数") from exc
    if not 0 <= min_score <= 750:
        raise ValueError(f"第 {line_no} 行 min_score 超出 0–750")

    raw_rank = (row.get("min_rank") or "").strip()
    min_rank: int | None = None
    if raw_rank:
        try:
            min_rank = int(raw_rank)
        except ValueError as exc:
            raise ValueError(f"第 {line_no} 行 min_rank 不是整数") from exc
        if min_rank < 1:
            raise ValueError(f"第 {line_no} 行 min_rank 必须 ≥1")

    raw_count = (row.get("admission_count") or "").strip()
    admission_count: int | None = None
    if raw_count:
        try:
            admission_count = int(raw_count)
        except ValueError as exc:
            raise ValueError(f"第 {line_no} 行 admission_count 不是整数") from exc
        if admission_count < 0:
            raise ValueError(f"第 {line_no} 行 admission_count 不能为负")

    return {
        "province": province,
        "year": year,
        "batch": batch,
        "school": school,
        "major": major,
        "subject": subject,
        "min_score": min_score,
        "min_rank": min_rank,
        "admission_count": admission_count,
        "source": (row.get("source") or "").strip() or default_source,
        "source_ref": (row.get("source_ref") or "").strip() or None,
    }


def load_rows(csv_path: Path, default_source: str) -> list[dict]:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV 不存在：{csv_path}")
    rows: list[dict] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for line_no, raw in enumerate(reader, start=2):
            rows.append(parse_row(raw, line_no, default_source))
    if not rows:
        raise ValueError("CSV 没有数据行")
    return rows


async def import_rows(
    rows: list[dict], replace_source: str, *, session_factory=None
) -> tuple[int, int]:  # noqa: ANN001
    """按来源重导；测试可注入 session_factory，默认用 .env 的主库。"""
    if session_factory is None:
        settings = get_settings()
        engine = create_engine(settings.sqlalchemy_url)
        try:
            return await _import_with_factory(
                rows, replace_source, create_session_factory(engine)
            )
        finally:
            await engine.dispose()
    return await _import_with_factory(rows, replace_source, session_factory)


async def _import_with_factory(rows, replace_source, session_factory) -> tuple[int, int]:  # noqa: ANN001
    async with session_factory() as db:
        result = await db.execute(
            delete(AdmissionRecord).where(AdmissionRecord.source == replace_source)
        )
        deleted = result.rowcount or 0
        db.add_all([AdmissionRecord(**row) for row in rows])
        await db.commit()
    return deleted, len(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导入招生记录 CSV（按来源幂等）")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="CSV 缺省来源")
    parser.add_argument(
        "--replace-source",
        default=None,
        help="先删除该来源的旧记录（默认与 --source 相同）",
    )
    args = parser.parse_args(argv)
    replace_source = args.replace_source or args.source

    try:
        rows = load_rows(args.csv, args.source)
    except (ValueError, FileNotFoundError) as exc:
        print(f"[import] 校验失败：{exc}", file=sys.stderr)
        return 1

    if any(row["source"] != replace_source for row in rows):
        print(
            "[import] 提示：CSV 内 source 与 --replace-source 不一致，仍按 CSV 的 source 写入",
            file=sys.stderr,
        )

    deleted, imported = asyncio.run(import_rows(rows, replace_source))
    print(f"[import] deleted={deleted} imported={imported} source={replace_source}")
    return 0


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    raise SystemExit(main())
