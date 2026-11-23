"""招生记录查询服务（P2-2）。

只有一张通用表：province/year 必填，其余条件可选；无命中返回空列表而不是 404。
"""

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import AdmissionRecord


class AdmissionService:
    def __init__(self, *, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def query(
        self,
        *,
        province: str,
        year: int,
        batch: str | None = None,
        subject: str | None = None,
        school: str | None = None,
        major: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> dict:
        conditions = [
            AdmissionRecord.province == province,
            AdmissionRecord.year == year,
        ]
        if batch:
            conditions.append(AdmissionRecord.batch == batch)
        if subject:
            conditions.append(AdmissionRecord.subject == subject)
        if school:
            conditions.append(AdmissionRecord.school.ilike(f"%{school}%"))
        if major:
            conditions.append(AdmissionRecord.major.ilike(f"%{major}%"))

        async with self._session_factory() as db:
            total = (
                await db.execute(
                    select(func.count())
                    .select_from(AdmissionRecord)
                    .where(*conditions)
                )
            ).scalar_one()
            rows = (
                await db.execute(
                    select(AdmissionRecord)
                    .where(*conditions)
                    .order_by(
                        AdmissionRecord.min_score.desc(), AdmissionRecord.id.asc()
                    )
                    .limit(limit)
                    .offset(offset)
                )
            ).scalars().all()

        return {"items": list(rows), "total": total, "limit": limit, "offset": offset}
