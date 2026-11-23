"""P2-2 招生记录：服务过滤/分页/空结果 + API 状态码（真库 roleplay_test）。"""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import delete

from app.api.v1 import admissions
from app.db.models import AdmissionRecord
from app.services.admission_service import AdmissionService

TEST_SOURCE = "测试-招生样例"

ROWS = [
    dict(province="广东", year=2027, batch="本科批", school="构造大学A",
         major="计算机科学与技术", subject="物理", min_score=600, min_rank=10000,
         source=TEST_SOURCE, source_ref="t#1"),
    dict(province="广东", year=2027, batch="本科批", school="构造大学B",
         major="汉语言文学", subject="历史", min_score=560, min_rank=20000,
         source=TEST_SOURCE, source_ref="t#2"),
    dict(province="广东", year=2027, batch="体育提前批", school="构造大学A",
         major="体育教育", subject="体育", min_score=520, min_rank=30000,
         source=TEST_SOURCE, source_ref="t#3"),
    dict(province="广东", year=2026, batch="本科批", school="构造大学A",
         major="软件工程", subject="物理", min_score=580, min_rank=12000,
         source=TEST_SOURCE, source_ref="t#4"),
    dict(province="湖南", year=2027, batch="本科批", school="构造大学C",
         major="会计学", subject="物理", min_score=540, min_rank=None,
         source=TEST_SOURCE, source_ref="t#5"),
]


async def _clean(factory) -> None:
    async with factory() as db:
        await db.execute(delete(AdmissionRecord).where(AdmissionRecord.source == TEST_SOURCE))
        await db.commit()


@pytest.fixture
async def admission_factory(real_session_factory):
    factory = real_session_factory
    await _clean(factory)
    async with factory() as db:
        db.add_all([AdmissionRecord(**row) for row in ROWS])
        await db.commit()
    try:
        yield factory
    finally:
        await _clean(factory)


async def test_query_requires_province_and_year(admission_factory) -> None:
    service = AdmissionService(session_factory=admission_factory)
    result = await service.query(province="广东", year=2027)
    assert result["total"] == 3
    assert {row.batch for row in result["items"]} == {"本科批", "体育提前批"}
    # 默认按最低分降序
    assert [row.min_score for row in result["items"]] == [600, 560, 520]


async def test_query_filters_batch_subject_school_major(admission_factory) -> None:
    service = AdmissionService(session_factory=admission_factory)
    assert (await service.query(province="广东", year=2027, batch="本科批"))["total"] == 2
    assert (await service.query(province="广东", year=2027, subject="体育"))["total"] == 1
    assert (await service.query(province="广东", year=2027, school="大学A"))["total"] == 2
    assert (await service.query(province="广东", year=2027, major="计算机"))["total"] == 1


async def test_query_pagination_and_empty_result(admission_factory) -> None:
    service = AdmissionService(session_factory=admission_factory)
    page = await service.query(province="广东", year=2027, limit=1, offset=1)
    assert page["total"] == 3
    assert len(page["items"]) == 1
    assert page["items"][0].min_score == 560

    empty = await service.query(province="北京", year=2027)
    assert empty["total"] == 0
    assert empty["items"] == []


async def test_query_keeps_null_min_rank(admission_factory) -> None:
    service = AdmissionService(session_factory=admission_factory)
    result = await service.query(province="湖南", year=2027)
    assert result["total"] == 1
    assert result["items"][0].min_rank is None


def _app(service: AdmissionService) -> FastAPI:
    app = FastAPI()
    app.include_router(admissions.router)
    app.state.admission_service = service
    return app


async def test_api_returns_items_and_empty(admission_factory) -> None:
    service = AdmissionService(session_factory=admission_factory)
    transport = httpx.ASGITransport(app=_app(service))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        ok = await client.get(
            "/admissions", params={"province": "广东", "year": 2027, "batch": "本科批"}
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["total"] == 2
        assert {item["school"] for item in body["items"]} == {"构造大学A", "构造大学B"}

        empty = await client.get("/admissions", params={"province": "北京", "year": 2027})
        assert empty.status_code == 200
        assert empty.json()["items"] == []


async def test_api_rejects_missing_and_out_of_range(admission_factory) -> None:
    service = AdmissionService(session_factory=admission_factory)
    transport = httpx.ASGITransport(app=_app(service))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/admissions", params={"year": 2027})).status_code == 422
        assert (
            await client.get(
                "/admissions", params={"province": "广东", "year": 1999}
            )
        ).status_code == 422
        assert (
            await client.get(
                "/admissions",
                params={"province": "广东", "year": 2027, "limit": 201},
            )
        ).status_code == 422
        assert (
            await client.get(
                "/admissions",
                params={"province": "广东", "year": 2027, "limit": 0},
            )
        ).status_code == 422
