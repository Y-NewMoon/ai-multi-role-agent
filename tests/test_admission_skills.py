"""P2-3 三个招生工具：开关、成功/空/错误、冲稳保分档与文案边界。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.skills.base import ToolContext
from app.skills.builtin import build_default_registry
from app.skills.builtin.build_plan import BuildPlanArgs, make_build_plan_skill
from app.skills.builtin.calc_rank_gap import (
    CalcRankGapArgs,
    classify_tier,
    make_calc_rank_gap_skill,
)
from app.skills.builtin.lookup_admission import (
    LookupAdmissionArgs,
    make_lookup_admission_skill,
)

CTX = ToolContext(agent_id=1, session_id=1)
FORBIDDEN = ("保证录取", "包过", "100%", "冲稳保确定")


def _row(idx: int, rank: int | None, score: int = 600) -> SimpleNamespace:
    return SimpleNamespace(
        id=idx,
        province="广东",
        year=2027,
        batch="本科批",
        school=f"构造大学{idx}",
        major="计算机科学与技术",
        subject="物理",
        min_score=score,
        min_rank=rank,
        source="构造样例",
        source_ref=f"sample.csv#{idx}",
    )


class _FakeService:
    def __init__(self, rows, *, boom: bool = False) -> None:
        self.rows = rows
        self.boom = boom
        self.calls: list[dict] = []

    async def query(self, **kwargs):
        self.calls.append(kwargs)
        if self.boom:
            raise RuntimeError("db down")
        return {
            "items": self.rows,
            "total": len(self.rows),
            "limit": kwargs.get("limit", 20),
            "offset": kwargs.get("offset", 0),
        }


# ---- lookup_admission ----


async def test_lookup_disabled_and_no_service() -> None:
    skill = make_lookup_admission_skill(_FakeService([_row(1, 10000)]), enabled=False)
    result = await skill.handler(
        CTX, LookupAdmissionArgs(province="广东", year=2027)
    )
    assert result.ok is False
    assert result.error_type == "unavailable"

    no_service = make_lookup_admission_skill(None, enabled=True)
    result = await no_service.handler(
        CTX, LookupAdmissionArgs(province="广东", year=2027)
    )
    assert result.error_type == "unavailable"


async def test_lookup_success_and_empty() -> None:
    service = _FakeService([_row(1, 10000)])
    skill = make_lookup_admission_skill(service, enabled=True)
    result = await skill.handler(
        CTX,
        LookupAdmissionArgs(province="广东", year=2027, batch="本科批", limit=5),
    )
    assert result.ok is True
    assert result.data["items"][0]["min_rank"] == 10000
    assert "不构成录取承诺" in result.data["disclaimer"]
    assert service.calls[0]["batch"] == "本科批"

    empty = make_lookup_admission_skill(_FakeService([]), enabled=True)
    result = await empty.handler(CTX, LookupAdmissionArgs(province="广东", year=2027))
    assert result.ok is False
    assert result.error_type == "empty"


async def test_lookup_internal_error_returns_tool_result() -> None:
    skill = make_lookup_admission_skill(_FakeService([], boom=True), enabled=True)
    result = await skill.handler(CTX, LookupAdmissionArgs(province="广东", year=2027))
    assert result.ok is False
    assert result.error_type == "internal"


# ---- calc_rank_gap ----


@pytest.mark.parametrize(
    ("candidate", "target", "tier"),
    [
        (11000, 10000, "冲"),
        (11500, 10000, "冲"),  # 0.15 边界
        (10000, 10000, "稳"),
        (9000, 10000, "稳"),  # -0.10 边界
        (8000, 10000, "保"),
        (12000, 10000, "不推荐"),
    ],
)
async def test_calc_rank_gap_tiers(candidate: int, target: int, tier: str) -> None:
    assert classify_tier((candidate - target) / target) == tier
    skill = make_calc_rank_gap_skill(enabled=True)
    result = await skill.handler(
        CTX, CalcRankGapArgs(candidate_rank=candidate, target_min_rank=target)
    )
    assert result.ok is True
    assert result.data["tier"] == tier
    assert "不代表录取概率" in result.data["note"]


async def test_calc_rank_gap_disabled() -> None:
    skill = make_calc_rank_gap_skill(enabled=False)
    result = await skill.handler(
        CTX, CalcRankGapArgs(candidate_rank=10000, target_min_rank=10000)
    )
    assert result.error_type == "unavailable"


# ---- build_plan ----


async def test_build_plan_assigns_tiers_and_summary() -> None:
    service = _FakeService([_row(1, 10000), _row(2, 20000), _row(3, None)])
    skill = make_build_plan_skill(service, enabled=True)
    result = await skill.handler(
        CTX, BuildPlanArgs(province="广东", year=2027, candidate_rank=11000)
    )
    assert result.ok is True
    tiers = [record["tier"] for record in result.data["records"]]
    assert tiers == ["冲", "保", "待核"]
    assert result.data["summary"]["冲"] == 1
    assert result.data["summary"]["保"] == 1
    assert result.data["summary"]["待核"] == 1
    disclaimer = " ".join(result.data["disclaimers"])
    assert "人工复核" in disclaimer
    assert "非录取承诺" in disclaimer
    for word in FORBIDDEN:
        assert word not in str(result.data)


async def test_build_plan_without_candidate_rank_marks_pending() -> None:
    service = _FakeService([_row(1, 10000)])
    skill = make_build_plan_skill(service, enabled=True)
    result = await skill.handler(CTX, BuildPlanArgs(province="广东", year=2027))
    assert result.ok is True
    assert result.data["records"][0]["tier"] == "待核"
    assert result.data["summary"]["待核"] == 1


async def test_build_plan_empty_and_disabled() -> None:
    empty = make_build_plan_skill(_FakeService([]), enabled=True)
    result = await empty.handler(CTX, BuildPlanArgs(province="广东", year=2027))
    assert result.ok is False
    assert result.error_type == "empty"

    disabled = make_build_plan_skill(_FakeService([_row(1, 10000)]), enabled=False)
    result = await disabled.handler(CTX, BuildPlanArgs(province="广东", year=2027))
    assert result.error_type == "unavailable"


# ---- 注册表开关 ----


def test_registry_hides_admission_tools_by_default() -> None:
    reg = build_default_registry(admission_service=_FakeService([]))
    names = ["lookup_admission", "calc_rank_gap", "build_plan"]
    assert all(reg.get(name) is not None for name in names)
    assert reg.to_openai_tools(names) == []


def test_registry_exposes_admission_tools_when_enabled() -> None:
    reg = build_default_registry(
        admission_service=_FakeService([]),
        admission_tools_enabled=True,
    )
    names = ["lookup_admission", "calc_rank_gap", "build_plan"]
    tools = reg.to_openai_tools(names)
    assert [tool["function"]["name"] for tool in tools] == names
