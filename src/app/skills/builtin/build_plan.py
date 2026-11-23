"""`build_plan`（P2-3）：查询参考记录并按冲/稳/保打标签。

输出始终带“仅参考/非录取承诺/需人工复核”；不承诺录取，不输出确定性结论。
"""

from pydantic import BaseModel, Field

from app.skills.base import BaseSkill, ToolContext, ToolResult
from app.skills.builtin.calc_rank_gap import RANK_GAP_NOTE, classify_tier
from app.skills.builtin.lookup_admission import ADMISSION_DISCLAIMER, row_to_dict

TIER_ORDER = {"冲": 0, "稳": 1, "保": 2, "不推荐": 3, "待核": 4}


class BuildPlanArgs(BaseModel):
    province: str = Field(min_length=1, max_length=32)
    year: int = Field(ge=2000, le=2100)
    candidate_rank: int | None = Field(default=None, ge=1)
    batch: str | None = Field(default=None, max_length=32)
    subject: str | None = Field(default=None, max_length=32)
    school: str | None = Field(default=None, max_length=128)
    major: str | None = Field(default=None, max_length=128)
    limit: int = Field(default=10, ge=1, le=20)


def make_build_plan_skill(
    service=None,  # noqa: ANN001
    *,
    chong_ratio: float = 0.15,
    bao_ratio: float = 0.10,
    enabled: bool = False,
) -> BaseSkill:
    async def handler(ctx: ToolContext, args: BuildPlanArgs) -> ToolResult:
        if not enabled:
            return ToolResult(ok=False, error_type="unavailable", message="招生数据工具未启用")
        if service is None:
            return ToolResult(ok=False, error_type="unavailable", message="招生数据服务不可用")
        try:
            result = await service.query(
                province=args.province,
                year=args.year,
                batch=args.batch,
                subject=args.subject,
                school=args.school,
                major=args.major,
                limit=args.limit,
                offset=0,
            )
        except Exception:  # noqa: BLE001 - 工具错误必须转 ToolResult，不产生 500
            return ToolResult(ok=False, error_type="internal", message="方案查询失败")
        if not result["items"]:
            return ToolResult(
                ok=False,
                error_type="empty",
                message="未查询到可用于方案的招生记录",
                data={"records": [], "summary": {}, "total": 0},
            )

        records: list[dict] = []
        summary = {tier: 0 for tier in TIER_ORDER}
        for row in result["items"]:
            item = row_to_dict(row)
            tier = "待核"
            if args.candidate_rank is not None and row.min_rank:
                gap = args.candidate_rank - row.min_rank
                gap_ratio = gap / row.min_rank
                item["gap"] = gap
                item["gap_ratio"] = round(gap_ratio, 4)
                tier = classify_tier(
                    gap_ratio, chong_ratio=chong_ratio, bao_ratio=bao_ratio
                )
            item["tier"] = tier
            summary[tier] += 1
            records.append(item)

        records.sort(key=lambda item: TIER_ORDER.get(item["tier"], 9))
        return ToolResult(
            ok=True,
            data={
                "records": records,
                "summary": summary,
                "total": result["total"],
                "disclaimers": [
                    ADMISSION_DISCLAIMER,
                    RANK_GAP_NOTE,
                    "冲/稳/保为参考分档，非录取承诺，需人工复核；请以省考试院/高校当年官方文件为准。",
                ],
            },
        )

    return BaseSkill(
        name="build_plan",
        description="按省份/年份/批次查询参考记录，并按考生位次标注冲/稳/保参考分档",
        when_to_use=(
            "用户希望在给定省份/年份/位次下获得冲稳保参考清单时使用；"
            "只能给参考分档与人工复核提示，不得承诺录取"
        ),
        parameters=BuildPlanArgs,
        handler=handler,
        available=lambda: enabled,
    )
