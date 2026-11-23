"""`lookup_admission`（P2-3）：按省/年/批次等条件查询招生记录。

默认关闭（available=False 不下发给模型）；handler 内再次判断开关。
仅返回构造样例数据，不构成录取承诺。
"""

from pydantic import BaseModel, Field

from app.skills.base import BaseSkill, ToolContext, ToolResult

ADMISSION_DISCLAIMER = (
    "数据为构造样例，仅用于演示查询链路；不构成录取承诺，请以省考试院/高校当年官方文件为准。"
)


class LookupAdmissionArgs(BaseModel):
    province: str = Field(min_length=1, max_length=32)
    year: int = Field(ge=2000, le=2100)
    batch: str | None = Field(default=None, max_length=32)
    subject: str | None = Field(default=None, max_length=32)
    school: str | None = Field(default=None, max_length=128)
    major: str | None = Field(default=None, max_length=128)
    limit: int = Field(default=10, ge=1, le=50)


def row_to_dict(row) -> dict:  # noqa: ANN001
    return {
        "id": row.id,
        "province": row.province,
        "year": row.year,
        "batch": row.batch,
        "school": row.school,
        "major": row.major,
        "subject": row.subject,
        "min_score": row.min_score,
        "min_rank": row.min_rank,
        "source": row.source,
        "source_ref": row.source_ref,
    }


def make_lookup_admission_skill(service=None, *, enabled: bool = False) -> BaseSkill:  # noqa: ANN001
    async def handler(ctx: ToolContext, args: LookupAdmissionArgs) -> ToolResult:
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
            return ToolResult(ok=False, error_type="internal", message="招生数据查询失败")
        if not result["items"]:
            return ToolResult(
                ok=False,
                error_type="empty",
                message="未查询到符合条件的招生记录",
                data={"items": [], "total": 0},
            )
        return ToolResult(
            ok=True,
            data={
                "items": [row_to_dict(row) for row in result["items"]],
                "total": result["total"],
                "disclaimer": ADMISSION_DISCLAIMER,
            },
        )

    return BaseSkill(
        name="lookup_admission",
        description="按省份/年份/批次/科目/院校/专业查询招生记录的最低分与最低位次（构造样例）",
        when_to_use=(
            "用户询问某省某年某批次/院校/专业的最低分或最低位次时使用；"
            "查不到就明确说没有，不要编造分数或位次"
        ),
        parameters=LookupAdmissionArgs,
        handler=handler,
        available=lambda: enabled,
    )
