"""`calc_rank_gap`（P2-3）：位次差与冲/稳/保参考分档。

只做计算，不查库；输出必须带“非录取概率/非录取承诺”声明。
"""

from pydantic import BaseModel, Field

from app.skills.base import BaseSkill, ToolContext, ToolResult

RANK_GAP_NOTE = (
    "仅位次差参考，不代表录取概率，不构成录取承诺；请结合当年招生计划与政策人工复核。"
)


class CalcRankGapArgs(BaseModel):
    candidate_rank: int = Field(ge=1)
    target_min_rank: int = Field(ge=1)


def classify_tier(
    gap_ratio: float, *, chong_ratio: float = 0.15, bao_ratio: float = 0.10
) -> str:
    """按相对位次差分档；阈值可由配置覆盖，分档仅为参考。"""
    if gap_ratio > chong_ratio:
        return "不推荐"
    if gap_ratio > 0:
        return "冲"
    if gap_ratio >= -bao_ratio:
        return "稳"
    return "保"


def make_calc_rank_gap_skill(
    *, chong_ratio: float = 0.15, bao_ratio: float = 0.10, enabled: bool = False
) -> BaseSkill:
    async def handler(ctx: ToolContext, args: CalcRankGapArgs) -> ToolResult:
        if not enabled:
            return ToolResult(ok=False, error_type="unavailable", message="招生数据工具未启用")
        gap = args.candidate_rank - args.target_min_rank
        gap_ratio = gap / args.target_min_rank
        relation = "ahead" if gap < 0 else ("equal" if gap == 0 else "behind")
        return ToolResult(
            ok=True,
            data={
                "gap": gap,
                "gap_ratio": round(gap_ratio, 4),
                "relation": relation,
                "tier": classify_tier(
                    gap_ratio, chong_ratio=chong_ratio, bao_ratio=bao_ratio
                ),
                "note": RANK_GAP_NOTE,
            },
        )

    return BaseSkill(
        name="calc_rank_gap",
        description="计算考生位次与目标最低位次的差值，并给出冲/稳/保参考分档（非录取概率）",
        when_to_use="用户给出自己的位次与目标院校/专业最低位次，想判断大致差距时使用",
        parameters=CalcRankGapArgs,
        handler=handler,
        available=lambda: enabled,
    )
