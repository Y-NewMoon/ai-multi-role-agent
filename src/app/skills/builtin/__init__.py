"""V2.2 内置工具（契约 §2.5）。"""

from app.skills.registry import SkillRegistry
from app.skills.builtin.build_plan import make_build_plan_skill
from app.skills.builtin.calc_rank_gap import make_calc_rank_gap_skill
from app.skills.builtin.dice import make_roll_dice_skill
from app.skills.builtin.lookup_admission import make_lookup_admission_skill
from app.skills.builtin.read_lore import make_read_lore_skill
from app.skills.builtin.reminder import make_set_reminder_skill
from app.skills.builtin.time import get_current_time_skill
from app.skills.builtin.web_search import make_web_search_skill

__all__ = ["build_default_registry"]


def build_default_registry(
    *,
    search_provider=None,  # noqa: ANN001
    session_factory=None,  # noqa: ANN001
    lore_retriever=None,  # noqa: ANN001
    admission_service=None,  # noqa: ANN001
    admission_tools_enabled: bool = False,
    plan_chong_ratio: float = 0.15,
    plan_bao_ratio: float = 0.10,
) -> SkillRegistry:
    """组装内置工具；依赖（搜索 / DB / 检索器 / 招生服务）由 main.py 注入。"""
    return SkillRegistry(
        [
            get_current_time_skill,
            make_roll_dice_skill(),
            make_web_search_skill(search_provider),
            make_set_reminder_skill(session_factory),
            make_read_lore_skill(lore_retriever),
            # P2-3：默认关闭（available=False，不下发给模型）
            make_lookup_admission_skill(
                admission_service, enabled=admission_tools_enabled
            ),
            make_calc_rank_gap_skill(
                chong_ratio=plan_chong_ratio,
                bao_ratio=plan_bao_ratio,
                enabled=admission_tools_enabled,
            ),
            make_build_plan_skill(
                admission_service,
                chong_ratio=plan_chong_ratio,
                bao_ratio=plan_bao_ratio,
                enabled=admission_tools_enabled,
            ),
        ]
    )
