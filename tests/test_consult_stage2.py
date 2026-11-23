"""阶段二 P1-2/P1-3/P1-4 的最小单元测试：群设置、结论提示词、来源收敛。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.agents.consult_prompt import build_consult_prompt, parse_sections
from app.agents.nodes.generate import generate
from app.agents.sources import sources_from_lore
from app.llm.base import LLMReply
from app.prompts.roleplay_system import MESSAGE_DELIMITER
from app.schemas.group import GroupCreate
from app.skills.builtin.time import get_current_time_skill
from app.skills.registry import SkillRegistry


def test_group_create_defaults_to_legacy_ten_turns_three_messages() -> None:
    data = GroupCreate(name="会诊", agent_ids=[1, 2, 3])
    assert data.max_turns == 10
    assert data.reply_max_messages == 3


def test_group_create_accepts_consumer_preset_three_turns_one_message() -> None:
    data = GroupCreate(
        name="会诊", agent_ids=[1, 2, 3], max_turns=3, reply_max_messages=1
    )
    assert data.max_turns == 3
    assert data.reply_max_messages == 1


def test_group_create_rejects_out_of_range() -> None:
    with pytest.raises(ValidationError):
        GroupCreate(name="会诊", agent_ids=[1], max_turns=0)
    with pytest.raises(ValidationError):
        GroupCreate(name="会诊", agent_ids=[1], reply_max_messages=6)


class _ScriptedToolLLM:
    """最小工具 LLM 桩：只回一段固定文本，用来验证条数上限。"""

    def __init__(self, content: str) -> None:
        self._content = content

    async def generate(self, messages):  # noqa: ANN001 - 测试桩
        return self._content

    async def astream(self, messages):  # noqa: ANN001 - 测试桩
        yield self._content

    async def generate_with_tools(self, messages, tools, *, tool_choice="auto", temperature=0.0):  # noqa: ANN001
        return LLMReply(content=self._content)


async def test_tool_mode_respects_reply_max_messages() -> None:
    """P1-2：工具模式也必须遵守每群条数上限（曾按图默认 3 条切分）。"""
    llm = _ScriptedToolLLM(f"第一条。{MESSAGE_DELIMITER}第二条。")
    state = {
        "messages": [],
        "agent_id": 1,
        "session_id": "g1",
        "agent_name": "体育类专家",
        "persona_prompt": "体育顾问。",
        "background": "",
        "prompt": [{"role": "system", "content": ""}, {"role": "user", "content": "怎么报"}],
        "allowed_skills": ["get_current_time"],
        "reply_max_messages": 1,
        "tool_turn": "t1",
        "tool_results": [],
    }
    out = await generate(
        state, llm, skill_registry=SkillRegistry([get_current_time_skill])
    )
    assert len(out["replies"]) == 1
    assert "第二条" in out["replies"][0]


def test_consult_prompt_requires_majors_and_sources() -> None:
    prompt = build_consult_prompt(
        "体育怎么报？",
        [("体育类专家", "提前批按体育类志愿表单填。"), ("文化类主顾问", "文化批按普通类填。")],
    )
    assert "【体育类专家】" in prompt
    assert "至少给出 3 个具体专业名称" in prompt
    assert "（来源：体育类专家）" in prompt
    assert "不要承诺录取" in prompt
    # P1-8：资料不足时明确说“资料不足”，不硬编。
    assert "资料不足" in prompt
    assert "转人工" in prompt


def test_parse_sections_keeps_five_blocks() -> None:
    text = (
        "考生情况：文化420。\n"
        "结论摘要：两条线都要过。\n"
        "分方向建议：体育教育；运动训练；运动康复。\n"
        "风险与待核对：核对批次表。\n"
        "下一步：查官方文件。"
    )
    sections = parse_sections(text)
    assert sections["考生情况"] == "文化420。"
    assert "运动康复" in sections["分方向建议"]
    assert sections["下一步"] == "查官方文件。"
    assert parse_sections("没有标题")["考生情况"] == ""


def test_sources_from_lore_dedupes_and_hides_content() -> None:
    items = [
        {"source_ref": "10_rules:01", "header_path": "专业方向与匹配", "content": "正文"},
        {"source_ref": "10_rules:01", "header_path": "专业方向与匹配", "content": "重复"},
        {"source_ref": "00_core:02", "header_path": "输出格式"},
    ]
    out = sources_from_lore(items)
    assert [s["source_ref"] for s in out] == ["10_rules:01", "00_core:02"]
    assert all("content" not in s for s in out)
