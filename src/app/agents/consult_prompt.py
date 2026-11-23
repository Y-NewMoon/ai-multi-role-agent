"""P1-3：会诊结论的提示词与五段解析（后端统一口径）。"""

from __future__ import annotations

import re

SECTIONS = ["考生情况", "结论摘要", "分方向建议", "风险与待核对", "下一步"]


def build_consult_prompt(question: str, entries: list[tuple[str, str]]) -> str:
    lines = ["以下是三位专家的会诊记录：", f"本轮问题：{question}"]
    lines.extend(f"【{name}】{content}" for name, content in entries)
    lines.append("")
    lines.append(
        "请严格使用以下五个小标题输出，不得改名、合并或省略：“考生情况 / 结论摘要 / 分方向建议 / "
        "风险与待核对 / 下一步”，禁止使用“依据”作为小标题。分方向建议至少分别覆盖体育提前批、"
        "体育本科批、文化批保底；至少给出 3 个具体专业名称，不得只写“体育类/计算机类/艺术类”这种大类，"
        "每个专业附推荐理由、匹配依据（分数/位次/选科/体检/兴趣/地域/批次中至少 2 项）；至少 3 条建议"
        "在句末标注来源，格式为“（来源：体育类专家）”“（来源：文化类主顾问）”“（来源：批次政策专家）”，"
        "且至少覆盖 2 位不同专家；只能引用会诊记录中实际出现的内容，不得把自己的推断标成专家原话；"
        "若会诊记录不足以支撑某项建议，明确写“资料不足”，建议核对官方文件或转人工，不得编造院校、"
        "分数、位次；不要承诺录取，不要给确定分数线，不要使用“冲稳保”作为保证。政策以官方当年文件为准。"
    )
    return "\n".join(lines)


def parse_sections(text: str) -> dict[str, str]:
    """按五个标题切段；缺失的段返回空串，不改写正文。"""
    out: dict[str, str] = {}
    for index, title in enumerate(SECTIONS):
        start = re.search(rf"{re.escape(title)}\s*[:：]", text)
        if start is None:
            out[title] = ""
            continue
        end = None
        for later in SECTIONS[index + 1 :]:
            match = re.search(rf"{re.escape(later)}\s*[:：]", text[start.end() :])
            if match is not None:
                end = start.end() + match.start()
                break
        out[title] = text[start.end() : end].strip()
    return out


__all__ = ["SECTIONS", "build_consult_prompt", "parse_sections"]
