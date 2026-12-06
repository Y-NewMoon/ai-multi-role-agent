"""P2-1 考研线隔离：专家、资料、群名与高考线不混用（静态内容检查）。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_seed():
    spec = importlib.util.spec_from_file_location(
        "kaoyan_seed", ROOT / "scripts" / "kaoyan_seed.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


seed = _load_seed()
KAOYAN_NAMES = {"考研择校顾问", "考研调剂顾问"}
GAOKAO_NAMES = {"文化类主顾问", "体育类专家", "艺术类专家", "批次政策专家"}
FORBIDDEN = ("保证录取", "包过", "100%", "保证上岸")


def test_seed_defines_two_kaoyan_agents_only() -> None:
    names = {spec["name"] for spec in seed.AGENTS}
    assert names == KAOYAN_NAMES
    assert names.isdisjoint(GAOKAO_NAMES)
    for spec in seed.AGENTS:
        assert spec["domain"] == "考研"
        assert "不承诺上岸" in spec["persona_prompt"]
        assert len(spec["docs"]) == 3


def test_seed_group_is_separate_from_gaokao() -> None:
    assert seed.GROUP_NAME == "考研双顾问会诊（构造样例）"
    assert seed.GROUP_NAME != "体育+文化+批次会诊（构造样例）"
    for name in GAOKAO_NAMES:
        assert name not in seed.GROUP_NAME


def test_kaoyan_docs_exist_and_are_marked_sample() -> None:
    for spec in seed.AGENTS:
        for slug, _title, _always_on in spec["docs"]:
            path = seed.DEMO_DIR / spec["dir"] / f"{slug}.md"
            assert path.exists(), path
            text = path.read_text(encoding="utf-8")
            assert "构造样例" in text
            for word in FORBIDDEN:
                assert word not in text, f"{path} 含违规词 {word}"
            # 不写高考专家名，避免跨线串味
            for name in GAOKAO_NAMES:
                assert name not in text, f"{path} 含高考专家名 {name}"


def test_kaoyan_core_docs_have_required_sections() -> None:
    for spec in seed.AGENTS:
        core = (seed.DEMO_DIR / spec["dir"] / "00_core.md").read_text(encoding="utf-8")
        for section in ("## 适用范围", "## 能回答", "## 不能回答", "## 输出格式", "## 免责声明", "## 转交"):
            assert section in core, f"{spec['name']} 缺少 {section}"


def test_frontend_exposes_kaoyan_line() -> None:
    experts = (ROOT / "frontend" / "src" / "constants" / "experts.ts").read_text(encoding="utf-8")
    demo = (ROOT / "frontend" / "src" / "constants" / "demo.ts").read_text(encoding="utf-8")
    assert "KAOYAN_DIRECTIONS" in experts
    assert "'gaokao' | 'kaoyan'" in experts
    for name in KAOYAN_NAMES:
        assert name in experts
        assert name in demo


def test_kaoyan_group_hides_gaokao_conclusion_ui() -> None:
    """复审 J1：考研群不得渲染高考专用的结论按钮、主顾问选择与结论卡。"""
    page = (ROOT / "frontend" / "src" / "pages" / "GroupChatPage.tsx").read_text(
        encoding="utf-8"
    )
    assert "presetLine === 'kaoyan'" in page
    assert page.count("!isKaoyanGroup") >= 3
    # 结论按钮与结论卡都必须在 !isKaoyanGroup 条件下才会渲染
    button_at = page.index('className="chat-conclude-btn"')
    assert "!isKaoyanGroup" in page[:button_at]
    # 用稳定的 class 锚点，避免标题文案调整后测试误报
    card_at = page.index('className="conclusion-card"')
    assert "!isKaoyanGroup" in page[:card_at]
