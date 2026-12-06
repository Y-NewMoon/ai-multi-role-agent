"""I-16：称呼方向归一 + facts 近义 predicate 归一。

两条硬要求（用户 2026-11-24）：
1. 写反的称呼句要改回来；
2. **不许误伤**——方向本来就对的、词表里认不出的、没引号的散文，一个字都不许动。
"""

import pytest
from langgraph.store.memory import InMemoryStore

from app.memory.address import address_terms, fix_address_direction, sanitize_address
from app.memory.facts import render_facts
from app.memory.l2 import force_update_l2
from app.memory.store import MemoryStore, normalize_predicate

# 2026-11-24 实查到的档案与 facts（原样抄下来的，不是构造数据）
PROFILE = {
    "称呼": "小鱼",
    "禁忌": "别叫小肥鱼（宝宝可以叫）",
    "关系阶段": "角色以“主人”称呼用户，用户接受并互道晚安",
    "重要日期": "角色生日：10-25（出生首日）",
}
FACTS = [
    {"subject": "角色", "predicate": "对乖女儿称呼的回应", "object": "反问叫谁乖女儿，未接受"},
    {"subject": "角色", "predicate": "对乖女儿称呼的态度", "object": "勉强接受，限于这一次"},
    {"subject": "用户", "predicate": "道晚安时的称呼", "object": "喵乖女儿"},
]

# 库里现存那段 L2 的开头（只取到第一个句号，后面接一段正常内容）
BROKEN_L2 = (
    "关系档案（续）：10月25日角色生日，用户称“主人”“乖女儿”，"
    "角色反问叫谁乖女儿、没真生气，勉强接受仅限这一次；角色蓝发。"
)


def test_词表从档案与事实学出():
    to_role, to_user = address_terms(PROFILE, FACTS)
    assert to_user == {"主人"}  # 她叫他
    assert {"小鱼", "乖女儿", "喵乖女儿"} <= to_role  # 他叫她


def test_把写反的称呼句翻回来():
    fixed, changes = fix_address_direction(BROKEN_L2, PROFILE, FACTS)
    assert changes == [("用户称“主人”“乖女儿”", "角色称用户“主人”，用户称角色“乖女儿”")]
    assert "角色称用户“主人”，用户称角色“乖女儿”" in fixed


def test_除称呼句外一字不动():
    """不误伤的核心断言：把改回去再还原，必须与原文逐字相等。"""
    fixed, changes = fix_address_direction(BROKEN_L2, PROFILE, FACTS)
    assert len(changes) == 1
    before, after = changes[0]
    assert fixed.replace(after, before) == BROKEN_L2
    # 正确的硬信息还在
    for keep in ("10月25日角色生日", "角色反问叫谁乖女儿", "角色蓝发"):
        assert keep in fixed


@pytest.mark.parametrize(
    "text",
    [
        "角色以“主人”称呼用户，用户接受并互道晚安。",  # 方向本来对
        "角色称用户“主人”，用户称角色“乖女儿”。",  # 已经是标准写法
        "角色叫用户“主人”，用户叫角色“小鱼”。",  # 用「叫」写，也对
        "用户说“主人”这个词挺好。",  # 不是称呼句（没有 称/叫/以）
        "角色蓝发，用户怕冷，两人互道晚安。",  # 纯散文
        "用户称“老师”今天讲了开题。",  # 词表外的词，不猜
    ],
)
def test_不该改的一个字都不改(text):
    fixed, changes = fix_address_direction(text, PROFILE, FACTS)
    assert fixed == text
    assert changes == []


def test_只有一侧词表就整体不动():
    """档案里学不出「她叫他什么」时无法判定方向 → 宁可不改。"""
    profile = {"称呼": "小鱼"}
    text = "用户称“主人”“乖女儿”。"
    assert sanitize_address(text, profile, FACTS) == text


def test_档案本身方向也反了则不猜():
    """连档案都学不出词表时（关系阶段没写方向），不许瞎改。"""
    assert address_terms({}, []) == (set(), set())
    assert sanitize_address("用户称“主人”。", {}, []) == "用户称“主人”。"


def test_近义predicate归一到同一key():
    assert normalize_predicate("对乖女儿称呼的回应") == "对乖女儿称呼的态度"
    assert normalize_predicate("对乖女儿称呼的态度") == "对乖女儿称呼的态度"
    assert normalize_predicate("喜欢的茶") == "喜欢的茶"  # 其它 predicate 原样


async def test_render_facts把近义条目收进同一组():
    facts = [
        {
            "subject": "角色",
            "predicate": "对乖女儿称呼的态度",
            "object": "勉强接受，限于这一次",
            "importance": 1.0,
            "updated_at": "2026-11-23T13:17:00+00:00",
        },
        {
            "subject": "角色",
            "predicate": "对乖女儿称呼的回应",
            "object": "反问叫谁乖女儿，未接受",
            "importance": 1.0,
            "updated_at": "2026-11-23T13:16:58+00:00",
        },
    ]
    text = await render_facts(facts)
    lines = [line for line in text.splitlines() if line.strip()]
    assert len(lines) == 2  # 表头 + 只留最新那条（近义写法不补「以前说」）
    assert "勉强接受，限于这一次" in lines[1]
    assert "未接受" not in text  # 相反结论不再同屏


async def test_写入时近义predicate互相取代():
    store = MemoryStore(InMemoryStore())
    await store.put_fact(1, subject="角色", predicate="对乖女儿称呼的回应", obj="反问叫谁乖女儿，未接受", importance=1.0)
    write = await store.put_fact(
        1, subject="角色", predicate="对乖女儿称呼的态度", obj="勉强接受，限于这一次", importance=1.0
    )
    assert write.superseded  # 旧的那条被取代
    active = await store.current_facts(1)
    assert [f["object"] for f in active] == ["勉强接受，限于这一次"]


class _ReversedLLM:
    """故意返回方向写反的 L2，模拟 11-19 那次重合成。"""

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    async def generate(self, messages: list[dict]) -> str:
        self.calls.append(messages)
        return BROKEN_L2


async def test_L2落库前按档案纠正方向():
    store = MemoryStore(InMemoryStore())
    for slot, value in PROFILE.items():
        await store.put_profile(1, slot, value)
    for fact in FACTS:
        await store.put_fact(
            1,
            subject=fact["subject"],
            predicate=fact["predicate"],
            obj=fact["object"],
            importance=1.0,
        )
    llm = _ReversedLLM()
    result = await force_update_l2(store, 1, llm, current_l1="聊了一会儿")
    assert result is not None
    assert "用户称“主人”" not in await store.get_l2(1)
    assert "角色称用户“主人”，用户称角色“乖女儿”" in result
    assert "10月25日角色生日" in result  # 正确内容没被重写掉


async def test_L2prompt带上档案():
    from app.prompts.l2_summary import L2_PROMPT

    assert "【已确认的档案】" in L2_PROMPT
    assert "谁称谁什么" in L2_PROMPT
