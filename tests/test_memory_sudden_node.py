"""「忽然想起来的」在检索节点里的接线（2026-11-24）。

这条通道只服务 `/memory/context`，且要多跑一次全量扫描。**它绝不能把 context 拖下水**：
失败就当这轮没想起来，top-8 与 profile/summary/L2 照常返回。否则桥会降级成"完全失忆"，
那比少想起一件事糟得多（I-12 的同一口径）。
"""

from langchain_core.messages import HumanMessage

from app.agents.nodes.retrieve_memory import retrieve_memory

_FACTS = [
    {
        "kind": "fact",
        "subject": "用户",
        "predicate": "常住城市",
        "object": "长春",
        "text": "用户常住城市=长春",
        "importance": 0.8,
    }
]
_SUDDEN = [
    {
        "kind": "fact",
        "subject": "用户",
        "predicate": "闹钟类型",
        "object": "纯震动",
        "text": "用户闹钟类型=纯震动",
        "importance": 0.6,
    }
]


class _FakeStore:
    """只实现节点会碰到的几个方法；`sudden_facts` 按开关抛错，用来验证降级。"""

    def __init__(self, *, sudden_boom: bool = False) -> None:
        self.sudden_boom = sudden_boom
        self.sudden_calls = 0

    async def search_scored(self, agent_id, *, query, limit=5, overscan=50):
        return []

    async def prompt_facts(self, agent_id, *, limit=8):
        return _FACTS

    async def sudden_facts(self, agent_id, **kwargs):
        self.sudden_calls += 1
        if self.sudden_boom:
            raise RuntimeError("扫描失败（模拟）")
        return _SUDDEN

    async def get_profile(self, agent_id):
        return {}

    async def get_l2(self, agent_id):
        return ""

    async def get_summary(self, agent_id, session):
        return ""


def _state() -> dict:
    return {
        "agent_id": "ext",
        "session_id": 1,
        "messages": [HumanMessage(content="今天有点累")],
    }


async def test_想起一条旧事():
    store = _FakeStore()
    out = await retrieve_memory(
        _state(), store, extract_enabled=True, sudden_count=2, sudden_rate=1.0
    )
    assert [f["predicate"] for f in out["sudden_facts"]] == ["闹钟类型"]
    assert [f["predicate"] for f in out["recalled_facts"]] == ["常住城市"]


async def test_挑选失败时降级为空且其余记忆照常():
    store = _FakeStore(sudden_boom=True)
    out = await retrieve_memory(
        _state(), store, extract_enabled=True, sudden_count=2, sudden_rate=1.0
    )
    assert out["sudden_facts"] == []
    assert [f["predicate"] for f in out["recalled_facts"]] == ["常住城市"]


async def test_关掉时不跑第二次扫描():
    store = _FakeStore(sudden_boom=True)
    out = await retrieve_memory(_state(), store, extract_enabled=True, sudden_count=0)
    assert "sudden_facts" not in out
    assert store.sudden_calls == 0
