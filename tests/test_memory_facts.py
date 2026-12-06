"""V2.3 事实与冲突（契约 §2.1 / §2.2 / §2.4）。"""

import hashlib
import random
from datetime import UTC, datetime

from langgraph.store.memory import InMemoryStore

import app.memory.store as store_module
from app.memory.extractor import ExtractedFact, Extraction
from app.memory.facts import render_facts, record_facts
from app.memory.store import FACT_PREFIX, MemoryStore, _memory_key


def _store() -> MemoryStore:
    return MemoryStore(InMemoryStore())


async def test_put_fact_幂等():
    store = _store()
    a = await store.put_fact(1, subject="用户", predicate="喜欢的茶", obj="普洱", importance=0.8)
    b = await store.put_fact(1, subject="用户", predicate="喜欢的茶", obj="普洱", importance=0.8)
    assert a.created is True and a.fact_key.startswith(FACT_PREFIX)
    assert b.created is False and b.fact_key == a.fact_key and b.superseded == []
    assert len(await store.current_facts(1)) == 1


async def test_overwrite_旧值失效且检索过滤():
    store = _store()
    await store.put_fact(1, subject="用户", predicate="喜欢的茶", obj="龙井", importance=0.6)
    result = await store.put_fact(1, subject="用户", predicate="喜欢的茶", obj="普洱", importance=0.8)

    assert len(result.superseded) == 1
    active = [f["object"] for f in await store.current_facts(1)]
    assert active == ["普洱"]
    # search 仍返回 list[str]，且不再返回已失效的 fact 文本
    assert await store.search(1) == []
    # 失效条目不删（审计可回溯）
    items = await store._store.asearch(("agent:1", "memories"), limit=100)  # noqa: SLF001
    superseded = [i.value for i in items if i.value.get("superseded_at")]
    assert len(superseded) == 1 and superseded[0]["object"] == "龙井"


async def test_keep_both_旧值不失效():
    store = _store()
    await store.put_fact(1, subject="用户", predicate="喜欢的茶", obj="龙井")
    result = await store.put_fact(
        1,
        subject="用户",
        predicate="喜欢的茶",
        obj="普洱",
        mode="keep_both_with_note",
    )
    assert result.superseded == []
    assert {f["object"] for f in await store.current_facts(1)} == {"龙井", "普洱"}
    cur = await store._store.aget(  # noqa: SLF001
        ("agent:1", "memories"), store_module._fact_cur_key(1, "用户", "喜欢的茶")
    )
    assert cur is not None and cur.value["fact_key"] == result.fact_key


async def test_失效后重新主张恢复active():
    store = _store()
    await store.put_fact(1, subject="用户", predicate="喜欢的茶", obj="龙井")
    await store.put_fact(1, subject="用户", predicate="喜欢的茶", obj="普洱")
    again = await store.put_fact(1, subject="用户", predicate="喜欢的茶", obj="龙井")
    assert again.created is False and again.superseded  # 普洱被取代
    assert {f["object"] for f in await store.current_facts(1)} == {"龙井"}


async def test_fact上限淘汰最弱(monkeypatch):
    monkeypatch.setattr(store_module, "_MAX_FACTS_PER_AGENT", 3)
    store = _store()
    for i, importance in enumerate([0.9, 0.1, 0.5, 0.2, 0.7]):
        await store.put_fact(1, subject="用户", predicate=f"p{i}", obj=f"o{i}", importance=importance)
    facts = await store.current_facts(1, limit=10)
    assert len(facts) == 3
    kept = {round(f["importance"], 1) for f in facts}
    assert kept == {0.9, 0.7, 0.5}  # 最弱的 0.1 / 0.2 被淘汰


async def test_淘汰事实时清掉指向它的fact_cur(monkeypatch):
    """2026-11-24：720→200 的裁剪在库里留下 447 条指向已删 fact 的 fact_cur。

    fact 没了、指针还在，语义上只是“这个槽位以前有过一条”，读它的人（put_fact）
    找不到对应 fact 时行为仍正确，但这类空指针没有任何价值，还会占 namespace。
    淘汰时必须连带删掉，且只删**正好指向被淘汰那条**的。
    """
    monkeypatch.setattr(store_module, "_MAX_FACTS_PER_AGENT", 2)
    store = _store()
    await store.put_fact(1, subject="用户", predicate="被淘汰的槽", obj="弱", importance=0.1)
    await store.put_fact(1, subject="用户", predicate="留下的槽", obj="强", importance=0.9)
    await store.put_fact(1, subject="用户", predicate="另一个槽", obj="中", importance=0.5)

    kept = {f["predicate"] for f in await store.current_facts(1, limit=10)}
    assert kept == {"留下的槽", "另一个槽"}

    ns = ("agent:1", "memories")
    assert await store._store.aget(ns, store_module._fact_cur_key(1, "用户", "被淘汰的槽")) is None  # noqa: SLF001
    assert await store._store.aget(  # noqa: SLF001
        ns, store_module._fact_cur_key(1, "用户", "留下的槽")
    ) is not None


async def test_fact_limit可配且超限先淘汰superseded():
    """R5/R9：上限可配；超限先删 superseded，active 永远优先保留。"""
    store = MemoryStore(InMemoryStore(), fact_limit=2)
    assert store._fact_limit == 2  # noqa: SLF001
    await store.put_fact(1, subject="用户", predicate="茶", obj="龙井", importance=0.9)
    await store.put_fact(1, subject="用户", predicate="茶", obj="普洱", importance=0.9)  # 龙井失效
    await store.put_fact(1, subject="用户", predicate="sort", obj="乌龙", importance=0.1)  # active 且最弱

    items = await store._store.asearch(("agent:1", "memories"), limit=100)  # noqa: SLF001
    facts = [i.value for i in items if i.value.get("kind") == "fact"]
    assert len(facts) == 2
    # superseded 的「龙井」先出局；active 的「普洱 / 乌龙」都保留（乌龙虽最弱）
    assert {f["object"] for f in facts} == {"普洱", "乌龙"}
    assert not any(f.get("superseded_at") for f in facts)


async def test_默认200下201次冲突后active非空():
    """R8 回归：同一 (用户, 茶) 连续改口 201 次，默认上限下不得把 active 饿死。"""
    store = _store()
    assert store._fact_limit == 200  # noqa: SLF001
    for i in range(201):
        await store.put_fact(1, subject="用户", predicate="茶", obj=f"第{i}种", importance=0.5)

    active = await store.current_facts(1, limit=500)
    assert len(active) == 1
    assert active[0]["object"] == "第200种"
    # fact_cur 与 active 一致，不指向已删除的 key
    cur = await store._store.aget(  # noqa: SLF001
        ("agent:1", "memories"), store_module._fact_cur_key(1, "用户", "茶")
    )
    assert cur is not None
    assert cur.value["fact_key"] == active[0]["key"]


async def test_旧key规则一字不改():
    store = _store()
    await store.put(1, "你好", role="user")
    expected = hashlib.sha1("1:你好".encode("utf-8")).hexdigest()[:32]
    assert _memory_key(1, "你好") == expected
    items = await store._store.asearch(("agent:1", "memories"), limit=10)  # noqa: SLF001
    assert [i.key for i in items] == [expected]


async def test_current_facts按importance降序():
    store = _store()
    await store.put_fact(1, subject="用户", predicate="a", obj="1", importance=0.3)
    await store.put_fact(1, subject="用户", predicate="b", obj="2", importance=0.9)
    await store.put_fact(1, subject="用户", predicate="c", obj="3", importance=0.6)
    assert [f["predicate"] for f in await store.current_facts(1)] == ["b", "c", "a"]


async def test_current_facts每agent隔离():
    store = _store()
    await store.put_fact(1, subject="用户", predicate="a", obj="1")
    await store.put_fact(2, subject="用户", predicate="a", obj="2")
    assert [f["object"] for f in await store.current_facts(1)] == ["1"]
    assert [f["object"] for f in await store.current_facts(2)] == ["2"]


async def test_record_facts单条失败不影响其它():
    class FlakyStore:
        def __init__(self) -> None:
            self.ok: list[str] = []

        async def put_fact(self, agent_id, *, subject, predicate, obj, **kwargs):
            if predicate == "坏的":
                raise RuntimeError("写失败")
            from app.memory.store import FactWrite

            self.ok.append(obj)
            return FactWrite("k", True, [])

    store = FlakyStore()
    extraction = Extraction(
        facts=[
            ExtractedFact("用户", "坏的", "x", 3),
            ExtractedFact("用户", "好的", "y", 4),
        ]
    )
    writes = await record_facts(store, 1, extraction, source_message_id=None, turn_id="s1:1")
    assert store.ok == ["y"] and len(writes) == 1


async def test_record_facts_importance除以5():
    class CaptureStore:
        def __init__(self) -> None:
            self.importance: list[float] = []

        async def put_fact(self, agent_id, *, subject, predicate, obj, importance, **kwargs):
            from app.memory.store import FactWrite

            self.importance.append(importance)
            return FactWrite("k", True, [])

    store = CaptureStore()
    await record_facts(
        store,
        1,
        Extraction(facts=[ExtractedFact("用户", "p", "o", 5)]),
        source_message_id=None,
        turn_id="s1:1",
    )
    assert store.importance == [1.0]


async def test_render_facts空列表返回空串():
    assert await render_facts([]) == ""


async def test_render_facts_limit与importance降序():
    facts = [
        {"subject": "用户", "predicate": f"p{i}", "object": f"o{i}", "importance": i / 10}
        for i in range(1, 6)
    ]
    text = await render_facts(facts, limit=3)
    assert text.startswith("【你记得的事】")
    lines = text.splitlines()[1:]
    assert lines == ["- 用户p5=o5", "- 用户p4=o4", "- 用户p3=o3"]


async def test_render_facts_keep_both只给最近旧值加注():
    facts = [
        {
            "subject": "用户",
            "predicate": "喜欢的茶",
            "object": "普洱",
            "importance": 0.9,
            "updated_at": "2026-10-21T02:00:00+00:00",
        },
        {
            "subject": "用户",
            "predicate": "喜欢的茶",
            "object": "龙井",
            "importance": 0.8,
            "updated_at": "2026-10-20T02:00:00+00:00",
        },
        {
            "subject": "用户",
            "predicate": "喜欢的茶",
            "object": "碧螺春",
            "importance": 0.7,
            "updated_at": "2026-10-19T02:00:00+00:00",
        },
    ]
    text = await render_facts(facts)
    assert "- 用户喜欢的茶=普洱" in text
    assert "- 用户喜欢的茶=龙井（你以前说龙井）" in text
    assert "碧螺春" not in text  # 更早的不注入


# ----------------------------------------------------------------------
# I-17（2026-11-24）：扫描只扫 1000 条的后果——top-8 失真、trim 永不触发
# ----------------------------------------------------------------------


async def test_事实扫描覆盖1000条以外():
    """旧实现 `asearch(ns, limit=1000)` 封顶，第 1001 条起读不到。"""
    store = MemoryStore(InMemoryStore(), fact_limit=5000)
    for i in range(1200):
        await store._store.aput(  # noqa: SLF001
            ("agent:1", "memories"),
            f"fact-{i:05d}",
            {
                "kind": "fact",
                "text": f"用户槽{i}=值{i}",
                "subject": "用户",
                "predicate": f"槽{i}",
                "object": f"值{i}",
                "importance": 0.5,
                "created_at": "2026-11-01T00:00:00+00:00",
                "updated_at": "2026-11-01T00:00:00+00:00",
            },
        )
    assert len(await store._all_facts(1)) == 1200  # noqa: SLF001


async def test_超上限时一次裁到上限():
    """旧实现数出来的条数永远小于上限 → `len(facts) <= fact_limit` 恒成立，不淘汰。"""
    store = MemoryStore(InMemoryStore(), fact_limit=200)
    for i in range(1100):
        await store._store.aput(  # noqa: SLF001
            ("agent:1", "memories"),
            f"fact-{i:05d}",
            {
                "kind": "fact",
                "text": f"用户槽{i}=值{i}",
                "subject": "用户",
                "predicate": f"槽{i}",
                "object": f"值{i}",
                "importance": 0.2 if i % 2 else 0.9,
                "created_at": "2026-11-01T00:00:00+00:00",
                "updated_at": "2026-11-01T00:00:00+00:00",
            },
        )
    await store._trim_facts(1)  # noqa: SLF001
    assert len(await store._all_facts(1)) == 200  # noqa: SLF001


async def test_同一主体同一值只注入一条():
    """5 种 predicate 都指向「乖女儿」时，不该占掉 5 个注入配额。"""
    store = _store()
    for pred in ("称呼角色", "对角色称呼", "对角色使用的亲昵称呼", "称呼角色为", "与角色互动称呼"):
        await store.put_fact(1, subject="用户", predicate=pred, obj="乖女儿", importance=1.0)

    facts = await store.prompt_facts(1, limit=8)
    assert len(facts) == 1 and facts[0]["object"] == "乖女儿"

    # 值是别的东西时不去重：自称「主人」与叫她「乖女儿」是两件事
    await store.put_fact(1, subject="用户", predicate="对角色自称", obj="主人", importance=1.0)
    assert len(await store.prompt_facts(1, limit=8)) == 2


async def test_不同主题不合并():
    store = _store()
    await store.put_fact(1, subject="用户", predicate="喜欢的茶", obj="普洱", importance=0.6)
    await store.put_fact(1, subject="用户", predicate="玩的游戏", obj="原神", importance=0.6)
    assert {f["object"] for f in await store.prompt_facts(1, limit=8)} == {"普洱", "原神"}


async def test_同一主题只注入一条():
    """三条都在说“把角色当女儿”，只该占一个配额。"""
    store = _store()
    await store.put_fact(1, subject="用户", predicate="对关系的自我定位", obj="把角色当作赛博女儿", importance=1.0)
    await store.put_fact(1, subject="用户", predicate="对角色提出的关系", obj="称角色为女儿", importance=1.0)
    await store.put_fact(1, subject="用户", predicate="期望的关系称呼", obj="把角色视为女儿", importance=1.0)
    facts = await store.prompt_facts(1, limit=8)
    assert len(facts) == 1 and "女儿" in facts[0]["object"]

    # 她自己的口径是另一个 subject，不能被他一并带走
    await store.put_fact(1, subject="角色", predicate="对女儿称呼的反应", obj="反问谁是你女儿", importance=1.0)
    assert len(await store.prompt_facts(1, limit=8)) == 2


async def test_主题合并不链式吞并():
    """只跟组头比、不并锚点：中间那条能并进组头，不该把“晚安”这个锚点带过去。"""
    store = _store()
    await store.put_fact(1, subject="用户", predicate="对关系的自我定位", obj="把角色当作赛博女儿", importance=0.9)
    await store.put_fact(1, subject="用户", predicate="睡前习惯", obj="每晚和女儿说晚安", importance=0.8)
    await store.put_fact(1, subject="用户", predicate="作息", obj="说晚安之后两点才睡", importance=0.7)
    preds = [f["predicate"] for f in await store.prompt_facts(1, limit=8)]
    assert preds == ["对关系的自我定位", "作息"]


async def test_同分时新的优先():
    """原来是升序取到最旧的一条；这里直接写死时间戳，避免依赖时钟精度。"""
    store = _store()
    await store._store.aput(  # noqa: SLF001
        ("agent:1", "memories"),
        "fact-old",
        {"kind": "fact", "text": "用户喜欢的茶=普洱", "subject": "用户", "predicate": "喜欢的茶",
         "object": "普洱", "importance": 0.8, "created_at": "2026-10-01T00:00:00+00:00",
         "updated_at": "2026-10-01T00:00:00+00:00"},
    )
    await store._store.aput(  # noqa: SLF001
        ("agent:1", "memories"),
        "fact-new",
        {"kind": "fact", "text": "用户玩的游戏=原神", "subject": "用户", "predicate": "玩的游戏",
         "object": "原神", "importance": 0.8, "created_at": "2026-11-01T00:00:00+00:00",
         "updated_at": "2026-11-01T00:00:00+00:00"},
    )
    assert [f["object"] for f in await store.current_facts(1, limit=8)] == ["原神", "普洱"]
    assert [f["object"] for f in await store.prompt_facts(1, limit=8)] == ["原神", "普洱"]


# ----------------------------------------------------------------------
# 「偶然想起」（2026-11-24）：top-8 之外另挑 1~2 条旧事
# ----------------------------------------------------------------------

async def _raw_fact(
    store: MemoryStore,
    key: str,
    *,
    subject: str = "用户",
    predicate: str,
    obj: str,
    importance: float = 0.6,
    updated_at: str = "2026-10-01T00:00:00+00:00",
) -> None:
    await store._store.aput(  # noqa: SLF001
        ("agent:1", "memories"),
        key,
        {
            "kind": "fact",
            "text": f"{subject}{predicate}={obj}",
            "subject": subject,
            "predicate": predicate,
            "object": obj,
            "importance": importance,
            "created_at": updated_at,
            "updated_at": updated_at,
        },
    )


async def test_突然想起不重复本轮已注入():
    """同值、同主题都要排掉——否则只是把「女儿」再念一遍，等于没想起新东西。

    直接测纯函数：`prompt_facts` 自己也会做同主题合并，混在一起测会分不清是谁挡的。
    """
    def fact(predicate: str, obj: str, importance: float = 0.6) -> dict:
        return {
            "kind": "fact", "subject": "用户", "predicate": predicate, "object": obj,
            "text": f"用户{predicate}={obj}", "importance": importance,
            "updated_at": "2026-10-01T00:00:00+00:00",
        }

    injected = [
        fact("对关系的自我定位", "把角色当作赛博女儿", 1.0),
        fact("对女儿的称呼", "乖鱼", 1.0),
    ]
    pool = [
        *injected,
        fact("饮酒习惯", "只象征性喝一两罐啤酒"),
        fact("常住城市", "长春"),
    ]
    cand = store_module._sudden_candidates(
        pool, exclude=injected, min_age_days=0, now=datetime(2026, 11, 24, tzinfo=UTC)
    )
    assert [f["predicate"] for f in cand] == ["饮酒习惯", "常住城市"]


async def test_突然想起跳过一次性状态():
    """“明天中午十一点吃湘味小厨”隔几天翻出来会被当成现在的事，比不注入更糟。"""
    store = _store()
    await _raw_fact(store, "fact-sched", predicate="日程安排", obj="明天中午十一点吃湘味小厨")
    await _raw_fact(store, "fact-sleep", predicate="午后睡眠", obj="下午睡了挺久")
    await _raw_fact(store, "fact-sched2", predicate="起床时间", obj="今天八点起")
    picked = await store.sudden_facts(1, count=5, rate=1.0, min_age_days=0, rng=random.Random(0))
    assert picked == []


async def test_突然想起只要够旧的事实():
    store = _store()
    await _raw_fact(store, "fact-old", predicate="吸烟习惯", obj="不抽烟", updated_at="2026-09-01T00:00:00+00:00")
    await _raw_fact(store, "fact-new", predicate="饮酒习惯", obj="只喝一两罐啤酒",
                    updated_at="2026-11-24T00:00:00+00:00")
    picked = await store.sudden_facts(
        1, count=5, rate=1.0, min_age_days=2, now=datetime(2026, 11, 24, 12, tzinfo=UTC),
        rng=random.Random(0),
    )
    assert [f["predicate"] for f in picked] == ["吸烟习惯"]


async def test_突然想起_关闭与未触发时为空():
    store = _store()
    await _raw_fact(store, "fact-a", predicate="吸烟习惯", obj="不抽烟")
    assert await store.sudden_facts(1, count=0, rate=1.0) == []
    assert await store.sudden_facts(1, count=2, rate=0.0, rng=random.Random(0)) == []


async def test_突然想起_越旧权重越高():
    """权重是纯函数：同 importance 下旧的一天权重更大，且天数有上限不会无穷涨。"""
    now = datetime(2026, 11, 24, tzinfo=UTC)
    old = {"importance": 0.6, "updated_at": "2026-09-01T00:00:00+00:00"}
    new = {"importance": 0.6, "updated_at": "2026-11-20T00:00:00+00:00"}
    assert store_module._sudden_weight(old, now) > store_module._sudden_weight(new, now)
    ancient = {"importance": 0.6, "updated_at": "2020-01-01T00:00:00+00:00"}
    capped = {"importance": 0.6, "updated_at": "2026-01-01T00:00:00+00:00"}
    assert store_module._sudden_weight(ancient, now) == store_module._sudden_weight(capped, now)
