"""节点：从该角色 namespace 召回语义记忆，并取出本会话滚动摘要 + V2.3 三段。

M2：以本轮最后一条用户消息为 query 做 top-k 向量召回（方案 3.2 语义记忆）；
摘要（方案 3.10）单独取出，供 compose_prompt 高优先级注入。

V2.3（§2.9）：`memory_extract_enabled` 为真时额外取 profile / prompt_facts / L2，
并改用加权召回（`memory_weighted_recall=false` 时退化为纯余弦）。
开关关闭时不取、不做任何额外调用，行为与 V2.2 完全一致。
"""

import logging
import random
from datetime import datetime

from langchain_core.messages import HumanMessage

from app.agents.state import RolePlayState
from app.memory.address import sanitize_address
from app.memory.retriever import retrieve, retrieve_weighted
from app.memory.store import MemoryStore
from app.observability.trace import current_trace

logger = logging.getLogger(__name__)


def _latest_user_query(messages: list) -> str | None:
    """取本轮最后一条用户消息作为检索 query；无则返回 None（退化为列表召回）。"""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            text = str(m.content).strip()
            if text:
                return text
    return None


async def retrieve_memory(
    state: RolePlayState,
    memory_store: MemoryStore,
    *,
    limit: int = 5,
    extract_enabled: bool = False,
    weighted: bool = True,
    profile_enabled: bool = True,
    l2_enabled: bool = True,
    w_cosine: float = 0.6,
    w_recency: float = 0.25,
    w_importance: float = 0.15,
    halflife_days: float = 14.0,
    overscan: int = 50,
    sudden_count: int = 0,
    sudden_rate: float = 0.0,
    sudden_min_age_days: float = 2.0,
    sudden_rng: random.Random | None = None,
    now: datetime | None = None,
    debug: bool = False,
) -> dict:
    """召回记忆；`now`/`debug` 为 M2 加性参数，图内调用不传，行为与 M1 一致。

    `sudden_*`（2026-11-24）：关掉时（默认 0）完全不多跑一次全量扫描，图内行为不变；
    只有 `/memory/context` 那条链路按配置开——它要多给桥一段【忽然想起来的】。
    """
    messages = state.get("messages", [])
    query = _latest_user_query(messages)
    # R3：session 范围会话使用独立 memory_key；群聊/后台缺省回退角色级。
    memory_key = state.get("memory_key") or state["agent_id"]

    result: dict = {}
    debug_out: dict | None = {"pool": 0, "top": []} if debug else None
    if extract_enabled:
        recalled = await retrieve_weighted(
            memory_store,
            memory_key,
            query=query,
            limit=limit,
            overscan=overscan,
            w_cosine=w_cosine if weighted else 1.0,
            w_recency=w_recency if weighted else 0.0,
            w_importance=w_importance if weighted else 0.0,
            halflife_days=halflife_days,
            now=now,
            debug_out=debug_out,
        )
        result["recalled_memories"] = recalled
        facts = await memory_store.prompt_facts(memory_key, limit=8)
        profile = await memory_store.get_profile(memory_key) if profile_enabled else {}
        result["recalled_facts"] = facts
        # 2026-11-24：top-8 之外另挑 1~2 条旧事（"忽然想起来"），不改 top-8 本身的挑选。
        # 这条通道是锦上添花：它要多跑一次全量扫描，扫描失败就当这轮没想起来，
        # 绝不能因为"多想一件旧事"把整个 context 打成错误——那样桥会降级成完全失忆（I-12）。
        if sudden_count > 0:
            try:
                result["sudden_facts"] = await memory_store.sudden_facts(
                    memory_key,
                    exclude=facts,
                    count=sudden_count,
                    rate=sudden_rate,
                    min_age_days=sudden_min_age_days,
                    rng=sudden_rng,
                    now=now,
                )
            except Exception as exc:  # noqa: BLE001 - 旁路通道不得影响主流程
                logger.warning("sudden_facts 挑选失败（已忽略，本轮不注入旧事）：%s", exc)
                result["sudden_facts"] = []
        result["user_profile"] = profile
        # I-16：库里已存反的称呼句在渲染层按档案纠正（不改库），/chat 与桥走同一段代码
        l2 = (await memory_store.get_l2(memory_key)) if l2_enabled else ""
        result["l2_portrait"] = sanitize_address(l2, profile, facts)
    else:
        result["recalled_memories"] = await retrieve(memory_store, memory_key, query=query, limit=limit)

    summary = await memory_store.get_summary(memory_key, state["session_id"])
    result["summary"] = sanitize_address(
        summary, result.get("user_profile") or {}, result.get("recalled_facts") or []
    )
    if debug:
        result["recalled_debug"] = debug_out or {"pool": 0, "top": []}
    # V2.4：只记录召回条数；lore 由 retrieve_lore 补全
    recorder = current_trace()
    if recorder is not None:
        recorder.memory_count(len(result.get("recalled_memories") or []))
        # C-03 观察项：默认关闭，开启时每轮多一次全量分页扫描（I-17 后按 kind 翻页）；失败 fail-open
        if _memory_stats_enabled():
            try:
                stats = await memory_store.stats(memory_key)
            except Exception as exc:  # noqa: BLE001 - 旁路统计不得影响主流程
                logger.warning("trace memory_stats 统计失败（已忽略）：%s", exc)
            else:
                recorder.memory_snapshot(**stats)
    return result


def _memory_stats_enabled() -> bool:
    try:
        from app.config import get_settings

        return bool(get_settings().trace_memory_stats)
    except Exception:  # noqa: BLE001 - 配置不可读时按关闭处理
        return False
