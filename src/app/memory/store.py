"""LangGraph Store 的薄封装——记忆读写的唯一入口。

接缝 5（方案 3.11A#5）：图内节点不访问业务表，记忆读写一律经注入的 Store。
会话隔离（接缝 2）：namespace 只由 agent_id 决定，不掺 session。

M2 起：
- 语义记忆：`search` 带 query 时走向量索引 top-k（见 main.py 注入的 index）；
- 情景记忆：滚动摘要以 key=`summary:{session_id}` 落在同一 namespace（方案 3.10），
  由 `put_summary` / `get_summary` 读写，并在 `search` 中剔除，避免重复占用 prompt 预算。

M6（读侧可见性）：群聊扇出会把**他人**的公屏发言写进本角色 namespace
（标 `visibility="group"` + `speaker_agent_id`）。这类条目的正文是别人的台词，
`search` 不再返回，理由见 `_is_other_group_line`。
"""

import hashlib
import logging
import random
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from langgraph.store.base import BaseStore

from app.memory.namespace import memory_namespace

logger = logging.getLogger(__name__)

SUMMARY_KEY_PREFIX = "summary:"
FACT_PREFIX = "fact:"
FACT_CUR_PREFIX = "fact_cur:"
PROFILE_PREFIX = "profile:"
L2_PORTRAIT_KEY = "l2:portrait"
L2_COUNTER_KEY = "l2:counter"

# V2.3 档案白名单（profile.py 复用同一份定义，避免两处漂移）
_PROFILE_SLOTS = ("称呼", "禁忌", "关系阶段", "重要日期")

# V2.3：这些 kind 不参与语义记忆召回（各有专门注入通道）
_NON_RECALL_KINDS = {"summary", "fact", "fact_cur", "profile", "l2", "l2_counter"}

# 语义召回时按 limit+overscan 取，再剔除摘要等条目，保证过滤后仍尽量凑够 limit。
_SEARCH_OVERSCAN = 10
_MAX_FACTS_PER_AGENT = 200

# 分页扫描事实/条目时的页大小与页数上限（I-17）。
# 页大小取 500：一次 round-trip 拿得动，又远小于“同一 namespace 里的语义记忆条数”，
# 不会像 1000 那样被别的 kind 挤满；页数上限 20 纯粹是防库异常时不退出循环。
_SCAN_PAGE = 500
_SCAN_MAX_PAGES = 20


def utc_now_iso() -> str:
    """UTC ISO8601（V2.3 所有写入的 created_at / updated_at 统一口径）。"""
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True)
class FactWrite:
    fact_key: str
    created: bool  # False = 该 (subject,predicate,object) 已存在（幂等）
    superseded: list[str]  # 被本次取代的旧 fact key（keep_both 模式为空）


# I-16：同一件事会被抽成不同 predicate（"对X的回应" / "对X的态度"），
# `(subject, predicate)` 精确相等的冲突判定看不见它们，两条相反结论能同挂 active。
# 这里只归一「对X的<态度族>」这一族，其余 predicate 原样返回——窄口径，避免误合并。
_ATTITUDE_PREDICATE_RE = re.compile(r"^对(.+?)的?(?:回应|反应|态度|看法|意见|观感)$")


def normalize_predicate(predicate: str) -> str:
    """把近义 predicate 归一到同一 key；认不出就原样返回。"""
    text = str(predicate or "").strip()
    match = _ATTITUDE_PREDICATE_RE.match(text)
    if match:
        return f"对{match.group(1).strip()}的态度"
    return text


def _fact_slot(fact: dict) -> tuple[str, str]:
    """注入去重用的槽位键：(归一的 subject, 归一的 object)。

    只抹掉空白与标点、不做同义归一——「乖女儿」和「乖女儿。」算同一句，
    「乖女儿」和「乖乖」不算。宁可不合并，也不要把两件不同的事并成一件。
    """
    return (_slot_text(fact.get("subject")), _slot_text(fact.get("object") or fact.get("text")))


def _slot_text(value: object) -> str:
    return re.sub(r"[\s，。；、,.;:：!！?？~～…—\"'“”‘’（）()【】\[\]]", "", str(value or ""))


# 判定“同一件事”用的名词词性：名词类 + 专名 + 英文词。
# 只认名词是关键——用字符二元组比对时，`一个`/`基本`/`19`（页码数字）这种
# 也会被当成共同点，实测把「饮酒习惯」和「简历 1 页」并成了一条（2026-11-24）。
_NOUN_FLAGS = ("n", "nz", "nr", "ns", "nt", "eng")

# 这些词本身不指向话题，出现在任何两条里都不该算“同一件事”。
_TOPIC_STOP = frozenset(
    {
        "用户", "角色", "自己", "事情", "问题", "时候", "东西",
        "今天", "明天", "后天", "昨天", "现在", "以后",
        "关系", "态度", "回应", "反应", "称呼", "叫法", "看法", "印象", "状态", "身份",
    }
)

_PSEG = None  # jieba.posseg 惰性加载：词典首次构建约 0.3s，别拖慢不走事实的路径


def _topic_words(text: str) -> frozenset[str]:
    """取一段文字里的“话题词”：分词后只留长度 ≥2 的名词类词。

    确定性纯函数（同输入同输出），不依赖上下文；jieba 词典与词性标注固定，
    因此同一句话在任何进程里切出来的词一致。用于判断两条事实是不是在说同一件事。
    """
    global _PSEG
    if _PSEG is None:
        import jieba.posseg as pseg

        _PSEG = pseg
    return frozenset(
        word
        for word, flag in _PSEG.cut(str(text or ""))
        if len(word) >= 2 and flag.startswith(_NOUN_FLAGS) and word not in _TOPIC_STOP
    )


def _select_for_prompt(facts: list[dict], limit: int) -> list[dict]:
    """注入用的挑选：先排（importance 降序、同分新的在前），再“同值/同主题”合并。

    纯函数，不碰库、不依赖上下文；同一个输入在任何进程里给出同一个输出。
    """
    ceiling = max(0, limit)
    if ceiling <= 0:
        return []
    ordered = sorted(facts, key=lambda f: str(f.get("updated_at") or ""), reverse=True)
    ordered = sorted(ordered, key=lambda f: -float(f.get("importance", 0.5)))

    picked: list[dict] = []
    values: set[tuple[str, str]] = set()
    topics: list[tuple[str, frozenset[str]]] = []
    for fact in ordered:
        subject = str(fact.get("subject") or "")
        slot = _fact_slot(fact)
        if slot[1] and slot in values:
            continue
        words = _topic_words(f"{fact.get('predicate') or ''} {fact.get('object') or ''}")
        if any(s == subject and (w & words) for s, w in topics):
            continue
        picked.append(fact)
        values.add(slot)
        topics.append((subject, words))
        if len(picked) >= ceiling:
            break
    return picked


# 「偶然想起」的候选池（2026-11-24，用户提：top-8 被固定的事占满，想让她偶尔"突然想起"旧事）
#
# 人类不是每轮都把最重要的事背一遍，像人的地方在于突然想起一件很久没提的事。四条硬约束：
#   ① 不跟本轮已注入的重复（同值、同主题都排掉），否则只是把「女儿」再念一遍；
#   ② 不挑**当时的一次性状态**（"明天十一点吃湘味小厨""下午睡了挺久""正在上课"）：隔几天
#      翻出来会被当成现在的事，比不注入更糟。判据是 predicate + object 里出现相对时间词——
#      只看 object 不够，实测 "用户明天开组会=要开组会，觉得坏"、"用户今晚在做的事=一直在弄事情"
#      这两条相对时间全写在 predicate 里；
#   ③ 不挑**关于她自己能力的旧结论**：能力会过期（"功能需求=读PDF"，PDF 支持 11-05 就删了），
#      翻出来她会照着旧结论说自己还能干；
#   ④ 越久没更新越容易被想起，但 importance 仍参与权重，避免专挑边角料。
_SUDDEN_TRANSIENT = (
    "今天", "明天", "后天", "昨天", "前天", "今晚", "昨晚", "刚才", "刚刚", "现在",
    "这会儿", "这周", "下周", "上周", "周末", "下午", "上午", "中午", "晚上", "凌晨",
    "一会儿", "等下", "待会", "马上", "已经", "正在", "当前", "近期", "最近", "目前",
    "当时", "打算", "计划", "准备", "在做", "本学期", "这学期",
)

# 能力类 predicate：这条通道只给"旧事"，不给"旧能力"
_SUDDEN_BLOCKED_PREDICATES = ("功能", "需求", "能力", "支持", "接口", "工具", "能否")

# 这些词一进她的嘴就会暴露"记忆/系统"这层东西，或者把半截链接念出来
_SUDDEN_BLOCKED_TEXT = ("记忆", "上下文", "提示词", "模型", "系统", "接口", "脚本", "代码", "http", "链接")

# 权重：(1 + 天数/20，上限 +6) × (0.5 + importance)。
# 一条 40 天没动、importance 0.6 的旧事 ≈ 3.0×1.1；今天刚写的同等事实 ≈ 1.0×1.1。
_SUDDEN_AGE_CAP_DAYS = 120.0
_SUDDEN_WEIGHT_HALFLIFE = 20.0


def _age_days(fact: dict, now: datetime) -> float | None:
    """距上次更新多少天；时间读不出来返回 None（按"很旧"处理）。"""
    raw = str(fact.get("updated_at") or fact.get("created_at") or "")
    if not raw:
        return None
    try:
        stamp = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    return max(0.0, (now - stamp).total_seconds() / 86400.0)


def _sudden_candidates(
    facts: list[dict],
    *,
    exclude: list[dict],
    min_age_days: float,
    now: datetime,
    subjects: tuple[str, ...] = ("用户",),
) -> list[dict]:
    """纯函数：从全量事实里挑出"可以拿来突然想起"的候选，按占位强弱排序。

    只取 `subjects` 里的条目（默认只有「用户」）：这条通道的口气是"你之前不是说…"，
    说的是他以前讲过的事。她自己的属性（蓝发、专武、道晚安用语）本来就常驻在档案和人设里，
    再"突然想起"一次只会显得奇怪；而她自己的能力类旧结论（"功能需求=读PDF"）翻出来会让她
    照着过期设定说自己还能干，两类都不要。

    排序口径与 `_select_for_prompt` 一致（importance 降序、同分新的在前），
    这样同一个话题被多条近义条目表达时，留下的是最有分量那条。
    """
    wanted = tuple(subjects)
    used_values: set[tuple[str, str]] = set()
    used_topics: list[tuple[str, frozenset[str]]] = []
    for fact in exclude:
        used_values.add(_fact_slot(fact))
        used_topics.append(
            (
                str(fact.get("subject") or ""),
                _topic_words(f"{fact.get('predicate') or ''} {fact.get('object') or ''}"),
            )
        )

    ordered = sorted(facts, key=lambda f: str(f.get("updated_at") or ""), reverse=True)
    ordered = sorted(ordered, key=lambda f: -float(f.get("importance", 0.5)))

    picked: list[dict] = []
    seen_topics: list[tuple[str, frozenset[str]]] = []
    for fact in ordered:
        subject = str(fact.get("subject") or "")
        if subject not in wanted:
            continue
        slot = _fact_slot(fact)
        if slot[1] and slot in used_values:
            continue
        obj = str(fact.get("object") or "")
        predicate = str(fact.get("predicate") or "")
        # 信息量下限：predicate + object 合计不足 5 个字的多半是"活动=五排"这类碎条，
        # 单独拎出来读不懂。按合计算而不是只看 object，是为了不误杀"玩的游戏=原神"。
        if len(_slot_text(predicate)) + len(_slot_text(obj)) < 5:
            continue
        if any(word in f"{predicate} {obj}" for word in _SUDDEN_TRANSIENT):
            continue
        if any(word in predicate for word in _SUDDEN_BLOCKED_PREDICATES):
            continue
        if any(word in f"{predicate} {obj}" for word in _SUDDEN_BLOCKED_TEXT):
            continue
        # 括号没闭合的多半是被截断的半句话（"简历.pdf（1页1893字"），念出来像卡壳
        if obj.count("（") != obj.count("）") or obj.count("(") != obj.count(")"):
            continue
        words = _topic_words(f"{predicate} {obj}")
        # 抽不出名词的多半是"论文答辩状态=已彻底结束"这类纯状态句：既没有可聊的由头，
        # 也躲不开同主题去重，索性不进池。
        if not words:
            continue
        if any(s == subject and (w & words) for s, w in used_topics):
            continue
        if any(s == subject and (w & words) for s, w in seen_topics):
            continue
        age = _age_days(fact, now)
        if age is not None and age < min_age_days:
            continue
        picked.append(fact)
        seen_topics.append((subject, words))
    return picked


def _sudden_weight(fact: dict, now: datetime) -> float:
    age = _age_days(fact, now)
    days = _SUDDEN_AGE_CAP_DAYS if age is None else min(age, _SUDDEN_AGE_CAP_DAYS)
    return (1.0 + days / _SUDDEN_WEIGHT_HALFLIFE) * (0.5 + float(fact.get("importance", 0.5)))


def _fact_key(agent_id: int | str, subject: str, predicate: str, obj: str) -> str:
    digest = hashlib.sha1(f"{agent_id}|{subject}|{predicate}|{obj}".encode("utf-8")).hexdigest()
    return f"{FACT_PREFIX}{digest[:24]}"


def _fact_cur_key(agent_id: int | str, subject: str, predicate: str) -> str:
    # 归一后的 predicate 才算「同一个槽」：近义写法才能互相取代（I-16）
    digest = hashlib.sha1(
        f"{agent_id}|{subject}|{normalize_predicate(predicate)}".encode("utf-8")
    ).hexdigest()
    return f"{FACT_CUR_PREFIX}{digest[:24]}"


def _profile_key(slot: str) -> str:
    return f"{PROFILE_PREFIX}{slot}"


def _is_other_group_line(value: dict, agent_id: int | str) -> bool:
    """是否为「群里他人公屏发言」的扇出副本？

    群聊扇出（`GroupService._fanout`）把每位成员的公屏发言写进其余成员各自的
    namespace（`visibility="group"`、`speaker_agent_id=发言人`）。这类条目正文是别人
    的台词，一旦混进 `【你记得的相关信息】`（compose_prompt）就会被模型当成"自己记
    得/说过的话"照抄，实测两名角色输出一字不差的重复回复并出现身份混淆。
    他人发言的可见性由**可归属**的渠道负责：本轮逐条注入（supervisor，带 `【角色名】`
    前缀）+ 群聊快照历史；语义召回只放本人的条目。
    """
    if value.get("visibility") != "group":
        return False
    speaker = value.get("speaker_agent_id")
    if speaker is None:
        return False  # 用户发言（无发言人）对所有成员都算"我收到的消息"，保留
    return str(speaker) != str(agent_id)


def _memory_key(agent_id: int | str, content: str) -> str:
    """以 (agent_id, content) 为单位生成稳定 key（接缝 4）。"""
    digest = hashlib.sha1(f"{agent_id}:{content}".encode("utf-8")).hexdigest()
    return digest[:32]


def _summary_key(session_id: int | str) -> str:
    """摘要 key 形如 summary:{session_id}（方案 3.10）：同会话重复摘要覆盖同一条。"""
    return f"{SUMMARY_KEY_PREFIX}{session_id}"


class MemoryStore:
    """封装 LangGraph Store，对外只暴露记忆语义。"""

    def __init__(self, store: BaseStore, *, fact_limit: int | None = None) -> None:
        self._store = store
        # 契约 §1.3#10：每 agent 事实上限可配（默认 200；延迟解析以便测试/配置覆盖）
        self._fact_limit = max(1, int(fact_limit if fact_limit is not None else _MAX_FACTS_PER_AGENT))

    async def put(
        self, agent_id: int | str, content: str, *, kind: str = "memory", **metadata: object
    ) -> None:
        """写入一条记忆，粒度 = (agent_id, content)。

        同一句话被另一个角色又写一遍时不改发言人（2026-11-27）：她偶尔会把他以前的
        原话原样当回复发出去，落库时会命中同一条 key 并把 `role` 从 user 改成
        assistant——于是「他说过」变成「你说过」，下一轮她自己都信这是她说的。
        先说的算谁的；`created_at` 同理保留，避免复读把旧事刷成新事。
        """
        ns = memory_namespace(agent_id)
        key = _memory_key(agent_id, content)
        value: dict[str, object] = {"text": content, "kind": kind, **metadata}
        existing = await self._store.aget(ns, key)
        if existing is not None:
            old = dict(existing.value or {})
            new_role = value.get("role")
            old_role = old.get("role")
            if new_role and old_role and new_role != old_role:
                value["role"] = old_role
                value["echoed_by"] = new_role  # 留痕：这句曾被对方复读
            if old.get("created_at") and not value.get("created_at"):
                value["created_at"] = old["created_at"]
        await self._store.aput(ns, key, value)

    async def put_summary(self, agent_id: int | str, session_id: int | str, text: str) -> None:
        """写入/覆盖该会话的滚动摘要（同 namespace，摘要文本同样会被向量化）。"""
        ns = memory_namespace(agent_id)
        await self._store.aput(ns, _summary_key(session_id), {"text": text, "kind": "summary"})

    async def get_summary(self, agent_id: int | str, session_id: int | str) -> str:
        """读取该会话的滚动摘要，无则返回空串。"""
        ns = memory_namespace(agent_id)
        item = await self._store.aget(ns, _summary_key(session_id))
        if item is None:
            return ""
        return str(item.value.get("text", ""))

    async def search(
        self, agent_id: int | str, query: str | None = None, limit: int = 5
    ) -> list[str]:
        """召回该角色的语义记忆文本。

        剔除三类条目：摘要（单独注入，方案 3.10）、V2.3 的 facts/profile/L2/计数器
        （各有专门注入通道）、**群内他人发言**的扇出副本（见 `_is_other_group_line`），
        以及已失效事实（`superseded_at` 非空）。
        返回类型与既有语义不变（`list[str]`），`golden.memory_hit_rate` 依赖它。
        """
        ns = memory_namespace(agent_id)
        items = await self._store.asearch(ns, query=query, limit=limit + _SEARCH_OVERSCAN)
        out: list[str] = []
        for item in items:
            value = item.value
            if not self._recallable(value, agent_id):
                continue
            text = value.get("text")
            if text:
                out.append(str(text))
            if len(out) >= limit:
                break
        return out

    @staticmethod
    def _recallable(value: dict, agent_id: int | str) -> bool:
        """是否可作为语义记忆候选（V2.3 统一过滤规则）。"""
        if value.get("kind") in _NON_RECALL_KINDS:
            return False
        if _is_other_group_line(value, agent_id):
            return False
        if value.get("superseded_at") is not None:
            return False
        return True

    async def search_scored(
        self, agent_id: int | str, *, query: str, limit: int = 5, overscan: int = 50
    ) -> list[dict]:
        """返回候选（含 cos / created_at / importance），供应用层加权重排。

        过滤规则同 `search`（kind → 群聊他人发言 → superseded）；候选最多 `overscan` 条。
        `score` 直接取 Store 的 cosine similarity（LangGraph 的 InMemory/Postgres 后端
        均返回 `1 - distance`，本类不做二次换算）。
        """
        ns = memory_namespace(agent_id)
        items = await self._store.asearch(ns, query=query, limit=max(limit, overscan) + _SEARCH_OVERSCAN)
        out: list[dict] = []
        for item in items:
            value = dict(item.value or {})
            if not self._recallable(value, agent_id):
                continue
            text = value.get("text")
            if not text:
                continue
            out.append(
                {
                    "key": item.key,
                    "text": str(text),
                    "role": value.get("role"),
                    "kind": value.get("kind", "memory"),
                    "score": item.score,
                    "importance": float(value.get("importance", 0.5)),
                    "created_at": value.get("created_at")
                    or (item.created_at.isoformat() if item.created_at else None),
                    "updated_at": value.get("updated_at")
                    or (item.updated_at.isoformat() if item.updated_at else None),
                }
            )
            if len(out) >= overscan:
                break
        return out

    # ------------------------------------------------------------------
    # V2.3 事实（fact / fact_cur）
    # ------------------------------------------------------------------
    async def put_fact(
        self,
        agent_id: int | str,
        *,
        subject: str,
        predicate: str,
        obj: str,
        importance: float = 0.5,
        confidence: float = 0.9,
        source_message_id: str | None = None,
        turn_id: str = "",
        mode: Literal["overwrite", "keep_both_with_note"] = "overwrite",
    ) -> FactWrite:
        """写入一条事实；同 (subject, predicate) 的新 object 按 mode 处理冲突。"""
        ns = memory_namespace(agent_id)
        now = utc_now_iso()
        fact_key = _fact_key(agent_id, subject, predicate, obj)
        cur_key = _fact_cur_key(agent_id, subject, predicate)
        existing = await self._store.aget(ns, fact_key)
        cur = await self._store.aget(ns, cur_key)
        cur_value = dict(cur.value or {}) if cur is not None else {}
        old_key = cur_value.get("fact_key")
        has_conflict = bool(old_key and old_key != fact_key)

        if existing is not None:
            # 幂等：同三元组已存在。若此前被失效、现在又被重新主张，则恢复为 active。
            if existing.value.get("superseded_at") is None:
                return FactWrite(fact_key=fact_key, created=False, superseded=[])
            superseded: list[str] = []
            if has_conflict and mode == "overwrite":
                old = await self._store.aget(ns, old_key)
                if old is not None and old.value.get("superseded_at") is None:
                    await self._store.aput(
                        ns, old_key, {**old.value, "superseded_at": now, "updated_at": now}
                    )
                    superseded.append(old_key)
            await self._store.aput(
                ns, fact_key, {**existing.value, "superseded_at": None, "updated_at": now}
            )
            await self._store.aput(
                ns,
                cur_key,
                {
                    "kind": "fact_cur",
                    "fact_key": fact_key,
                    "object": obj,
                    "supersedes": old_key if has_conflict else None,
                    "updated_at": now,
                },
            )
            return FactWrite(fact_key=fact_key, created=False, superseded=superseded)

        superseded = []
        if has_conflict and mode == "overwrite":
            old = await self._store.aget(ns, old_key)
            if old is not None and old.value.get("superseded_at") is None:
                await self._store.aput(
                    ns, old_key, {**old.value, "superseded_at": now, "updated_at": now}
                )
                superseded.append(old_key)

        await self._store.aput(
            ns,
            fact_key,
            {
                "text": f"{subject}{predicate}={obj}",
                "kind": "fact",
                "subject": subject,
                "predicate": predicate,
                "object": obj,
                "importance": float(importance),
                "confidence": float(confidence),
                "source_message_id": source_message_id,
                "turn_id": turn_id,
                "superseded_at": None,
                "supersedes": old_key if has_conflict else None,
                "created_at": now,
                "updated_at": now,
            },
        )
        await self._store.aput(
            ns,
            cur_key,
            {
                "kind": "fact_cur",
                "fact_key": fact_key,
                "object": obj,
                "supersedes": old_key if has_conflict else None,
                "updated_at": now,
            },
        )
        await self._trim_facts(agent_id)
        return FactWrite(fact_key=fact_key, created=True, superseded=superseded)

    async def stats(self, agent_id: int | str) -> dict[str, int]:
        """C-03 观察（§2.1-14）：namespace 条目 / 未失效事实 / profile 槽位。

        改走分页扫描（I-17）：原来单次 `asearch(limit=1000)` 封顶，`facts` 会把
        “抽样内看到几条”当成“一共有几条”（实测 648 条 active 报成几十条）。
        调用方（retrieve_memory）只在 `TRACE_MEMORY_STATS=true` 时走这里，
        分页带来的额外 round-trip 只在调试时发生。
        """
        facts = 0
        profile_slots = 0
        items = await self._scan(agent_id)
        for _, value in items:
            kind = value.get("kind")
            if kind == "fact" and value.get("superseded_at") is None:
                facts += 1
            elif kind == "profile":
                profile_slots += 1
        return {
            "namespace_entries": len(items),
            "facts": facts,
            "profile_slots": profile_slots,
        }

    async def current_facts(self, agent_id: int | str, *, limit: int = 20) -> list[dict]:
        """未失效事实，importance 降序、同分时**新的优先**。

        这是“当前生效事实”的忠实读法：不去重、不合并，`/memory/state` 靠它报总数，
        `render_facts` 靠同一 `(subject, predicate)` 的多条渲染「（你以前说 X）」。
        喂 prompt 请用 `prompt_facts`（那个会去重）。

        排序修过一处（2026-11-24）：原来 key 里 `str(updated_at)` 是升序，**同分时取到
        最旧的那条**——实测「角色与用户的关系=被用户认作女儿」（10-25）把她 11-23 的
        「反问叫谁乖女儿，未接受」挤在最前面，而后者才是当前口径。现在先按 updated_at
        降序排，再用稳定排序按 importance 降序，同分即“新的在前”。
        """
        ceiling = max(0, limit)
        if ceiling == 0:
            return []
        facts = await self._all_facts(agent_id)
        facts.sort(key=lambda f: str(f.get("updated_at") or ""), reverse=True)
        facts.sort(key=lambda f: -float(f.get("importance", 0.5)))
        return facts[:ceiling]

    async def prompt_facts(self, agent_id: int | str, *, limit: int = 8) -> list[dict]:
        """喂 prompt 的那一份：三重去重后取前 `limit` 条（2026-11-24）。

        1. **同值**（`_fact_slot`）：同 subject + 同值只留一条。抽取器每轮独立工作，
           「用户称呼角色」「对角色称呼」「对角色使用的亲昵称呼」都指向「乖女儿」，
           `(subject, predicate)` 冲突判定认不出它们是同一件事。
        2. **同主题**（`_topic_words`）：同 subject 且共享同一个名词的一条就够。
           实测 200 条 active 里有 29 条带「女儿」，不合并时 8 个配额被这一类占掉 5 个。
        3. 只跟**组头**比、不并锚点：并锚点会链式吞并，实测「女儿」组会因为一条
           「乖女儿晚安喵」把「晚安」「游戏」也吸进来，最后 21 条并成一组。

        合并的代价是“同主题里的另一条这轮不出现”，它仍在库里，排序一变下一轮就可能出来。
        """
        return _select_for_prompt(await self._all_facts(agent_id), limit)

    async def sudden_facts(
        self,
        agent_id: int | str,
        *,
        exclude: list[dict] | tuple[dict, ...] = (),
        count: int = 2,
        rate: float = 1.0,
        min_age_days: float = 2.0,
        rng: random.Random | None = None,
        now: datetime | None = None,
    ) -> list[dict]:
        """挑 1~`count` 条「本轮没排进 top-N 的旧事」，供渲染成「忽然想起来的」。

        为什么不是"把 top-8 扩到 12"：多出来的名额照样被同一批最高分占着（实测第 9~18 名
        全是「女儿」的五六种写法），扩窗只加长同一段复读。真正像人的做法是**另开一条窄通道**：
        每轮最多两条、且必须是本轮没提过的旧事。

        - `rate`：本轮要不要想起（默认 0.5，一半的轮次有）。全轮注入会让"想起"变成新的固定节目。
        - `min_age_days`：至少这么久没更新过才算"旧事"，避免把今天刚说的事当回忆。
        - `rng`：注入随机源，测试传 `random.Random(0)` 就有确定结果。

        候选筛选见 `_sudden_candidates`（纯函数），权重见 `_sudden_weight`。
        """
        if count <= 0:
            return []
        picker = rng or random.Random()
        if rate < 1.0 and picker.random() >= rate:
            return []
        pool = _sudden_candidates(
            await self._all_facts(agent_id),
            exclude=list(exclude),
            min_age_days=min_age_days,
            now=now or datetime.now(UTC),
        )
        if not pool:
            return []

        picked: list[dict] = []
        for _ in range(min(count, len(pool))):
            weights = [_sudden_weight(fact, now or datetime.now(UTC)) for fact in pool]
            total = sum(weights)
            if total <= 0:
                break
            # 加权抽一条（不用 random.choices，是为了不依赖 Python 版本对浮点累加的实现细节，
            # 也让测试里的随机序列可复现）
            mark = picker.random() * total
            acc = 0.0
            index = len(pool) - 1
            for i, weight in enumerate(weights):
                acc += weight
                if mark <= acc:
                    index = i
                    break
            picked.append(pool.pop(index))
        return picked

    async def _scan(self, agent_id: int | str, kind: str | None = None) -> list[tuple[str, dict]]:
        """分页扫完整个 namespace（可按 `kind` 过滤），返回 (key, value)。

        2026-11-24 修（I-17）：原来这里只有一句 `asearch(ns, limit=1000)`。同一个
        namespace 里除了 facts，还压着 2600+ 条语义记忆和一堆 fact_cur/profile，
        单次扫描看到的只是其中一部分，于是两件事同时出错：

        ① `current_facts` 算出来的“top-8”是**抽样内**的最高分，不是全局最高分。
           实测：全局 1.0 的「用户职业身份=职业选手」没进返回，0.6 的「用户习惯定闹钟」
           反而进了。
        ② `_trim_facts` 数出来的条数永远小于上限，`len(facts) <= fact_limit` 恒成立，
           淘汰等于没跑（实测 active 648 条，上限写的是 200）。

        改法两条并用：`filter={"kind": ...}` 让库自己过滤（Postgres 侧是
        `value->'kind' = ...`，内存侧同样支持），再按 `offset` 翻页到不满一页为止。
        不按 kind 过滤时也能用（`stats` 数总条目）。
        """
        ns = memory_namespace(agent_id)
        page = _SCAN_PAGE
        out: list[tuple[str, dict]] = []
        seen: set[str] = set()
        offset = 0
        for _ in range(_SCAN_MAX_PAGES):
            kwargs: dict = {"limit": page, "offset": offset}
            if kind is not None:
                kwargs["filter"] = {"kind": kind}
            items = await self._store.asearch(ns, **kwargs)
            for item in items:
                if item.key in seen:
                    continue
                seen.add(item.key)
                out.append((item.key, dict(item.value or {})))
            if len(items) < page:
                break
            offset += page
        return out

    async def _all_facts(self, agent_id: int | str) -> list[dict]:
        """未失效事实（全量，不受扫描上限影响）。"""
        facts: list[dict] = []
        for key, value in await self._scan(agent_id, "fact"):
            if value.get("superseded_at") is not None:
                continue
            value["key"] = key
            facts.append(value)
        return facts

    async def _trim_facts(self, agent_id: int | str) -> None:
        """事实数 > `fact_limit` 时淘汰：**先删 superseded（审计），active 永远优先保留**。

        排序键第一维 `superseded_at is not None` → 已失效条目排在前面（先出局）；
        只有在 active 自身就超过上限时，才按 importance / updated_at 淘汰最弱的 active。
        这样同一 (subject, predicate) 反复改口时不会把 active 饿死。

        取数走 `_scan`（kind 过滤 + 分页）：原来那句 `asearch(ns, limit=1000)` 会被同
        namespace 的语义记忆挤掉大半，数出来的条数永远不到上限，等于不淘汰（I-17）。

        淘汰时连带删掉指向该条的 `fact_cur`（2026-11-24）：fact 没了，指针就只剩误导，
        还会在白名单外白占 namespace。上一轮 720→200 的裁剪留下 447 条这种空指针。
        只在 `fact_cur.fact_key` 正好等于被删的这条时才删——否则那是「同一槽位更新的那条」。
        """
        ns = memory_namespace(agent_id)
        facts = await self._scan(agent_id, "fact")
        if len(facts) <= self._fact_limit:
            return
        facts.sort(
            key=lambda pair: (
                0 if pair[1].get("superseded_at") is not None else 1,
                float(pair[1].get("importance", 0.5)),
                str(pair[1].get("updated_at") or ""),
                pair[0],
            )
        )
        for key, value in facts[: len(facts) - self._fact_limit]:
            await self._store.adelete(ns, key)
            subject = str(value.get("subject") or "")
            predicate = str(value.get("predicate") or "")
            if not (subject and predicate):
                continue
            cur_key = _fact_cur_key(agent_id, subject, predicate)
            cur = await self._store.aget(ns, cur_key)
            if cur is not None and dict(cur.value or {}).get("fact_key") == key:
                await self._store.adelete(ns, cur_key)

    # ------------------------------------------------------------------
    # V2.3 档案（profile）
    # ------------------------------------------------------------------
    async def put_profile(self, agent_id: int | str, slot: str, value: str) -> None:
        """写入/覆盖一个白名单槽位；空串视为清除该槽位。"""
        if slot not in _PROFILE_SLOTS:
            raise ValueError(f"非法 profile 槽位：{slot!r}")
        ns = memory_namespace(agent_id)
        text = (value or "").strip()
        if not text:
            await self._store.adelete(ns, _profile_key(slot))
            return
        await self._store.aput(
            ns,
            _profile_key(slot),
            {"kind": "profile", "text": text, "slot": slot, "updated_at": utc_now_iso()},
        )

    async def get_profile(self, agent_id: int | str) -> dict[str, str]:
        """读取 4 个白名单槽位；缺失的键不出现。"""
        ns = memory_namespace(agent_id)
        out: dict[str, str] = {}
        for slot in _PROFILE_SLOTS:
            item = await self._store.aget(ns, _profile_key(slot))
            if item is not None:
                text = str(item.value.get("text", "")).strip()
                if text:
                    out[slot] = text
        return out

    # ------------------------------------------------------------------
    # V2.3 L2 关系档案（按 agent，不掺 session）
    # ------------------------------------------------------------------
    async def put_l2(self, agent_id: int | str, text: str) -> None:
        ns = memory_namespace(agent_id)
        await self._store.aput(
            ns, L2_PORTRAIT_KEY, {"kind": "l2", "text": text, "updated_at": utc_now_iso()}
        )

    async def get_l2(self, agent_id: int | str) -> str:
        ns = memory_namespace(agent_id)
        item = await self._store.aget(ns, L2_PORTRAIT_KEY)
        if item is None:
            return ""
        return str(item.value.get("text", ""))

    async def bump_l2_counter(self, agent_id: int | str) -> int:
        """L1 合并计数 +1，返回新值（不存在则从 0 起）。"""
        ns = memory_namespace(agent_id)
        item = await self._store.aget(ns, L2_COUNTER_KEY)
        merges = int((item.value or {}).get("merges", 0)) if item is not None else 0
        merges += 1
        await self._store.aput(
            ns,
            L2_COUNTER_KEY,
            {"kind": "l2_counter", "merges": merges, "updated_at": utc_now_iso()},
        )
        return merges

    async def get_l2_counter(self, agent_id: int | str) -> int:
        ns = memory_namespace(agent_id)
        item = await self._store.aget(ns, L2_COUNTER_KEY)
        if item is None:
            return 0
        return int(item.value.get("merges", 0))

    async def reset_l2_counter(self, agent_id: int | str) -> None:
        """L2 合成成功后归零（失败时不调用）。"""
        ns = memory_namespace(agent_id)
        await self._store.aput(
            ns,
            L2_COUNTER_KEY,
            {"kind": "l2_counter", "merges": 0, "updated_at": utc_now_iso()},
        )

    async def delete(self, agent_id: int | str, content: str) -> bool:
        """按内容精确删除一条语义记忆（撤回消息时用；不影响该角色其余记忆）。

        key 由 (agent_id, content) 决定，故只删属于该内容的条目。
        M2：返回是否真的存在并删除（既有调用方忽略返回值，语义不变）。
        """
        ns = memory_namespace(agent_id)
        key = _memory_key(agent_id, content)
        item = await self._store.aget(ns, key)
        if item is None:
            return False
        await self._store.adelete(ns, key)
        return True

    async def count_entries(self, agent_id: int | str, *, page_size: int = 1000) -> int:
        """统计该 agent namespace 的全部条目数（分页 `asearch`，不受单次 1000 封顶）。

        `stats()` 的 `namespace_entries` 用单次 `asearch(limit=1000)` 封顶，
        M2 `GET /memory/state` 需要真实总数，故单独分页统计。
        """
        ns = memory_namespace(agent_id)
        size = max(1, int(page_size))
        total = 0
        offset = 0
        while True:
            items = await self._store.asearch(ns, limit=size, offset=offset)
            if not items:
                break
            total += len(items)
            offset += len(items)
        return total

    async def delete_all(self, agent_id: int | str) -> None:
        """清空该角色的整个 namespace（语义记忆 + 全部会话摘要）。

        用于删除角色时的级联清理；向量随 store_vectors 的 ON DELETE CASCADE 一并删除。
        """
        ns = memory_namespace(agent_id)
        # 单次 asearch 有 limit 上限（默认最多 1000 条），必须分页循环删至空，
        # 否则条目超过上限时会残留（实测 1005 条 → 残留 5 条）。
        while True:
            items = await self._store.asearch(ns, limit=1000)
            if not items:
                break
            for item in items:
                await self._store.adelete(item.namespace, item.key)

    async def delete_summary(self, agent_id: int | str, session_id: int | str) -> None:
        """删除某会话的滚动摘要（删除会话时调用；语义记忆属角色，不在此删）。"""
        ns = memory_namespace(agent_id)
        await self._store.adelete(ns, _summary_key(session_id))
