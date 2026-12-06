"""称呼方向归一（I-16）。

LLM 合成 L2/摘要时，称呼的**方向**会漂：2026-11-01 的 L2 还是「用户称"主人"，叫小鱼
"乖女儿"」，11-19 渐进重合成后变成「用户称"主人""乖女儿"」——把她叫他的"主人"安到了
他头上，而这段每轮都进 prompt。

profile 是称呼的唯一权威（`称呼` / `关系阶段`）。本模块只做两件事：

1. `learn_address_terms()`：从 profile + facts 里学出「谁叫谁什么」两张词表；
2. `fix_address_direction()`：把方向写反的**引号称呼句**按词表翻回来。

改法极其保守：只在「词表能确定方向」时才动；词表里没有的词、两边共用的词、没有引号的
散文一律原样返回。宁可漏改，也不误伤正确的记忆（用户 2026-11-24 明确要求）。
"""

from __future__ import annotations

import re

__all__ = [
    "address_terms",
    "fix_address_direction",
    "sanitize_address",
]

# 引号内的称呼最多这么长；超出当普通句子，不当称呼
_TERM_MAX = 12
_TERM_PATTERN = rf"[“\"「][^”\"」]{{1,{_TERM_MAX}}}[”\"」]"

# 只认「用户 / 角色」两种主语：L2 与摘要统一用这两个词，他/她的指代太含糊，不动。
_CLAUSE_RE = re.compile(
    rf"(?P<who>用户|角色)"
    rf"(?P<verb>以|用|称|称呼|叫|喊)"
    rf"(?P<recipient>用户|角色)?"
    rf"(?P<terms>{_TERM_PATTERN}(?:[、，/和与或\s]*{_TERM_PATTERN})*)"
    rf"(?:(?P<tail>相称|相呼|称呼)(?P<after>用户|角色)?)?"
)

_QUOTED_RE = re.compile(_TERM_PATTERN)

# 档案里「角色以"主人"称呼用户」这一句，用来学「她叫他什么」
_ROLE_CALLS_RE = re.compile(
    r"角色[^，。；]{0,6}?(?:以|称|叫|喊)[“\"「]?([^”\"」，。；、]{1,%d})[”\"」]?"
    r"(?:称呼|相称|相呼)?用户" % _TERM_MAX
)

# facts 里「角色对乖女儿称呼的回应」→ 说明「他叫她『乖女儿』」
_FACT_TERM_RE = re.compile(r"^对(.{1,%d}?)的?(?:称呼|叫法)" % _TERM_MAX)


def _clean(term: str) -> str:
    return str(term or "").strip().strip("“”\"「」").strip()


def address_terms(
    profile: dict[str, str] | None, facts: list[dict] | None = None
) -> tuple[set[str], set[str]]:
    """学出两张词表：`(他叫她什么, 她叫他什么)`。

    来源按可信度排序：profile 的 `称呼`/`关系阶段` > facts 的称呼类条目。
    学不出来就是空集合，`fix_address_direction` 会因此一个字都不改。
    """
    to_role: set[str] = set()  # 用户 → 角色（他叫她什么）
    to_user: set[str] = set()  # 角色 → 用户（她叫他什么）

    data = profile or {}
    name = _clean(data.get("称呼") or "")
    if name:
        to_role.add(name)  # `称呼` 槽 = 用户怎么叫她

    stage = str(data.get("关系阶段") or "")
    if stage:
        for match in _ROLE_CALLS_RE.finditer(stage):
            term = _clean(match.group(1))
            if term:
                to_user.add(term)

    for fact in facts or []:
        if not isinstance(fact, dict):
            continue
        subject = str(fact.get("subject") or "")
        predicate = str(fact.get("predicate") or "")
        if "称呼" not in predicate:
            continue
        if subject == "角色":
            found = _FACT_TERM_RE.match(predicate)
            if found:
                term = _clean(found.group(1))
                if term:
                    to_role.add(term)  # 「对她的X称呼」＝他叫她X
        elif subject == "用户":
            term = _clean(str(fact.get("object") or ""))
            if term and len(term) <= _TERM_MAX:
                to_role.add(term)  # 「用户道晚安时的称呼=喵乖女儿」

    # 两边都有的词无法判定方向，两边都删掉 → 相关句子不参与改写
    both = to_role & to_user
    return to_role - both, to_user - both


def _classify(term: str, to_role: set[str], to_user: set[str]) -> str | None:
    """返回 "user"（他叫她）/ "role"（她叫他）/ None（不知道）。"""
    if term in to_role:
        return "user"
    if term in to_user:
        return "role"
    return None


def _rewrite(match: re.Match, to_role: set[str], to_user: set[str]) -> tuple[str, str] | None:
    original = match.group(0)
    terms = [_clean(t) for t in _QUOTED_RE.findall(match.group("terms"))]
    terms = [t for t in terms if t]
    if not terms:
        return None
    directions = [_classify(t, to_role, to_user) for t in terms]
    if any(d is None for d in directions):  # 有叫不准的词 → 整句不动
        return None

    who = match.group("who")
    speaker_of = {"user": "用户", "role": "角色"}
    listener_of = {"user": "角色", "role": "用户"}
    # 这句在说「谁称呼谁」：user 表示主语在叫她
    said = {"user": who == "用户", "role": who == "角色"}

    groups: list[tuple[str, list[str]]] = []
    for term, direction in zip(terms, directions):
        if groups and groups[-1][0] == direction:
            groups[-1][1].append(term)
        else:
            groups.append((direction, [term]))

    if all(said.get(direction) for direction, _ in groups):
        return None  # 方向本来就是对的，一个字都不动

    quoted = "“{}”"
    pieces = [
        f"{speaker_of[direction]}称{listener_of[direction]}"
        + "".join(quoted.format(t) for t in group_terms)
        for direction, group_terms in groups
    ]
    return original, "，".join(pieces)


def fix_address_direction(
    text: str,
    profile: dict[str, str] | None,
    facts: list[dict] | None = None,
) -> tuple[str, list[tuple[str, str]]]:
    """把方向写反的称呼句翻回来；返回 `(新文本, [(原句, 改后)])`。"""
    body = str(text or "")
    if not body:
        return body, []
    to_role, to_user = address_terms(profile, facts)
    if not to_role or not to_user:
        # 只有一侧词表时无法判定「反没反」，不改
        return body, []

    changes: list[tuple[str, str]] = []

    def _sub(match: re.Match) -> str:
        result = _rewrite(match, to_role, to_user)
        if result is None:
            return match.group(0)
        before, after = result
        changes.append((before, after))
        return after

    return _CLAUSE_RE.sub(_sub, body), changes


def sanitize_address(
    text: str,
    profile: dict[str, str] | None,
    facts: list[dict] | None = None,
) -> str:
    """`fix_address_direction` 的只要文本版（渲染层用）。"""
    return fix_address_direction(text, profile, facts)[0]
