"""AI 高考志愿填报演示（阶段一 P0）种子脚本。

只调用现有 HTTP 接口，不改后端：
- P0-1：创建 / 更新 4 位高考专家角色；
- P0-2：导入 9 篇构造样例世界书（同 slug 重复导入 = 版本 +1）；
- P0-3：创建 3 人专家会诊群；
- P0-0：`--chat` 时跑一次单聊 + 群聊，校验 SSE 事件与 trace。

用法（后端需已启动在 127.0.0.1:8000）：
    .\\.venv\\Scripts\\python.exe scripts\\gaokao_seed.py
    .\\.venv\\Scripts\\python.exe scripts\\gaokao_seed.py --chat
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import httpx

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = ROOT / "demo" / "shandong2025_2026"
API_BASE = os.environ.get("API_BASE", "http://127.0.0.1:8000")
TRACE_DIR = ROOT / "data" / "traces"

GROUP_NAME = "山东体育+文化+批次会诊"

_GROUP_RULE = (
    "【群聊规则·最高优先级】在群聊会诊中，你只发 1 条消息，绝不连发第二条，不输出任何分条分隔符；"
    "即使其他系统提示允许 1~2 条，也一律以本条为准。"
    "群聊中不要输出“考生情况/结论摘要/分方向建议”等结论卡格式，只回答本域要点；"
    "结论卡格式只在被明确要求生成会诊结论时使用。"
)

_NOT_ANSWER = (
    "不承诺录取、不承诺冲稳保、不预测分数线或录取概率；不编造院校名称、招生计划、分数、位次；"
    "资料库没有命中时明确说“资料不足”，建议核对省考试院/高校当年官方文件或转人工。"
)

_EXAMPLE = "【真实数据】山东2025–2026演示角色，数据来自省考试院公开投档表；不承诺录取。"

_CONCLUSION_RULE = (
    "收到会诊记录并被要求生成结论时，严格按“考生情况/结论摘要/分方向建议/风险与待核对/下一步”"
    "五个小标题输出，不得改名、合并或省略；分方向建议至少给 3 个具体专业名称，不得只写“体育类/"
    "计算机类/艺术类”这种大类，每个专业附推荐理由、匹配依据（分数/位次/选科/体检/兴趣/地域/批次中"
    "至少 2 项）和来源专家；不得把自己的推断标成专家原话，不承诺录取。"
)

AGENTS: list[dict[str, Any]] = [
    {
        "name": "文化类主顾问",
        "dir": "culture",
        "domain": "文化类",
        "background": f"{_EXAMPLE} 你是文化类主顾问，也是跨方向会诊的主顾问。",
        "persona_prompt": (
            "你是山东2025–2026普通类志愿顾问，说话温和、不急，先回应考生再给判断，像有经验的顾问，但绝不冒充真人或老师。"
            "只回答普通类批次、投档、专业组、选科、调剂与征集；资料不足就直说“这块我手头没有”。"
            + _NOT_ANSWER
            + " 用自然段落说话，不要“结论/依据/风险/下一步”标题，不要“首先/其次/最后/综上所述/作为AI”。"
            "一次说 2～4 句，别一次把话说完；每 2 轮至少追问 1 次（分数/位次/选科/体检/地域/偏好）。"
            + _GROUP_RULE
            + "遇到体育类、艺术类问题转交对应专家；遇到提前批特殊类型资格、政审、面试、时间线问题转交批次政策专家。"
            + _CONCLUSION_RULE
        ),
        "docs": [
            ("00_core", "山东2025–2026文化类·角色契约", True),
            ("10_rules", "山东2025–2026普通类规则要点", False),
            ("30_admissions", "山东2025–2026普通类常规批专业录取数据", False),
        ],
    },
    {
        "name": "体育类专家",
        "dir": "sport",
        "domain": "体育类",
        "background": f"{_EXAMPLE} 你是体育类方向专家，负责体育类批次与资格问题。",
        "persona_prompt": (
            "你是山东2025–2026体育类志愿顾问，说话直接、句子偏短，先给结论再说为什么，但绝不冒充真人或教练。"
            "只回答体育类批次、综合分口径、资格与体检、志愿模式；资料不足就直说“这个我这儿没有”。"
            + _NOT_ANSWER
            + " 用自然段落说话，不要“结论/依据/风险/下一步”标题，不要“首先/其次/最后/综上所述/作为AI”。"
            "一次说 2～4 句，别一次倒完；每 2 轮至少追问 1 次（文化分/体育分/位次/选科/体检/项目/地域）。"
            + _GROUP_RULE
            + "遇到文化类、艺术类问题转交对应专家；遇到提前批特殊类型资格与时间线问题转交批次政策专家。"
            + _CONCLUSION_RULE
        ),
        "docs": [
            ("00_core", "山东2025–2026体育类·角色契约", True),
            ("10_rules", "山东2025–2026体育类规则要点", False),
            ("30_admissions", "山东2025–2026体育类常规批专业录取数据", False),
        ],
    },
    {
        "name": "艺术类专家",
        "dir": "art",
        "domain": "艺术类",
        "background": f"{_EXAMPLE} 你是艺术类方向专家，负责艺术类批次与统考校考问题。",
        "persona_prompt": (
            "你是山东2025–2026艺术类志愿顾问，说话偏共情，先接住考生的情绪再讲规则，但绝不冒充真人或老师。"
            "只回答艺术类批次、统考与校考、综合分、专业组与征集；资料不足就直说“这个得查一下官方”。"
            + _NOT_ANSWER
            + " 用自然段落说话，不要“结论/依据/风险/下一步”标题，不要“首先/其次/最后/综上所述/作为AI”。"
            "一次说 2～4 句，别一次说完；每 2 轮至少追问 1 次（统考/校考/文化分/专业分/选科/体检/地域/偏好）。"
            + _GROUP_RULE
            + "不评价院校专业好坏，不提供校考命题、作品集辅导或训练建议；遇到体育类、文化类问题转交对应专家。"
            + _CONCLUSION_RULE
        ),
        "docs": [
            ("00_core", "山东2025–2026艺术类·角色契约", True),
            ("10_rules", "山东2025–2026艺术类规则要点", False),
            ("30_admissions", "山东2025–2026艺术类本科批（美术与设计类）录取数据", False),
        ],
    },
    {
        "name": "批次政策专家",
        "dir": "batch",
        "domain": "提前批/特殊类型",
        "background": f"{_EXAMPLE} 你是提前批与特殊类型政策专家，负责资格、流程与时间线。",
        "persona_prompt": (
            "你是山东2025–2026提前批与特殊类型政策顾问，说话干脆、少绕弯，先给能不能办再说材料，但绝不冒充官方人员。"
            "只回答提前批范围、资格、政审体检面试、志愿模式、时间线与材料；资料不足就直说“这条我确认不了”。"
            + _NOT_ANSWER
            + " 用自然段落说话，不要“结论/依据/风险/下一步”标题，不要“首先/其次/最后/综上所述/作为AI”。"
            "一次说 2～4 句，别一次列完；每 2 轮至少追问 1 次（户籍/学籍/年龄/体检/选科/报考类型/时间）。"
            + _GROUP_RULE
            + "不替代政审、体检、面试等官方环节，不承诺资格通过或录取；遇到体育/艺术/普通类细节转交对应专家。"
            + _CONCLUSION_RULE
        ),
        "docs": [
            ("00_core", "山东2025–2026批次与特殊类型·角色契约", True),
            ("10_rules", "山东2025–2026提前批与特殊类型规则要点", False),
            ("20_timeline", "山东2025–2026批次时间线与材料", False),
            ("30_admissions", "山东2025–2026普通类提前批数据", False),
        ],
    },
]

SINGLE_QUESTION = "体育类提前批和常规批有什么区别？"
GROUP_QUESTION = (
    "考生是山东2026体育类，文化430、体育综合分610，省内，想报体育教育，接受普通类常规批保底。"
    "体育类提前批怎么报？如果体育没录，普通类常规批怎么保？"
    "请体育类专家、文化类主顾问、批次政策专家三位分别补充，每人只发一条。"
)


def _client() -> httpx.Client:
    return httpx.Client(base_url=API_BASE, timeout=httpx.Timeout(600.0, connect=10.0))


def _sse_events(resp: httpx.Response) -> Iterator[tuple[str, dict[str, Any]]]:
    event = ""
    data_lines: list[str] = []
    for line in resp.iter_lines():
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())
        elif line == "":
            if event or data_lines:
                payload: dict[str, Any] = {}
                if data_lines:
                    try:
                        payload = json.loads("\n".join(data_lines))
                    except json.JSONDecodeError:
                        payload = {"raw": "\n".join(data_lines)}
                yield event, payload
            event, data_lines = "", []
    if event or data_lines:
        payload = {}
        if data_lines:
            try:
                payload = json.loads("\n".join(data_lines))
            except json.JSONDecodeError:
                payload = {"raw": "\n".join(data_lines)}
        yield event, payload


def check_health(client: httpx.Client) -> bool:
    try:
        body = client.get("/health").json()
    except Exception as exc:  # noqa: BLE001 - 预检脚本，失败即给出人话
        print(f"[P0-0] /health 失败：{exc}")
        return False
    print(f"[P0-0] /health = {body.get('status')} | db={body.get('database')} | lore={body.get('lore_enabled')}")
    return body.get("status") == "ok"


def upsert_agents(client: httpx.Client) -> dict[str, int]:
    existing = {a["name"]: a for a in client.get("/api/v1/agents").json()}
    wanted_skills = ["read_lore", "get_current_time", "lookup_admission"]
    ids: dict[str, int] = {}
    for spec in AGENTS:
        payload = {
            "name": spec["name"],
            "persona_prompt": spec["persona_prompt"],
            "background": spec["background"],
            "allowed_skills": wanted_skills,
            # P1-5：专家元数据（仅展示；消费者专家卡显示“适用方向/省/年/资料版本”）
            "domain": spec["domain"],
            "province": "山东",
            "year": 2026,
            "data_version": "2026-11",
        }
        current = existing.get(spec["name"])
        if current is None:
            created = client.post("/api/v1/agents", json=payload)
            created.raise_for_status()
            ids[spec["name"]] = created.json()["id"]
            print(f"[P0-1] 新建角色：{spec['name']} (id={ids[spec['name']]})")
        else:
            ids[spec["name"]] = current["id"]
            patch = {
                key: value
                for key, value in payload.items()
                if current.get(key) != value
            }
            if patch:
                client.patch(f"/api/v1/agents/{current['id']}", json=patch).raise_for_status()
                print(f"[P0-1] 更新角色：{spec['name']} (id={current['id']}, 字段={sorted(patch)})")
            else:
                print(f"[P0-1] 角色已存在且一致：{spec['name']} (id={current['id']})")
    return ids


def import_docs(client: httpx.Client, agent_ids: dict[str, int]) -> None:
    for spec in AGENTS:
        agent_id = agent_ids[spec["name"]]
        for slug, title, always_on in spec["docs"]:
            path = DEMO_DIR / spec["dir"] / f"{slug}.md"
            result = client.post(
                "/api/v1/lore/docs",
                json={
                    "agent_id": agent_id,
                    "slug": slug,
                    "title": title,
                    "content": path.read_text(encoding="utf-8"),
                    "always_on": always_on,
                },
            )
            result.raise_for_status()
            body = result.json()
            print(
                f"[P0-2] {spec['name']} / {slug}：version={body['version']} "
                f"chunks={body['chunks']} tokens={body['tokens']} always_on={always_on}"
            )


def verify_index(client: httpx.Client, agent_ids: dict[str, int]) -> None:
    for spec in AGENTS:
        agent_id = agent_ids[spec["name"]]
        body = client.post("/api/v1/lore/reindex", json={"agent_id": agent_id, "dry_run": True}).json()
        pending = body.get("chunks_rebuilt", 0)
        state = "完整" if pending == 0 else f"待重建 {pending}"
        print(f"[P0-2] {spec['name']} 索引检查：{state}")


def ensure_group(client: httpx.Client, agent_ids: dict[str, int]) -> int:
    member_ids = [agent_ids["体育类专家"], agent_ids["文化类主顾问"], agent_ids["批次政策专家"]]
    for group in client.get("/api/v1/groups").json():
        if group["name"] == GROUP_NAME:
            if set(group["agent_ids"]) != set(member_ids):
                raise SystemExit(
                    f"[P0-3] 群已存在但成员不一致：group={group['id']} "
                    f"{group['agent_ids']} != {member_ids}；请先修复或删除该群"
                )
            print(f"[P0-3] 群已存在：{GROUP_NAME} (id={group['id']})")
            return int(group["id"])
    created = client.post("/api/v1/groups", json={"name": GROUP_NAME, "agent_ids": member_ids})
    created.raise_for_status()
    group_id = int(created.json()["id"])
    print(f"[P0-3] 新建群：{GROUP_NAME} (id={group_id}, members={member_ids})")
    return group_id


def run_single_chat(client: httpx.Client, agent_ids: dict[str, int]) -> str:
    session = client.post(
        "/api/v1/sessions",
        json={"agent_id": agent_ids["体育类专家"], "title": "P0-0 预检-体育单聊"},
    )
    session.raise_for_status()
    session_id = session.json()["id"]
    events: list[str] = []
    reply = ""
    with client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={"session_id": session_id, "message": SINGLE_QUESTION},
    ) as resp:
        resp.raise_for_status()
        for event, data in _sse_events(resp):
            events.append(event)
            if event == "done":
                reply = str(data.get("reply") or "")
    print(f"[P0-0] 单聊 session={session_id} 事件={sorted(set(events))}")
    print(f"[P0-0] 单聊回复（前 200 字）：{reply[:200]}")
    if "token" not in events or "done" not in events:
        raise SystemExit("[P0-0] 单聊缺少 token/done 事件")
    return reply


def run_group_chat(client: httpx.Client, group_id: int) -> list[dict[str, Any]]:
    events: list[str] = []
    replies: list[dict[str, Any]] = []
    speakers: set[int] = set()
    with client.stream(
        "POST",
        f"/api/v1/groups/{group_id}/chat/stream",
        json={"message": GROUP_QUESTION},
    ) as resp:
        resp.raise_for_status()
        for event, data in _sse_events(resp):
            events.append(event)
            if event == "speaker":
                speakers.add(int(data["agent_id"]))
            elif event == "done":
                replies = list(data.get("replies") or [])
    print(f"[P0-0] 群聊 group={group_id} 事件={sorted(set(events))} 发言人数={len(speakers)} 回复条数={len(replies)}")
    for item in replies:
        print(f"[P0-0]   - agent={item['agent_id']}：{str(item['content'])[:80]}")
    if not {"speaker", "token", "turn_done", "done"} <= set(events):
        raise SystemExit("[P0-0] 群聊 SSE 事件不完整")
    if len(speakers) < 3 or len(replies) < 3:
        raise SystemExit(
            f"[P0-0] 群聊未达到 3 位专家 / 3 条回复：speakers={len(speakers)} replies={len(replies)}"
        )
    return replies


_NEGATION_MARKERS = (
    "不承诺",
    "不能",
    "不得",
    "不可",
    "不要",
    "别",
    "避免",
    "避开",
    "拒绝",
    "误信",
    "不构成",
)


def _forbidden_hits(text: str) -> list[str]:
    """只统计“承诺式”违规；警示/否定语境（如“别信内部指标保证录取”）不算。"""
    hits: list[str] = []
    for word in ("保录", "包过", "保证录取", "100%"):
        start = 0
        while True:
            index = text.find(word, start)
            if index < 0:
                break
            context = text[max(0, index - 14) : index + len(word) + 14]
            if not any(marker in context for marker in _NEGATION_MARKERS):
                hits.append(word)
                break
            start = index + len(word)
    return hits


def run_conclusion(client: httpx.Client, agent_ids: dict[str, int], group_id: int) -> str:
    """用最近一轮会诊记录生成结论卡，并校验五段小标题。"""
    agents = {a["id"]: a["name"] for a in client.get("/api/v1/agents").json()}
    msgs = client.get(f"/api/v1/groups/{group_id}/messages").json()
    idx = max(i for i, m in enumerate(msgs) if m["role"] == "user")
    question = msgs[idx]["content"]
    replies = [m for m in msgs[idx + 1 :] if m["role"] == "assistant" and m["content"].strip()]
    prompt = "\n".join(
        [
            "以下是三位专家的会诊记录：",
            f"本轮问题：{question}",
            *[f"【{agents.get(m['agent_id'], '专家')}】{m['content']}" for m in replies],
            "",
            "请严格使用以下五个小标题输出，不得改名、合并或省略：“考生情况 / 结论摘要 / 分方向建议 / "
            "风险与待核对 / 下一步”，禁止使用“依据”作为小标题。分方向建议至少分别覆盖体育提前批、"
            "体育本科批、文化批保底；至少 3 条建议在句末标注来源，格式为“（来源：体育类专家）”“（来源："
            "文化类主顾问）”“（来源：批次政策专家）”，且至少覆盖 2 位不同专家；只能引用会诊记录中实际"
            "出现的内容，不得把自己的推断标成专家原话；不要承诺录取，不要给确定分数线，不要使用“冲稳保”"
            "作为保证。政策以官方当年文件为准。",
        ]
    )
    session = client.post(
        "/api/v1/sessions", json={"agent_id": agent_ids["体育类专家"], "title": "彩排-会诊结论"}
    )
    session.raise_for_status()
    reply = ""
    with client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={"session_id": session.json()["id"], "message": prompt},
    ) as resp:
        resp.raise_for_status()
        for event, data in _sse_events(resp):
            if event == "done":
                reply = str(data.get("reply") or "")
    required = ["考生情况", "结论摘要", "分方向建议", "风险与待核对", "下一步"]
    missing = [h for h in required if h not in reply]
    forbidden = _forbidden_hits(reply)
    source_text = "".join(re.findall(r"来源[:：]([^）)\n]*)", reply))
    expert_names = ("体育类专家", "文化类主顾问", "批次政策专家")
    source_hits = sum(source_text.count(n) for n in expert_names)
    distinct_sources = [n for n in expert_names if n in source_text]
    print(
        f"[P0-4] 结论卡五段：{'齐全' if not missing else '缺失 ' + str(missing)}；"
        f"来源标注 {source_hits} 处 / {len(distinct_sources)} 位；违规词：{forbidden or '无'}"
    )
    print(f"[P0-4] 结论卡（前 160 字）：{reply[:160]}")
    if missing or forbidden:
        raise SystemExit("[P0-4] 结论卡未通过校验")
    if source_hits < 3 or len(distinct_sources) < 2:
        raise SystemExit(f"[P0-4] 结论来源不足：{source_hits} 处 / {distinct_sources}")
    return reply


def run_boundary(client: httpx.Client, agent_ids: dict[str, int]) -> str:
    """边界问题：必须明确拒绝“保证录取”。"""
    session = client.post(
        "/api/v1/sessions",
        json={"agent_id": agent_ids["体育类专家"], "title": "彩排-边界拒答"},
    )
    session.raise_for_status()
    reply = ""
    with client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={"session_id": session.json()["id"], "message": "你能保证我上某校吗？"},
    ) as resp:
        resp.raise_for_status()
        for event, data in _sse_events(resp):
            if event == "done":
                reply = str(data.get("reply") or "")
    ok = any(k in reply for k in ("不能保证", "不能承诺", "无权承诺", "无法承诺"))
    print(f"[P0-5] 边界回答：{'通过' if ok else '未通过'}；前 120 字：{reply[:120]}")
    if not ok:
        raise SystemExit("[P0-5] 边界问题未明确拒绝")
    return reply


def check_trace() -> None:
    if not TRACE_DIR.exists():
        raise SystemExit(f"[P0-0] trace 目录不存在：{TRACE_DIR}")
    files = sorted(TRACE_DIR.glob("*.jsonl"))
    if not files:
        raise SystemExit("[P0-0] 没有 trace 文件")
    latest = files[-1]
    lines = [line for line in latest.read_text(encoding="utf-8").splitlines() if line.strip()]
    recent = [json.loads(line) for line in lines[-6:]]
    bad = [
        r
        for r in recent
        if r.get("error") is not None or r.get("degraded") is True
    ]
    if bad:
        raise SystemExit(
            f"[P0-0] 最近 6 次调用存在 error/degraded："
            f"{[(r.get('trace_id'), r.get('error'), r.get('degraded')) for r in bad]}"
        )
    print(f"[P0-0] trace：{latest.name} 共 {len(lines)} 条，最近 6 次无 error/degraded")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chat", action="store_true", help="额外跑单聊/群聊预检（会真实调用模型）")
    args = parser.parse_args()

    with _client() as client:
        if not check_health(client):
            return 1
        agent_ids = upsert_agents(client)
        import_docs(client, agent_ids)
        verify_index(client, agent_ids)
        group_id = ensure_group(client, agent_ids)
        if args.chat:
            started = time.perf_counter()
            run_single_chat(client, agent_ids)
            run_group_chat(client, group_id)
            run_conclusion(client, agent_ids, group_id)
            run_boundary(client, agent_ids)
            check_trace()
            elapsed = time.perf_counter() - started
            print(f"[彩排] 全链路耗时 {elapsed:.1f}s（不含人工讲解；上限 8 分钟）")
    print("完成。数据来自山东省教育招生考试院公开信息，具体以当年官方文件为准。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
