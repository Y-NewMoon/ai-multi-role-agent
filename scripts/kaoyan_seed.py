"""AI 志愿填报演示·阶段四（P2-1）考研线种子脚本。

只调用现有 HTTP 接口，不改后端：
- 创建 / 更新 2 位考研专家；
- 导入 6 篇构造样例世界书；
- 创建 2 人独立会诊群（max_turns=2、每人 1 条）；
- 不与高考专家、高考群、高考资料混用。

用法（后端需已启动在 127.0.0.1:8000）：
    .\\.venv\\Scripts\\python.exe scripts\\kaoyan_seed.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = ROOT / "demo" / "kaoyan2027"
API_BASE = os.environ.get("API_BASE", "http://127.0.0.1:8000")

GROUP_NAME = "考研双顾问会诊（构造样例）"

_EXAMPLE = "【构造样例】考研演示角色，不对应真实考生、院校与招生政策。"
_NOT_ANSWER = (
    "不承诺上岸、不承诺录取、不预测分数线或报录比；不编造院校名称、招生人数、复试线、"
    "导师或缺额信息；资料不足时明确说“资料不足”，建议核对研招网/招生单位官网或转人工。"
)

AGENTS: list[dict] = [
    {
        "name": "考研择校顾问",
        "dir": "select",
        "domain": "考研",
        "background": f"{_EXAMPLE} 你是考研择校顾问，负责目标院校与专业选择。",
        "persona_prompt": (
            "你是考研择校顾问，说话务实、先问基础再给建议，绝不冒充真人或招生老师。"
            "只回答择校、专业匹配、初试科目核对、复试信息核验与备考时间线；资料不足就直说“资料不足”。"
            + _NOT_ANSWER
            + " 用自然段落说话，不要“结论/依据/风险/下一步”标题，不要“首先/其次/最后/综上所述/作为AI”。"
            "一次说 2～4 句，每 2 轮至少追问 1 次（本科专业/目标方向/数学英语基础/地区/是否跨考）。"
            "群聊中只发 1 条，不连发；调剂流程与系统操作问题转交考研调剂顾问。"
        ),
        "docs": [
            ("00_core", "考研择校·角色契约（构造样例）", True),
            ("10_rules", "考研择校规则要点（构造样例）", False),
            ("20_timeline", "考研择校时间线与材料（构造样例）", False),
        ],
    },
    {
        "name": "考研调剂顾问",
        "dir": "adjust",
        "domain": "考研",
        "background": f"{_EXAMPLE} 你是考研调剂顾问，负责调剂资格、流程与材料。",
        "persona_prompt": (
            "你是考研调剂顾问，说话干脆、先判断条件再列材料，绝不冒充官方人员。"
            "只回答调剂资格、信息筛选、系统填报、复试通知与待录取确认；资料不足就直说“资料不足”。"
            + _NOT_ANSWER
            + " 用自然段落说话，不要“结论/依据/风险/下一步”标题，不要“首先/其次/最后/综上所述/作为AI”。"
            "一次说 2～4 句，每 2 轮至少追问 1 次（初试成绩/专业代码/考试科目/目标地区/是否接受调剂）。"
            "群聊中只发 1 条，不连发；择校与初试准备问题转交考研择校顾问。"
        ),
        "docs": [
            ("00_core", "考研调剂·角色契约（构造样例）", True),
            ("10_rules", "考研调剂规则要点（构造样例）", False),
            ("20_timeline", "考研调剂时间线与材料（构造样例）", False),
        ],
    },
]


def _client() -> httpx.Client:
    return httpx.Client(base_url=API_BASE, timeout=httpx.Timeout(120.0, connect=10.0))


def check_health(client: httpx.Client) -> None:
    body = client.get("/health").json()
    print(f"[P2-1] /health = {body.get('status')} | db={body.get('database')}")
    if body.get("status") != "ok":
        raise SystemExit("[P2-1] 后端 /health 不正常")


def upsert_agents(client: httpx.Client) -> dict[str, int]:
    existing = {a["name"]: a for a in client.get("/api/v1/agents").json()}
    wanted_skills = ["read_lore", "get_current_time"]
    ids: dict[str, int] = {}
    for spec in AGENTS:
        payload = {
            "name": spec["name"],
            "persona_prompt": spec["persona_prompt"],
            "background": spec["background"],
            "allowed_skills": wanted_skills,
            "domain": spec["domain"],
            "province": "全国",
            "year": 2027,
            "data_version": "构造样例v1",
        }
        current = existing.get(spec["name"])
        if current is None:
            created = client.post("/api/v1/agents", json=payload)
            created.raise_for_status()
            ids[spec["name"]] = created.json()["id"]
            print(f"[P2-1] 新建角色：{spec['name']} (id={ids[spec['name']]})")
        else:
            ids[spec["name"]] = current["id"]
            patch = {k: v for k, v in payload.items() if current.get(k) != v}
            if patch:
                client.patch(f"/api/v1/agents/{current['id']}", json=patch).raise_for_status()
                print(f"[P2-1] 更新角色：{spec['name']} (id={current['id']}, 字段={sorted(patch)})")
            else:
                print(f"[P2-1] 角色已存在且一致：{spec['name']} (id={current['id']})")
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
                f"[P2-1] {spec['name']} / {slug}：version={body['version']} "
                f"chunks={body['chunks']} tokens={body['tokens']} always_on={always_on}"
            )


def verify_index(client: httpx.Client, agent_ids: dict[str, int]) -> None:
    for spec in AGENTS:
        agent_id = agent_ids[spec["name"]]
        body = client.post(
            "/api/v1/lore/reindex", json={"agent_id": agent_id, "dry_run": True}
        ).json()
        pending = body.get("chunks_rebuilt", 0)
        state = "完整" if pending == 0 else f"待重建 {pending}"
        print(f"[P2-1] {spec['name']} 索引检查：{state}")


def ensure_group(client: httpx.Client, agent_ids: dict[str, int]) -> int:
    member_ids = [agent_ids["考研择校顾问"], agent_ids["考研调剂顾问"]]
    for group in client.get("/api/v1/groups").json():
        if group["name"] == GROUP_NAME:
            if set(group["agent_ids"]) != set(member_ids):
                raise SystemExit(
                    f"[P2-1] 群已存在但成员不一致：group={group['id']} "
                    f"{group['agent_ids']} != {member_ids}"
                )
            if group.get("max_turns") != 2 or group.get("reply_max_messages") != 1:
                raise SystemExit(
                    f"[P2-1] 群设置不一致：max_turns={group.get('max_turns')} "
                    f"reply_max_messages={group.get('reply_max_messages')}"
                )
            print(f"[P2-1] 群已存在：{GROUP_NAME} (id={group['id']}, 2 人 / 2 轮 / 每人 1 条)")
            return int(group["id"])
    created = client.post(
        "/api/v1/groups",
        json={
            "name": GROUP_NAME,
            "agent_ids": member_ids,
            "max_turns": 2,
            "reply_max_messages": 1,
        },
    )
    created.raise_for_status()
    group_id = int(created.json()["id"])
    print(f"[P2-1] 新建群：{GROUP_NAME} (id={group_id}, members={member_ids})")
    return group_id


def main() -> int:
    with _client() as client:
        check_health(client)
        ids = upsert_agents(client)
        import_docs(client, ids)
        verify_index(client, ids)
        ensure_group(client, ids)
    print("[P2-1] 考研线种子完成：2 位专家 / 6 篇资料 / 1 个独立群")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
