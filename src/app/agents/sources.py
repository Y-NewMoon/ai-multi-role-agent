"""P1-4：把本轮注入的世界书 chunk 收敛成前端可展示的来源列表。"""

from __future__ import annotations

from typing import Any


def sources_from_lore(items: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    """按 source_ref 去重，只暴露来源编号与章节标题，不泄露 chunk 正文。"""
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for item in items or []:
        ref = str(item.get("source_ref") or "")
        if ref == "" or ref in seen:
            continue
        seen.add(ref)
        out.append(
            {
                "source_ref": ref,
                "header_path": str(item.get("header_path") or ""),
            }
        )
    return out
