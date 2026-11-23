"""阶段三 P1-5：专家元数据（domain / province / year / data_version）。

纯 DTO 用例不依赖数据库；服务层用例跑真库 `roleplay_test`，
验证写入/更新/旧角色空值透出（需先 `alembic upgrade head`）。
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.memory.store import MemoryStore
from app.schemas.agent import AgentCreate, AgentRead, AgentUpdate
from app.services.agent_service import AgentService


def test_agent_create_metadata_defaults_to_none() -> None:
    """旧客户端不传元数据：四个字段全部为空，不改变既有行为。"""
    data = AgentCreate(name="体育类专家", persona_prompt="p")
    assert data.domain is None
    assert data.province is None
    assert data.year is None
    assert data.data_version is None


def test_agent_create_accepts_metadata() -> None:
    data = AgentCreate(
        name="体育类专家",
        persona_prompt="p",
        domain="体育类",
        province="广东",
        year=2027,
        data_version="2026-11",
    )
    assert (data.domain, data.province, data.year, data.data_version) == (
        "体育类",
        "广东",
        2027,
        "2026-11",
    )


def test_agent_year_rejects_out_of_range() -> None:
    with pytest.raises(ValidationError):
        AgentCreate(name="x", persona_prompt="p", year=1999)


async def test_agent_service_persists_and_patches_metadata(
    real_session_factory, real_store, real_checkpointer
) -> None:
    service = AgentService(
        session_factory=real_session_factory,
        memory_store=MemoryStore(real_store),
        checkpointer=real_checkpointer,
    )
    agent = await service.create(
        AgentCreate(
            name="阶段三-体育类专家",
            persona_prompt="p",
            domain="体育类",
            province="广东",
            year=2027,
            data_version="2026-11",
        )
    )
    try:
        assert (agent.domain, agent.province, agent.year, agent.data_version) == (
            "体育类",
            "广东",
            2027,
            "2026-11",
        )
        # 只改 data_version，其他元数据保持不变（exclude_unset）。
        updated = await service.update(agent.id, AgentUpdate(data_version="2026-12"))
        assert updated.data_version == "2026-12"
        assert updated.province == "广东"
        assert updated.year == 2027
    finally:
        await service.delete(agent.id)


async def test_old_agent_reads_null_metadata(real_session_factory, real_store, real_checkpointer) -> None:
    """旧角色（无元数据）序列化时字段为 null，不报错。"""
    service = AgentService(
        session_factory=real_session_factory,
        memory_store=MemoryStore(real_store),
        checkpointer=real_checkpointer,
    )
    agent = await service.create(AgentCreate(name="阶段三-旧角色", persona_prompt="p"))
    try:
        read = AgentRead.model_validate(agent)
        assert read.domain is None
        assert read.province is None
        assert read.year is None
        assert read.data_version is None
    finally:
        await service.delete(agent.id)
