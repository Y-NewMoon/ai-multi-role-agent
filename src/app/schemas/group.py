"""群聊 DTO（M4）。"""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class GroupCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    agent_ids: list[int] = Field(min_length=1)
    # P1-2：每群轮数 / 每位发言人最多几条；默认沿用旧行为（10 轮 / 3 条），
    # 消费者预设会诊显式传 3 轮 / 1 条。
    max_turns: int = Field(default=10, ge=1, le=10)
    reply_max_messages: int = Field(default=3, ge=1, le=5)


class GroupRead(BaseModel):
    id: int
    name: str
    agent_ids: list[int]
    max_turns: int
    reply_max_messages: int
    created_at: datetime


class GroupChatRequest(BaseModel):
    message: str = Field(min_length=1)


class GroupSummaryRequest(BaseModel):
    """P1-3：主顾问必须是群成员；后端自动汇总最近一轮会诊。"""

    advisor_agent_id: int


class GroupSummaryRead(BaseModel):
    session_id: int
    message_id: int
    conclusion: str
    sections: dict[str, str]
    sources: list[dict[str, str]] = Field(default_factory=list)


class GroupMessageRead(BaseModel):
    """群聊展示用消息快照（历史回显）；agent_id 为空表示用户发言。"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    role: str
    agent_id: int | None = None
    content: str
    is_idle: bool = False
    # 该发言角色对应的「内心独白」（思考链）；用户发言/无思考时为空。
    thinking: str | None = None
    created_at: datetime
