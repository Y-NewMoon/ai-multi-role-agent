"""角色 DTO（M3：CRUD）。"""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class AgentCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    persona_prompt: str = Field(min_length=1)
    background: str | None = None
    avatar: str | None = Field(default=None, max_length=255)
    # V2.2：工具白名单（契约 §2.8）；空数组 = 不绑任何工具
    allowed_skills: list[str] = Field(default_factory=list)
    # P1-5：专家元数据（可选；旧角色/旧客户端不传即为空）
    domain: str | None = Field(default=None, max_length=50)
    province: str | None = Field(default=None, max_length=50)
    year: int | None = Field(default=None, ge=2000, le=2100)
    data_version: str | None = Field(default=None, max_length=50)


class AgentUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    persona_prompt: str | None = Field(default=None, min_length=1)
    background: str | None = None
    avatar: str | None = Field(default=None, max_length=255)
    allowed_skills: list[str] | None = None
    domain: str | None = Field(default=None, max_length=50)
    province: str | None = Field(default=None, max_length=50)
    year: int | None = Field(default=None, ge=2000, le=2100)
    data_version: str | None = Field(default=None, max_length=50)


class AgentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    persona_prompt: str
    background: str | None = None
    avatar: str | None = None
    allowed_skills: list[str] = Field(default_factory=list)
    domain: str | None = None
    province: str | None = None
    year: int | None = None
    data_version: str | None = None
    created_at: datetime
