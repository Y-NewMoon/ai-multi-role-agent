"""招生记录 DTO（P2-2）。"""

from pydantic import BaseModel, ConfigDict


class AdmissionRecordOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    province: str
    year: int
    batch: str
    school: str
    major: str
    subject: str
    min_score: int
    min_rank: int | None = None
    admission_count: int | None = None
    source: str
    source_ref: str | None = None


class AdmissionQueryResult(BaseModel):
    items: list[AdmissionRecordOut]
    total: int
    limit: int
    offset: int
