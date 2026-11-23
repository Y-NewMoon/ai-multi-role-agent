"""招生记录查询接口（P2-2）。

`GET /api/v1/admissions`：province/year 必填，其余可选；空结果返回 200 + 空列表。
"""

from fastapi import APIRouter, Depends, Query

from app.api.deps import get_admission_service
from app.schemas.admission import AdmissionQueryResult, AdmissionRecordOut
from app.services.admission_service import AdmissionService

router = APIRouter(prefix="/admissions", tags=["admissions"])


@router.get("", response_model=AdmissionQueryResult)
async def list_admissions(
    province: str = Query(min_length=1),
    year: int = Query(ge=2000, le=2100),
    batch: str | None = None,
    subject: str | None = None,
    school: str | None = None,
    major: str | None = None,
    limit: int = Query(20, ge=1, le=200),
    offset: int = Query(0, ge=0),
    service: AdmissionService = Depends(get_admission_service),
) -> AdmissionQueryResult:
    result = await service.query(
        province=province,
        year=year,
        batch=batch,
        subject=subject,
        school=school,
        major=major,
        limit=limit,
        offset=offset,
    )
    return AdmissionQueryResult(
        items=[AdmissionRecordOut.model_validate(row) for row in result["items"]],
        total=result["total"],
        limit=result["limit"],
        offset=result["offset"],
    )
