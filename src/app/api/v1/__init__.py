"""v1 路由聚合。"""

from fastapi import APIRouter

from app.api.v1 import (
    admissions,
    agents,
    chat,
    group,
    lore,
    memory,
    reminders,
    sessions,
    uploads,
)

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(chat.router)
api_router.include_router(agents.router)
api_router.include_router(sessions.router)
api_router.include_router(group.router)
api_router.include_router(uploads.router)
api_router.include_router(lore.router)
api_router.include_router(reminders.router)
api_router.include_router(memory.router)
api_router.include_router(admissions.router)
