from fastapi import FastAPI

from backend.app.api.admin import router as admin_router
from backend.app.api.analyses import router as analyses_router
from backend.app.api.analyze import router as analyze_router
from backend.app.api.api_keys import router as api_keys_router
from backend.app.api.auth import router as auth_router
from backend.app.api.health import router as health_router
from backend.app.api.models import router as models_router
from backend.app.api.reports import router as reports_router
from backend.app.api.websocket import router as websocket_router


def mount_api_routes(app: FastAPI, prefix: str, *, health_first: bool = False) -> None:
    if health_first:
        app.include_router(health_router, prefix=prefix)
    for router in (
        auth_router, analyze_router, analyses_router, reports_router, api_keys_router,
        *((models_router, admin_router) if health_first else (admin_router, models_router)),
    ):
        app.include_router(router, prefix=prefix)
    if not health_first:
        app.include_router(health_router, prefix=prefix)
    app.include_router(websocket_router, prefix=prefix)
