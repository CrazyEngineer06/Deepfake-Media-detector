"""FastAPI application. Run with: uv run uvicorn backend.main:app"""

from typing import Literal

from fastapi import APIRouter, FastAPI, Request
from pydantic import BaseModel

from backend.database import database_is_available
from backend.errors import install_error_handlers
from backend.limits import RequestSizeLimitMiddleware
from common.config import Settings, get_settings
from common.device import describe_device, select_device
from common.logging import configure_logging

router = APIRouter(prefix="/api/v1")


class DeviceInfo(BaseModel):
    type: Literal["cuda", "cpu"]
    name: str


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    database: Literal["ok", "unavailable"]
    device: DeviceInfo
    models: dict[str, str]


# A plain function, so FastAPI runs the blocking database check in a worker thread.
@router.get("/health")
def health(request: Request) -> Health:
    state = request.app.state
    database_ok = database_is_available(state.settings)
    return Health(
        status="ok" if database_ok else "degraded",
        database="ok" if database_ok else "unavailable",
        device=DeviceInfo(type=state.device.type, name=describe_device(state.device)),
        models=state.models,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(title="Deepfake Detection & Digital Forensics Engine", version="0.1.0")
    app.state.settings = settings
    app.state.device = select_device(settings.device)
    app.state.models = {}  # name -> version, filled as detectors are added

    app.add_middleware(RequestSizeLimitMiddleware, max_bytes=settings.max_request_bytes)
    install_error_handlers(app)
    app.include_router(router)
    return app


app = create_app()
