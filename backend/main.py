"""FastAPI application. Run with: uv run uvicorn --factory backend.main:create_app"""

import logging
from typing import Literal

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import Engine

from backend import analyses
from backend.database import database_is_available, make_engine
from backend.errors import install_error_handlers
from backend.limits import RateLimiter, RequestSizeLimitMiddleware
from backend.video_jobs import VideoJobs
from common.config import REPO_ROOT, Settings, get_settings
from common.device import describe_device, select_device
from common.logging import configure_logging
from detectors.base import ImageDetector, TextDetector, VideoDetector

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1")

FRONTEND = REPO_ROOT / "frontend"
PAGE_HEADERS = {  # the page may only load its own files and show local photos and videos
    "Content-Security-Policy": "default-src 'self'; img-src 'self' blob: data:; "
    "media-src 'self' blob:; style-src 'self'; base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
}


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
    database_ok = database_is_available(state.engine)
    detectors = [state.image_detector, state.text_detector, state.video_detector]
    return Health(
        status="ok" if database_ok and all(detectors) else "degraded",
        database="ok" if database_ok else "unavailable",
        device=DeviceInfo(type=state.device.type, name=describe_device(state.device)),
        models={d.name: d.version for d in detectors if d},
    )


def upload_page() -> FileResponse:
    return FileResponse(FRONTEND / "index.html", headers=PAGE_HEADERS)


def load_image_detector(settings: Settings, device) -> ImageDetector | None:
    folder = settings.model_dir / settings.image_model
    if not (folder / "model.safetensors").exists():
        logger.warning("No image model in %s; image detection is off", folder)
        return None
    if settings.image_model.startswith("image_face"):
        from detectors.image.face_inference import GeneratedPersonDetector

        return GeneratedPersonDetector(folder, device)
    from detectors.image.inference import SyntheticImageDetector

    return SyntheticImageDetector(folder, device)


def load_text_detector(settings: Settings, device) -> TextDetector | None:
    folder = settings.model_dir / settings.text_model
    if not (folder / "calibration.json").exists():
        logger.warning("No text model in %s; text detection is off", folder)
        return None
    from detectors.text.inference import GeneratedTextDetector

    return GeneratedTextDetector(folder, device)


def load_video_detector(settings: Settings, device) -> VideoDetector | None:
    folder = settings.model_dir / settings.video_model
    if not (folder / "calibration.json").exists():
        logger.warning("No video model in %s; video detection is off", folder)
        return None
    from detectors.video.inference import AlteredFaceVideoDetector

    return AlteredFaceVideoDetector(folder, device)


def create_app(
    settings: Settings | None = None,
    image_detector: ImageDetector | None = None,
    engine: Engine | None = None,
    text_detector: TextDetector | None = None,
    video_detector: VideoDetector | None = None,
) -> FastAPI:
    """Build the application. Tests pass their own detector and engine."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(title="Deepfake Detection & Digital Forensics Engine", version="0.2.0")
    app.state.settings = settings
    app.state.device = select_device(settings.device)
    app.state.engine = engine or make_engine(settings.database_url)
    app.state.image_detector = image_detector or load_image_detector(settings, app.state.device)
    app.state.text_detector = text_detector or load_text_detector(settings, app.state.device)
    app.state.video_detector = video_detector or load_video_detector(settings, app.state.device)
    app.state.video_jobs = VideoJobs(app.state.engine, analyses.build_report)
    app.state.rate_limiter = RateLimiter(settings.detections_per_minute)

    app.add_middleware(RequestSizeLimitMiddleware, max_bytes=settings.max_request_bytes)
    install_error_handlers(app)
    app.include_router(router)
    app.include_router(analyses.router)
    app.add_api_route("/", upload_page, include_in_schema=False)
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
    return app
