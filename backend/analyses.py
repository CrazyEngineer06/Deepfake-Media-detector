"""Detection and history endpoints."""

import base64
import hashlib
import uuid
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query, Request, UploadFile
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from starlette.exceptions import HTTPException

from backend.database import Analysis
from backend.uploads import open_image, read_limited, read_text, save_video
from backend.video_jobs import INTERRUPTED
from detectors.base import Band, Detection

router = APIRouter(prefix="/api/v1", tags=["analyses"])


class Score(BaseModel):
    model: str
    version: str
    question: str
    probability: float | None
    band: Band
    band_limits: tuple[float, float] | None = None


class Uncertainty(BaseModel):
    level: Literal["low", "medium", "high"]
    reasons: list[str]


class Result(BaseModel):
    verdict_band: Band
    decided_by: str
    uncertainty: Uncertainty
    scores: list[Score]


class AnalysisSummary(BaseModel):
    analysis_id: uuid.UUID
    created_at: datetime
    modality: Literal["image", "video", "text"]
    status: Literal["queued", "running", "done", "failed"]
    original_filename: str | None
    verdict_band: Band | None
    error: str | None = None


class AnalysisDetail(AnalysisSummary):
    sha256: str
    result: Result | None
    explanation: dict[str, Any]
    file: dict[str, Any]
    limitations: list[str]


class History(BaseModel):
    items: list[AnalysisSummary]
    total: int
    limit: int
    offset: int


def get_session(request: Request):
    try:
        with Session(request.app.state.engine) as session:
            yield session
    except OperationalError as exc:
        raise HTTPException(503, "The database is unavailable.") from exc


SessionDep = Annotated[Session, Depends(get_session)]


def summary(row: Analysis) -> dict[str, Any]:
    report = row.result or {}
    return {
        "analysis_id": row.id,
        "created_at": row.created_at,
        "modality": row.modality,
        "status": row.status,
        "original_filename": row.original_filename,
        "verdict_band": report.get("result", {}).get("verdict_band"),
        "error": row.error,
    }


def detail(row: Analysis) -> AnalysisDetail:
    report = row.result or {}
    return AnalysisDetail(
        **summary(row),
        sha256=row.sha256,
        result=report.get("result"),
        explanation=report.get("explanation", {}),
        file=report.get("file", {}),
        limitations=report.get("limitations", []),
    )


def build_report(detection: Detection, file: dict[str, Any]) -> dict[str, Any]:
    heatmap = None
    if detection.heatmap_png:
        encoded = base64.b64encode(detection.heatmap_png).decode()
        heatmap = f"data:image/png;base64,{encoded}"
    return {
        "result": {
            "verdict_band": detection.band,
            "decided_by": detection.model,
            "uncertainty": {"level": detection.uncertainty, "reasons": detection.reasons},
            "scores": [
                {
                    "model": detection.model,
                    "version": detection.version,
                    "question": detection.question,
                    "probability": None
                    if detection.probability is None
                    else round(detection.probability, 4),
                    "band": detection.band,
                    "band_limits": detection.band_limits,
                }
            ],
        },
        "explanation": {"heatmap_url": heatmap, **detection.explanation},
        "file": file,
        "limitations": detection.limitations,
    }


def store(
    session: Session,
    modality: str,
    content: bytes,
    filename: str | None,
    started: datetime,
    detection: Detection,
    facts: dict[str, Any],
) -> AnalysisDetail:
    """Save the hash and the report. The content itself is not kept."""
    row = Analysis(
        created_at=started,
        completed_at=datetime.now(UTC),
        modality=modality,
        status="done",
        sha256=hashlib.sha256(content).hexdigest(),
        original_filename=(filename or "").replace("\x00", "")[:255] or None,
        probability=detection.probability,
        uncertainty=detection.uncertainty,
        model_version=detection.version,
        result=build_report(detection, facts),
    )
    session.add(row)
    session.commit()
    return detail(row)


def limit_rate(request: Request) -> None:
    client = request.client.host if request.client else "unknown"
    request.app.state.rate_limiter.check(client)


# Plain functions, so FastAPI runs the blocking work in worker threads.
@router.post("/detect/image")
def detect_image(request: Request, file: UploadFile, session: SessionDep) -> AnalysisDetail:
    state = request.app.state
    limit_rate(request)
    if state.image_detector is None:
        raise HTTPException(503, "The image model is not installed.")

    content = read_limited(file, state.settings.max_image_bytes)
    image = open_image(content, state.settings.max_image_pixels)
    facts = {"format": image.format, "width": image.width, "height": image.height}
    started = datetime.now(UTC)
    detection = state.image_detector.detect(image)

    return store(session, "image", content, file.filename, started, detection, facts)


@router.post(
    "/detect/text",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": {
                        "type": "object",
                        "required": ["text"],
                        "properties": {"text": {"type": "string"}},
                    }
                },
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["file"],
                        "properties": {"file": {"type": "string", "format": "binary"}},
                    }
                },
            },
        }
    },
)
def detect_text(
    request: Request,
    _: Annotated[None, Depends(limit_rate)],
    source: Annotated[tuple[str, str | None], Depends(read_text)],
    session: SessionDep,
) -> AnalysisDetail:
    detector = request.app.state.text_detector
    if detector is None:
        raise HTTPException(503, "The text model is not installed.")
    text, name = source
    started = datetime.now(UTC)
    detection = detector.detect(text)
    facts = {"format": "TXT" if name else "pasted", "characters": len(text)}
    return store(session, "text", text.encode(), name, started, detection, facts)


@router.post("/detect/video", status_code=202)
def detect_video(
    request: Request, _: Annotated[None, Depends(limit_rate)], file: UploadFile, session: SessionDep
) -> AnalysisDetail:
    """Starts the analysis. Ask /analysis/{analysis_id} until its status is done or failed."""
    state = request.app.state
    if state.video_detector is None:
        raise HTTPException(503, "The video model is not installed.")
    job = uuid.uuid4()
    state.video_jobs.reserve(job)
    path = None
    try:
        path, digest, size = save_video(file, state.settings.max_video_bytes)
        row = Analysis(
            id=job,
            modality="video",
            status="queued",
            sha256=digest,
            original_filename=(file.filename or "").replace("\x00", "")[:255] or None,
        )
        session.add(row)
        session.commit()
        answer = detail(row)
        state.video_jobs.submit(job, state.video_detector, path, {"bytes": size})
    except BaseException:
        state.video_jobs.active.discard(job)
        if path:
            path.unlink(missing_ok=True)
        raise
    return answer


# Declared before /analysis/{analysis_id}, which would otherwise capture "history".
@router.get("/analysis/history")
def history(
    session: SessionDep,
    modality: Literal["image", "video", "text"] | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0,
) -> History:
    rows, count = select(Analysis), select(func.count()).select_from(Analysis)
    if modality:
        rows = rows.where(Analysis.modality == modality)
        count = count.where(Analysis.modality == modality)
    rows = rows.order_by(Analysis.created_at.desc(), Analysis.id).limit(limit).offset(offset)
    items = [AnalysisSummary(**summary(row)) for row in session.scalars(rows)]
    return History(items=items, total=session.scalar(count) or 0, limit=limit, offset=offset)


@router.get("/analysis/{analysis_id}")
def get_analysis(request: Request, analysis_id: uuid.UUID, session: SessionDep) -> AnalysisDetail:
    active = analysis_id in request.app.state.video_jobs.active  # read before the row
    row = session.get(Analysis, analysis_id)
    if row is None:
        raise HTTPException(404, "No analysis has this ID.")
    if row.status in ("queued", "running") and not active:
        row.status, row.error = "failed", INTERRUPTED
        session.commit()
    return detail(row)
