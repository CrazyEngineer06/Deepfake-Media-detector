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
from backend.uploads import open_image, read_limited
from detectors.base import Band, Detection

router = APIRouter(prefix="/api/v1", tags=["analyses"])

IMAGE_LIMITATIONS = [
    "This is an estimate, not proof that an image is generated or authentic.",
    "Only whole-image generation is assessed. Edited photos and face swaps are not.",
    "Images from newer or unfamiliar generators are often missed.",
    "The heatmap shows what influenced the model, not where an image was changed.",
]


class Score(BaseModel):
    model: str
    version: str
    question: str
    probability: float
    band: Band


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


def image_report(detection: Detection, file: dict[str, Any]) -> dict[str, Any]:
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
                    "probability": round(detection.probability, 4),
                    "band": detection.band,
                }
            ],
        },
        "explanation": {"heatmap_url": heatmap},
        "file": file,
        "limitations": IMAGE_LIMITATIONS,
    }


# Plain functions, so FastAPI runs the blocking work in worker threads.
@router.post("/detect/image")
def detect_image(request: Request, file: UploadFile, session: SessionDep) -> AnalysisDetail:
    state = request.app.state
    state.rate_limiter.check(request.client.host if request.client else "unknown")
    if state.image_detector is None:
        raise HTTPException(503, "The image model is not installed.")

    content = read_limited(file, state.settings.max_image_bytes)
    image = open_image(content, state.settings.max_image_pixels)
    facts = {"format": image.format, "width": image.width, "height": image.height}
    started = datetime.now(UTC)
    detection = state.image_detector.detect(image)

    row = Analysis(
        created_at=started,
        completed_at=datetime.now(UTC),
        modality="image",
        status="done",
        sha256=hashlib.sha256(content).hexdigest(),
        original_filename=(file.filename or "").replace("\x00", "")[:255] or None,
        probability=detection.probability,
        uncertainty=detection.uncertainty,
        model_version=detection.version,
        result=image_report(detection, facts),
    )
    session.add(row)
    session.commit()
    return detail(row)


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
def get_analysis(analysis_id: uuid.UUID, session: SessionDep) -> AnalysisDetail:
    row = session.get(Analysis, analysis_id)
    if row is None:
        raise HTTPException(404, "No analysis has this ID.")
    return detail(row)
