"""Video analysis in the background: one video at a time, the upload deleted afterwards."""

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from starlette.exceptions import HTTPException

from backend.database import Analysis
from detectors.base import VideoDetector

logger = logging.getLogger(__name__)
MAX_WAITING = 5
INTERRUPTED = "The server was restarted before this video was finished. Upload it again."


class VideoJobs:
    def __init__(self, engine, build_report) -> None:
        self.engine, self.build_report = engine, build_report
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="video")
        self.active: set[uuid.UUID] = set()

    def reserve(self, job: uuid.UUID) -> None:
        if len(self.active) >= MAX_WAITING:
            raise HTTPException(429, "Too many videos are waiting.", headers={"Retry-After": "60"})
        self.active.add(job)

    def submit(self, job: uuid.UUID, detector: VideoDetector, path: Path, facts: dict) -> None:
        self.pool.submit(self._run, job, detector, path, facts)

    def _update(self, job: uuid.UUID, **values) -> None:
        with Session(self.engine) as session:
            row = session.get(Analysis, job)
            if row is not None:
                for name, value in values.items():
                    setattr(row, name, value)
                session.commit()

    def _run(self, job: uuid.UUID, detector: VideoDetector, path: Path, facts: dict) -> None:
        from detectors.video.frames import VideoError

        try:
            self._update(job, status="running")
            try:
                detection = detector.detect(path)
            except VideoError as exc:
                self._update(
                    job, status="failed", error=str(exc)[:500], completed_at=datetime.now(UTC)
                )
                return
            except Exception:
                logger.exception("Video analysis failed")
                message = "The video could not be analysed."
                self._update(job, status="failed", error=message, completed_at=datetime.now(UTC))
                return
            self._update(
                job,
                status="done",
                completed_at=datetime.now(UTC),
                probability=detection.probability,
                uncertainty=detection.uncertainty,
                model_version=detection.version,
                result=self.build_report(detection, facts),
            )
        except SQLAlchemyError:
            logger.exception("The result of a video could not be saved")
        finally:
            path.unlink(missing_ok=True)
            self.active.discard(job)
