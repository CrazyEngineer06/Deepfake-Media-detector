import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.database import Analysis, Base
from backend.main import create_app
from common.config import Settings
from detectors.base import Detection
from detectors.video.frames import VideoError

URL = "/api/v1/detect/video"
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"x" * 100


class StubVideoDetector:
    name, version = "stub_video", "v0"

    def __init__(self) -> None:
        self.paths: list[Path] = []
        self.error: Exception | None = None
        self.go = threading.Event()
        self.go.set()

    def detect(self, path: Path) -> Detection:
        self.go.wait(5)
        self.paths.append(path)
        assert path.read_bytes() == MP4
        if self.error:
            raise self.error
        return Detection(
            model=self.name,
            version=self.version,
            question="face_altered",
            probability=0.95,
            band="likely_manipulated",
            uncertainty="low",
            explanation={"timeline": [{"time": 0.0, "probability": 0.95}]},
        )


class Unused:
    name, version = "unused", "v0"


@pytest.fixture
def client(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(engine)
    settings = Settings(
        _env_file=None, device="cpu", max_video_bytes=1000, detections_per_minute=10
    )
    detector = StubVideoDetector()
    app = create_app(settings, Unused(), engine, Unused(), detector)
    yield TestClient(app, raise_server_exceptions=False)
    detector.go.set()
    app.state.video_jobs.pool.shutdown()
    engine.dispose()


def send(client, content=MP4):
    return client.post(URL, files={"file": ("clip.mp4", content)})


def wait_for(client, job):
    for _ in range(100):
        body = client.get(f"/api/v1/analysis/{job}").json()
        if body["status"] in ("done", "failed"):
            return body
        time.sleep(0.02)
    raise AssertionError("The job did not finish")


def test_a_video_is_analysed_in_the_background_and_deleted(client):
    detector = client.app.state.video_detector
    detector.go.clear()
    response = send(client)
    assert response.status_code == 202
    assert response.json()["status"] == "queued" and response.json()["result"] is None
    job = response.json()["analysis_id"]
    assert client.get(f"/api/v1/analysis/{job}").json()["status"] in ("queued", "running")
    detector.go.set()
    body = wait_for(client, job)
    assert body["status"] == "done" and body["error"] is None
    assert body["result"]["verdict_band"] == "likely_manipulated"
    assert body["explanation"]["timeline"][0]["time"] == 0.0
    assert body["original_filename"] == "clip.mp4"
    client.app.state.video_jobs.pool.shutdown()
    assert not detector.paths[0].exists()


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (VideoError("The video is longer than 60 seconds."), "longer than 60"),
        (RuntimeError("secret path C:/x"), "could not be analysed"),
    ],
)
def test_failures_are_explained_without_details(client, error, message):
    client.app.state.video_detector.error = error
    body = wait_for(client, send(client).json()["analysis_id"])
    assert body["status"] == "failed" and message in body["error"]
    assert "secret" not in body["error"]
    client.app.state.video_jobs.pool.shutdown()
    assert not client.app.state.video_detector.paths[0].exists()


@pytest.mark.parametrize(
    ("content", "status"),
    [(b"", 422), (MP4 + b"x" * 1000, 413), (b"#EXTM3U\nhttp://x/a.ts", 415), (b"GIF89a" * 5, 415)],
)
def test_bad_uploads_never_start_a_job(client, content, status):
    assert send(client, content).status_code == status
    assert not client.app.state.video_jobs.active
    assert client.get("/api/v1/analysis/history").json()["total"] == 0


def test_only_a_few_videos_may_wait(client):
    client.app.state.video_detector.go.clear()
    codes = [send(client).status_code for _ in range(6)]
    assert codes == [202] * 5 + [429]


def test_a_job_lost_in_a_restart_is_reported(client):
    with Session(client.app.state.engine) as session:
        row = Analysis(modality="video", status="running", sha256="0" * 64)
        session.add(row)
        session.commit()
        job = row.id
    body = client.get(f"/api/v1/analysis/{job}").json()
    assert body["status"] == "failed" and "restarted" in body["error"]


def test_missing_model(client):
    client.app.state.video_detector = None
    assert send(client).status_code == 503
