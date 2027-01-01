import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from backend.database import Analysis, Base
from backend.main import create_app
from common.config import Settings
from detectors.base import Detection

URL = "/api/v1/detect/text"


class StubTextDetector:
    name, version = "stub_text", "v0"

    def __init__(self) -> None:
        self.texts = []

    def detect(self, text: str) -> Detection:
        self.texts.append(text)
        return Detection(
            model=self.name,
            version=self.version,
            question="text_generated",
            probability=0.2,
            band="likely_authentic",
            uncertainty="low",
            explanation={"passages": [{"start": 0, "end": 3, "probability": 0.2}]},
        )


class Unused:
    name, version = "stub_image", "v0"


@pytest.fixture
def client():
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    settings = Settings(
        _env_file=None, device="cpu", max_text_characters=1000, detections_per_minute=5
    )
    app = create_app(settings, Unused(), engine, StubTextDetector(), Unused())
    return TestClient(app, raise_server_exceptions=False)


def test_pasted_text_is_analysed_and_not_stored(client):
    letter = "A private caf\u00e9 letter."
    response = client.post(URL, json={"text": letter})
    assert response.status_code == 200
    body = response.json()
    assert client.app.state.text_detector.texts == [letter]
    assert body["modality"] == "text" and body["original_filename"] is None
    assert body["result"]["verdict_band"] == "likely_authentic"
    assert body["explanation"]["passages"][0]["end"] == 3
    assert body["file"] == {"format": "pasted", "characters": len(letter)}
    assert client.get(f"/api/v1/analysis/{body['analysis_id']}").json() == body
    with client.app.state.engine.connect() as connection:
        stored = str(connection.execute(Analysis.__table__.select()).all())
    assert "private" not in stored
    assert client.get("/api/v1/analysis/history?modality=text").json()["total"] == 1


def test_a_text_file_is_analysed(client):
    files = {"file": ("essay.txt", "\ufeffH\u00e9llo there".encode())}
    body = client.post(URL, files=files).json()
    assert client.app.state.text_detector.texts == ["H\u00e9llo there"]
    assert body["original_filename"] == "essay.txt" and body["file"]["format"] == "TXT"


@pytest.mark.parametrize(
    ("request_parts", "status"),
    [
        ({"json": {"text": "  \n "}}, 422),
        ({"json": {"text": 5}}, 422),
        ({"json": ["text"]}, 422),
        ({"content": b"{", "headers": {"content-type": "application/json"}}, 422),
        ({"content": b"\xff", "headers": {"content-type": "application/json"}}, 422),
        ({"content": b"hello", "headers": {"content-type": "text/plain"}}, 415),
        ({}, 415),
        ({"json": {"text": "x" * 1001}}, 413),
        ({"json": {"text": "x" * 20_000}}, 413),
        ({"files": {"file": ("a.txt", b"x" * 1001)}}, 413),
        ({"files": {"file": ("a.txt", b"x" * 9000)}}, 413),
        ({"files": {"file": ("a.txt", b"\xff\xfe\x00")}}, 415),
        ({"files": {"file": ("a.txt", b"PK\x00")}}, 415),
        ({"files": {"other": ("a.txt", b"hello")}}, 422),
    ],
)
def test_bad_requests_never_reach_the_model(client, request_parts, status):
    response = client.post(URL, **request_parts)
    assert response.status_code == status
    assert set(response.json()["error"]) == {"code", "message", "details"}
    assert client.app.state.text_detector.texts == []


def test_broken_unicode_does_not_crash(client):
    raw = b'{"text": "bad \\ud800 half"}'
    response = client.post(URL, content=raw, headers={"content-type": "application/json"})
    assert response.status_code == 200
    assert client.app.state.text_detector.texts == ["bad ? half"]


def test_missing_model_and_rate_limit(client):
    client.app.state.text_detector = None
    assert client.post(URL, json={"text": "hello"}).status_code == 503
    codes = [client.post(URL, json={"text": "hello"}).status_code for _ in range(5)]
    assert codes == [503] * 4 + [429]
