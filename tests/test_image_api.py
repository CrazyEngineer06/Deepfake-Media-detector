import io
import struct
import zlib

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool
from starlette.exceptions import HTTPException

from backend.database import Base
from backend.limits import RateLimiter
from backend.main import create_app
from common.config import Settings
from detectors.base import Detection

URL = "/api/v1/detect/image"


class StubDetector:
    name, version = "stub", "v0"

    def __init__(self) -> None:
        self.calls = 0

    def detect(self, image: Image.Image) -> Detection:
        self.calls += 1
        return Detection(
            model=self.name,
            version=self.version,
            question="whole_image_generated",
            probability=0.9,
            band="likely_manipulated",
            uncertainty="low",
            heatmap_png=b"png",
            limitations=["An estimate, not proof."],
        )


@pytest.fixture
def client():
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    settings = Settings(
        _env_file=None,
        device="cpu",
        max_image_bytes=200_000,
        max_image_pixels=1_000_000,
        detections_per_minute=12,
    )
    return TestClient(
        create_app(settings, StubDetector(), engine, StubDetector(), StubDetector()),
        raise_server_exceptions=False,
    )


def encoded(format: str = "PNG", size=(300, 300), **options) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "red").save(buffer, format, **options)
    return buffer.getvalue()


def huge_png_header() -> bytes:
    """A tiny file that claims to be 50,000 x 50,000 pixels."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    header = struct.pack(">IIBBBBB", 50_000, 50_000, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"0"))


def upload(client, content: bytes, name: str = "a.png"):
    return client.post(URL, files={"file": (name, content)})


@pytest.mark.parametrize("format", ["PNG", "JPEG", "WEBP"])
def test_image_is_analysed_and_stored(client, format):
    response = upload(client, encoded(format), "holiday.bin")  # the extension is ignored
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "done"
    assert body["original_filename"] == "holiday.bin"
    assert body["result"]["verdict_band"] == "likely_manipulated"
    assert body["result"]["decided_by"] == "stub"
    assert body["result"]["scores"][0]["probability"] == 0.9
    assert body["explanation"]["heatmap_url"].startswith("data:image/png;base64,")
    assert body["file"] == {"format": format, "width": 300, "height": 300}
    assert body["limitations"]
    assert client.get(f"/api/v1/analysis/{body['analysis_id']}").json() == body


@pytest.mark.parametrize(
    ("content", "status"),
    [
        (b"", 422),
        (b"MZ not an image", 415),
        (b"<svg xmlns='http://www.w3.org/2000/svg'/>", 415),
        (encoded("GIF"), 415),
        (encoded("JPEG", quality=100)[:-400], 422),
        (encoded("PNG", size=(1001, 1000)), 413),
        (huge_png_header(), 413),
        (b"x" * 200_001, 413),
        (
            encoded(
                "PNG",
                save_all=True,
                append_images=[Image.new("RGB", (300, 300), "blue")],
            ),
            422,
        ),
    ],
    ids=["empty", "exe", "svg", "gif", "cut", "large", "bomb", "bytes", "animated"],
)
def test_bad_files_are_rejected_without_reaching_the_model(client, content, status):
    response = upload(client, content)
    assert response.status_code == status
    assert set(response.json()["error"]) == {"code", "message", "details"}
    assert client.app.state.image_detector.calls == 0
    assert client.get("/api/v1/analysis/history").json()["total"] == 0


def test_missing_file_is_rejected(client):
    assert client.post(URL).status_code == 422


def test_history_is_paginated_and_filtered(client):
    ids = [upload(client, encoded()).json()["analysis_id"] for _ in range(3)]
    page = client.get("/api/v1/analysis/history", params={"limit": 2, "modality": "image"}).json()
    assert page["total"] == 3
    assert [item["analysis_id"] for item in page["items"]] == ids[:0:-1]  # newest first
    assert client.get("/api/v1/analysis/history?modality=text").json()["total"] == 0
    assert client.get("/api/v1/analysis/history?limit=101").status_code == 422


def test_unknown_analysis_is_not_found(client):
    unknown = "00000000-0000-0000-0000-000000000000"
    assert client.get(f"/api/v1/analysis/{unknown}").status_code == 404


def test_missing_model_gives_a_clear_error(client):
    client.app.state.image_detector = None
    assert upload(client, encoded()).status_code == 503


def test_detections_are_rate_limited(client):
    statuses = [upload(client, encoded()).status_code for _ in range(13)]
    assert statuses == [200] * 12 + [429]
    assert client.get("/api/v1/analysis/history").status_code == 200


def test_rate_limit_is_per_client_and_expires():
    now = [0.0]
    limiter = RateLimiter(1, clock=lambda: now[0])
    limiter.check("a")
    limiter.check("b")
    with pytest.raises(HTTPException) as error:
        limiter.check("a")
    assert error.value.headers == {"Retry-After": "61"}
    now[0] = 60.0
    limiter.check("a")


def test_a_missing_probability_is_stored_as_null(client):
    detector = client.app.state.image_detector
    detector.detect = lambda _image: Detection(
        model="stub",
        version="v0",
        question="person_generated",
        probability=None,
        band="inconclusive",
        uncertainty="high",
        reasons=["No clear face was found."],
    )
    body = upload(client, encoded()).json()
    assert body["result"]["scores"][0]["probability"] is None
    stored = client.get(f"/api/v1/analysis/{body['analysis_id']}").json()
    assert stored["result"] == body["result"]


def test_the_upload_page_and_its_files_are_served(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "default-src 'self'" in page.headers["content-security-policy"]
    for name in ("style.css", "app.js", "icon.svg"):
        assert f"/static/{name}" in page.text
        assert client.get(f"/static/{name}").status_code == 200
