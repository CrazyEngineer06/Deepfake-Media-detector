import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from backend import main
from common.config import Settings

LIMIT = 1000


class StubDetector:
    name, version = "stub", "v0"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "database_is_available", lambda _: True)
    settings = Settings(_env_file=None, device="cpu", max_request_bytes=LIMIT)
    app = main.create_app(
        settings,
        image_detector=StubDetector(),
        text_detector=StubDetector(),
        video_detector=StubDetector(),
    )

    @app.post("/echo-size")
    async def echo_size(request: Request) -> int:
        return len(await request.body())

    @app.post("/json")
    async def takes_json(payload: dict[str, int]) -> int:
        return len(payload)

    @app.get("/crash")
    async def crash() -> None:
        raise RuntimeError("secret detail")

    return TestClient(app, raise_server_exceptions=False)


def error_code(response):
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message", "details"}
    return body["error"]["code"]


def test_health_reports_device_and_database(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "database": "ok",
        "device": {"type": "cpu", "name": "CPU"},
        "models": {"stub": "v0"},
    }


def test_health_is_degraded_without_a_database(client, monkeypatch):
    monkeypatch.setattr(main, "database_is_available", lambda _: False)
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["database"] == "unavailable"


def test_request_at_the_limit_is_accepted(client):
    assert client.post("/echo-size", content=b"x" * LIMIT).json() == LIMIT


def test_declared_oversized_request_is_rejected(client):
    response = client.post("/echo-size", content=b"x" * (LIMIT + 1))
    assert response.status_code == 413
    assert error_code(response) == "content_too_large"


@pytest.mark.parametrize("path", ["/echo-size", "/json"])
def test_oversized_request_without_a_declared_length_is_rejected(client, path):
    chunks = (b"x" * 400 for _ in range(4))  # a generator is sent without Content-Length
    response = client.post(path, content=chunks)
    assert "content-length" not in response.request.headers
    assert response.status_code == 413
    assert error_code(response) == "content_too_large"


def test_not_found_uses_the_error_format(client):
    response = client.get("/nope")
    assert response.status_code == 404
    assert error_code(response) == "not_found"


def test_validation_error_does_not_repeat_the_input(client):
    response = client.post("/json", json={"a": "private-text"})
    assert response.status_code == 422
    assert error_code(response) == "unprocessable_content"
    assert "private-text" not in response.text


def test_crash_hides_internal_details(client):
    response = client.get("/crash")
    assert response.status_code == 500
    assert error_code(response) == "internal_server_error"
    assert "secret detail" not in response.text
