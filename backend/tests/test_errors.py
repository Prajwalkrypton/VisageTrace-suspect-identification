import cv2
import numpy as np
import pytest

from app.api.routes import health
from app.db.pool import db_manager
from app.main import app
from app.schemas.contract import ErrorResponse
from app.services.pipeline_service import pipeline_service
from fastapi.testclient import TestClient

from tests.conftest import make_image, make_png


def assert_error(resp, status, code):
    assert resp.status_code == status, resp.text
    body = ErrorResponse(**resp.json())
    assert body.error == code
    assert body.request_id and body.request_id == resp.headers["X-Request-ID"]
    return body


def test_identify_no_files(client):
    assert_error(client.post("/api/identify"), 400, "invalid_input")


@pytest.mark.parametrize("data", [{"fusion": "bogus"}, {"alpha": "1.5"}, {"alpha": "-0.1"}, {"top_k": "0"}, {"top_k": "11"}])
def test_identify_bad_params(client, data):
    resp = client.post("/api/identify", files={"sketch": ("s.png", make_png(), "image/png")}, data=data)
    assert_error(resp, 400, "invalid_input")


def test_identify_unsupported_type(client):
    resp = client.post("/api/identify", files={"sketch": ("s.gif", make_image("GIF"), "image/gif")})
    assert_error(resp, 415, "unsupported_media_type")


def test_identify_too_large(client):
    resp = client.post("/api/identify", files={"cctv": ("c.png", b"0" * (11 * 1024 * 1024), "image/png")})
    assert_error(resp, 413, "file_too_large")


def test_identify_tiny_image(client):
    resp = client.post("/api/identify", files={"cctv": ("c.png", make_png(size=32), "image/png")})
    assert_error(resp, 400, "invalid_input")


def test_identify_no_face(client):
    ok, buf = cv2.imencode(".png", np.full((256, 256, 3), 128, np.uint8))
    resp = client.post("/api/identify", files={"cctv": ("c.png", buf.tobytes(), "image/png")})
    body = assert_error(resp, 422, "no_face_detected")
    assert "cctv" in body.detail


def test_not_found_route(client):
    assert_error(client.get("/api/nope"), 404, "not_found")


def test_validation_error_is_invalid_input(client):
    body = assert_error(client.get("/api/queries?limit=abc"), 422, "invalid_input")
    assert "limit" in body.detail


def test_model_unavailable(client, monkeypatch):
    monkeypatch.setattr(pipeline_service, "pipeline", None)
    resp = client.post("/api/identify", files={"sketch": ("s.png", make_png(), "image/png")})
    assert_error(resp, 503, "model_unavailable")


@pytest.fixture
def db_down(monkeypatch):
    monkeypatch.setattr(db_manager, "dsn", "postgresql://visage:visage@127.0.0.1:1/visagetrace")
    monkeypatch.setattr(db_manager, "pool", None)


def test_db_down_health_degraded(client, db_down):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "degraded" and data["db"] == "down"


@pytest.mark.parametrize("method,path", [("get", "/api/queries"), ("get", "/api/subjects"), ("get", "/api/runs"), ("get", "/api/eval/baselines")])
def test_db_down_endpoints_503(client, db_down, method, path):
    assert_error(getattr(client, method)(path), 503, "db_unavailable")


def test_db_down_identify_503(client, db_down):
    resp = client.post("/api/identify", files={"sketch": ("s.png", make_png(), "image/png")})
    assert_error(resp, 503, "db_unavailable")


def test_internal_error_is_generic(monkeypatch):
    def boom():
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(health, "get_health", boom, raising=False)
    app.router.routes.append(__import__("fastapi").routing.APIRoute("/api/_boom", boom, methods=["GET"]))
    try:
        with TestClient(app, raise_server_exceptions=False) as c:
            body = assert_error(c.get("/api/_boom"), 500, "internal_error")
        assert "secret" not in body.detail
    finally:
        app.router.routes.pop()


def test_request_id_echoed_when_safe(client):
    resp = client.get("/api/health", headers={"X-Request-ID": "abc-123"})
    assert resp.headers["X-Request-ID"] == "abc-123"
    resp = client.get("/api/health", headers={"X-Request-ID": "bad id\twith spaces"})
    assert resp.headers["X-Request-ID"] != "bad id\twith spaces"


def test_log_line_has_request_id_and_ms(client, caplog):
    import logging
    with caplog.at_level(logging.INFO, logger="visagetrace.backend"):
        resp = client.get("/api/health")
    lines = [r.getMessage() for r in caplog.records if "request_id=" in r.getMessage()]
    assert any(resp.headers["X-Request-ID"] in l and " ms=" in l and "status=200" in l for l in lines)
