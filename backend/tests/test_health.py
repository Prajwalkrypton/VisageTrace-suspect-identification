def test_health_returns_valid_contract(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ("ok", "degraded")
    assert data["model_mode"] == "mock"
    assert data["db"] in ("ok", "down")
    assert "gallery_size" in data
    assert "threshold" in data
    assert "temperature" in data
    assert "X-Request-ID" in response.headers


def test_cors_preflight(client):
    headers = {
        "Origin": "http://localhost:5173",
        "Access-Control-Request-Method": "GET",
    }
    response = client.options("/api/health", headers=headers)
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_cors_unauthorized_origin(client):
    headers = {
        "Origin": "http://malicious-site.com",
        "Access-Control-Request-Method": "GET",
    }
    response = client.options("/api/health", headers=headers)
    assert response.headers.get("access-control-allow-origin") != "http://malicious-site.com"

