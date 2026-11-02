"""Frontend fixtures must have the same key set as the live responses (recursive; free-form maps are skipped)."""
import json

import pytest

from tests.conftest import FIXTURES_DIR, make_png

pytestmark = pytest.mark.skipif(not FIXTURES_DIR.exists(), reason="frontend fixtures not present")

FREE_FORM = {"config", "summary", "payload", "series", "best", "quality", "region_scores", "timings_ms", "attributes", "score_weights"}


def keys(obj, prefix=""):
    out = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(prefix + k)
            if k not in FREE_FORM:
                out |= keys(v, prefix + k + ".")
    elif isinstance(obj, list) and obj:
        out |= keys(obj[0], prefix)
    return out


def load(name):
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def test_health(client):
    assert keys(client.get("/api/health").json()) == keys(load("health.json"))


def test_demo(client):
    assert keys(client.get("/api/demo/samples").json()) == keys(load("demo_samples.json"))


def test_error(client):
    assert keys(client.get("/api/nope").json()) == keys(load("error.json"))


def test_identify_and_detail(client, needs_db):
    files = {"sketch": ("s.png", make_png(1), "image/png"), "cctv": ("c.png", make_png(2), "image/png")}
    live = client.post("/api/identify", files=files).json()
    assert keys(live) == keys(load("identify_response.json"))
    assert keys(client.get(f"/api/queries/{live['query_id']}").json()) == keys(load("identify_response.json"))


def test_queries_page(client, needs_db):
    live = client.get("/api/queries").json()
    assert live["items"], "run an identify first"
    assert keys(live) == keys(load("queries_page.json"))


def test_runs(client, needs_db):
    live = client.get("/api/runs").json()
    if not live:
        pytest.skip("no runs ingested")
    assert keys(live) == keys(load("runs.json"))
    rid = live[0]["run_id"]
    assert keys(client.get(f"/api/runs/{rid}").json()) == keys(load("run_detail.json"))
    assert keys(client.get(f"/api/runs/{rid}/series").json()) == keys(load("run_series.json"))
    arts = client.get(f"/api/runs/{rid}/artifacts").json()
    if arts:
        assert keys(arts) == keys(load("run_artifacts.json"))
