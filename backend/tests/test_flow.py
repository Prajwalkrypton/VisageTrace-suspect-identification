"""End-to-end API tests against the seeded mock database. Skipped when the database is not available."""
import json

import pytest

from app.db.pool import db_manager
from app.schemas.contract import (
    Artifact, DemoSample, FeedbackResponse, HealthResponse, IdentifyResponse, Page, QueryHistoryItem,
    RunDetail, RunSeries, RunSummary, Subject,
)
from tests.conftest import make_png

pytestmark = pytest.mark.usefixtures("needs_db")


def identify(client, sketch=True, cctv=True, **data):
    files = {}
    if sketch:
        files["sketch"] = ("s.png", make_png(1), "image/png")
    if cctv:
        files["cctv"] = ("c.png", make_png(2), "image/png")
    resp = client.post("/api/identify", files=files, data=data)
    assert resp.status_code == 200, resp.text
    return IdentifyResponse(**resp.json())


def assert_close(a, b, path=""):
    """Equality that tolerates float32 round-trips through REAL columns."""
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            assert_close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            assert_close(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert a == pytest.approx(b, abs=1e-5), path
    else:
        assert a == b, path


def test_health_ok(client):
    h = HealthResponse(**client.get("/api/health").json())
    assert h.status == "ok" and h.db == "ok" and h.gallery_size > 0


def test_identify_both(client):
    r = identify(client)
    assert [s.key for s in r.stages] == [
        "sketch_input", "sketch_aligned", "sketch_photo", "cctv_input", "cctv_enhanced", "cctv_occlusion_mask", "cctv_restored"]
    assert len(r.results) == 3
    probs = [m.probability for m in r.results]
    assert probs == sorted(probs, reverse=True) and all(0 <= p <= 1 for p in probs)
    assert "search" in r.timings_ms and "region_scores" in r.timings_ms
    for s in r.stages:
        assert client.get(s.image_url).status_code == 200


def test_identify_single_inputs(client):
    s = identify(client, cctv=False)
    assert len(s.stages) == 3 and s.fusion.method == "sketch_only"
    c = identify(client, sketch=False)
    assert len(c.stages) == 4 and c.fusion.method == "cctv_only"


@pytest.mark.parametrize("fusion,alpha", [("auto", None), ("fixed", "0.7"), ("quality", None), ("score", None), ("sketch_only", None), ("cctv_only", None)])
def test_each_fusion(client, fusion, alpha):
    data = {"fusion": fusion}
    if alpha:
        data["alpha"] = alpha
    r = identify(client, **data)
    assert len(r.results) == 3
    if fusion == "fixed":
        assert r.fusion.alpha == pytest.approx(0.7, abs=1e-3)


def test_top_k(client):
    assert len(identify(client, top_k="5").results) == 5


def test_persistence_history_detail(client):
    r = identify(client)
    with db_manager.get_connection() as conn:
        assert conn.execute("SELECT count(*) FROM queries WHERE id = %s", (str(r.query_id),)).fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM query_results WHERE query_id = %s AND round = 0", (str(r.query_id),)).fetchone()[0] == 3
    page = Page[QueryHistoryItem](**client.get("/api/queries?limit=5").json())
    assert page.items[0].query_id == r.query_id and page.items[0].thumbnail_url
    detail = IdentifyResponse(**client.get(f"/api/queries/{r.query_id}").json())
    a, b = r.model_dump(mode="json"), detail.model_dump(mode="json")
    for d in (a, b):
        d.pop("timings_ms")
        for s in d["stages"]:
            s.pop("ms")
    assert_close(a, b)
    assert client.get("/api/queries/00000000-0000-0000-0000-000000000000").status_code == 404


def test_feedback_rerank(client):
    r = identify(client)
    top1, top2 = r.results[0].subject.id, r.results[1].subject.id
    fb = FeedbackResponse(**client.post(f"/api/queries/{r.query_id}/feedback", json={"subject_id": top1, "label": -1}).json())
    assert fb.round == 1 and top1 not in [m.subject.id for m in fb.results]
    fb2 = FeedbackResponse(**client.post(f"/api/queries/{r.query_id}/feedback", json={"subject_id": top2, "label": 1}).json())
    assert fb2.round == 2 and fb2.results[0].subject.id == top2
    assert IdentifyResponse(**client.get(f"/api/queries/{r.query_id}").json()).round == 2
    assert client.post(f"/api/queries/{r.query_id}/feedback", json={"subject_id": 999999, "label": 1}).status_code == 404
    assert client.post(f"/api/queries/{r.query_id}/feedback", json={"subject_id": top1, "label": 5}).status_code == 422


def test_subjects(client):
    page = Page[Subject](**client.get("/api/subjects?split=test&limit=5").json())
    assert page.total > 0 and all(s.split == "test" for s in page.items)
    code = page.items[0].subject_code
    found = Page[Subject](**client.get(f"/api/subjects?q={code}").json())
    assert any(s.subject_code == code for s in found.items)
    assert Subject(**client.get(f"/api/subjects/{page.items[0].id}").json()).id == page.items[0].id
    assert client.get("/api/subjects/99999999").status_code == 404
    assert client.get(f"/media/gallery/{code}").status_code == 200
    assert client.get("/media/gallery/nope").status_code == 404


def test_enroll_subject(client):
    resp = client.post("/api/subjects", files={"photo": ("p.png", make_png(9), "image/png")},
                       data={"display_name": "Enrolled Test", "attributes": json.dumps({"note": "pytest"})})
    assert resp.status_code == 200, resp.text
    s = Subject(**resp.json())
    try:
        assert s.split == "enrolled" and s.subject_code.startswith("e-") and s.attributes == {"note": "pytest"}
        assert client.get(s.photo_url).status_code == 200
        with db_manager.get_connection() as conn:
            assert conn.execute("SELECT count(*) FROM gallery_embeddings WHERE subject_id = %s", (s.id,)).fetchone()[0] == 1
        bad = client.post("/api/subjects", files={"photo": ("p.png", make_png(9), "image/png")},
                          data={"display_name": "x", "attributes": "not json"})
        assert bad.status_code == 400
    finally:
        with db_manager.get_connection() as conn:
            with conn.transaction():
                conn.execute("DELETE FROM subjects WHERE id = %s", (s.id,))


def test_runs_eval_demo(client):
    runs = [RunSummary(**r) for r in client.get("/api/runs").json()]
    if runs:
        rid = runs[0].run_id
        assert RunDetail(**client.get(f"/api/runs/{rid}").json()).config is not None
        series = RunSeries(**client.get(f"/api/runs/{rid}/series?level=step").json())
        assert all(len(p) <= 2000 for p in series.series.values())
        RunSeries(**client.get(f"/api/runs/{rid}/series?level=epoch&metrics=nope").json())
        [Artifact(**a) for a in client.get(f"/api/runs/{rid}/artifacts").json()]
    assert client.get("/api/runs/does-not-exist").status_code == 404
    assert client.get("/api/runs/does-not-exist/series").status_code == 404
    assert client.get("/api/eval/does-not-exist").status_code == 404
    assert [DemoSample(**d) for d in client.get("/api/demo/samples").json()]
