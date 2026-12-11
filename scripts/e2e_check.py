"""
End-to-end API check against a running backend (mock or real). Checks plumbing, contract shapes and latency.
It never reports accuracy (demo people are test people; accuracy is measured once in Final Testing T0).

    python e2e_check.py --base http://localhost:8000 [--n 12]

Needs: httpx, pydantic, and backend/app/schemas/contract.py on the path (run from the repo root).
Target location: docs stays the source; copy to scripts/e2e_check.py at the repo root.
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path.cwd() / "backend"))
from app.schemas import contract as C  # noqa: E402

results = []


def check(name, ok, info=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name:50s} {info}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    c = httpx.Client(base_url=a.base, timeout=60)

    h = C.HealthResponse.model_validate(c.get("/api/health").json())
    check("health ok", h.status == "ok" and h.db == "ok", f"{h.model_mode} {h.model_version} gallery {h.gallery_size}")

    demos = [C.DemoSample.model_validate(d) for d in c.get("/api/demo/samples").json()]
    check("demo samples", len(demos) > 0, f"{len(demos)} samples")

    lat, first_qid = [], None
    for d in demos[: a.n]:
        files = {}
        for field, url in (("sketch", d.sketch_url), ("cctv", d.cctv_url)):
            if url:
                r = c.get(url)
                files[field] = (Path(url).name, r.content, r.headers.get("content-type", "image/png"))
        t = time.perf_counter()
        r = c.post("/api/identify", files=files, data={"fusion": "auto", "top_k": "3"})
        lat.append((time.perf_counter() - t) * 1000)
        if r.status_code != 200:
            check(f"identify {d.id}", False, f"{r.status_code} {r.text[:120]}")
            continue
        res = C.IdentifyResponse.model_validate(r.json())
        first_qid = res.query_id  # track the most recent query so it appears in the newest-first history page
        stage_ok = all(c.get(s.image_url).status_code == 200 for s in res.stages)
        probs = [m.probability for m in res.results]
        check(f"identify {d.id}", len(res.results) == 3 and stage_ok and probs == sorted(probs, reverse=True),
              f"{len(res.stages)} stages, method {res.fusion.method}, {lat[-1]:.0f} ms")
        for m in res.results:
            if c.get(m.subject.photo_url).status_code != 200:
                check(f"gallery photo {m.subject.subject_code}", False)
    if lat:
        p95 = sorted(lat)[max(0, int(len(lat) * 0.95) - 1)]
        check("latency p95 < 3000 ms", p95 < 3000, f"p50 {statistics.median(lat):.0f} ms, p95 {p95:.0f} ms")

    if first_qid:
        page = C.Page[C.QueryHistoryItem].model_validate(c.get("/api/queries", params={"limit": 5}).json())
        check("history lists the query", any(i.query_id == first_qid for i in page.items))
        det = C.IdentifyResponse.model_validate(c.get(f"/api/queries/{first_qid}").json())
        top = det.results[0].subject.id
        fb = C.FeedbackResponse.model_validate(
            c.post(f"/api/queries/{first_qid}/feedback", json={"subject_id": top, "label": -1}).json())
        check("feedback removes rejected top-1", all(m.subject.id != top for m in fb.results), f"round {fb.round}")

    for code, path in (("no files -> 400", None), ("gif -> 415", "gif")):
        if path is None:
            r = c.post("/api/identify", data={"fusion": "auto"})
            check(code, r.status_code == 400 and "error" in r.json())
        else:
            r = c.post("/api/identify", files={"cctv": ("x.gif", b"GIF89a", "image/gif")})
            check(code, r.status_code == 415)

    runs = c.get("/api/runs").json()
    check("runs listed", isinstance(runs, list) and len(runs) > 0, f"{len(runs)} runs")
    if runs:
        rid = runs[0]["run_id"]
        det = C.RunDetail.model_validate(c.get(f"/api/runs/{rid}").json())
        check("run detail has hyperparameters", len(det.config) > 0, f"{len(det.config)} config groups")
        s = C.RunSeries.model_validate(c.get(f"/api/runs/{rid}/series", params={"level": "epoch"}).json())
        check("run series", len(s.series) > 0, f"{len(s.series)} metrics")
        arts = [C.Artifact.model_validate(x) for x in c.get(f"/api/runs/{rid}/artifacts").json()]
        check("artifacts served", all(c.get(x.url).status_code == 200 for x in arts[:5]), f"{len(arts)} artifacts")

    print(f"\nRESULT: {'PASS' if all(results) else 'FAIL'} ({sum(results)}/{len(results)})")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
