# Backend Phase 0: validation

| Prompt | Check | Pass condition |
|---|---|---|
| B0.1 | app starts | `uvicorn app.main:app --port 8000` starts; `GET /api/health` returns 200 JSON matching HealthResponse (db may be "down" if Docker is off, status then "degraded") |
| B0.1 | settings | changing `MAX_UPLOAD_MB` in .env changes `Settings().max_upload_mb` |
| B0.1 | CORS | preflight from http://localhost:5173 allowed, from another origin refused |
| B0.1 | request id | every response has `X-Request-ID`; error bodies contain the same id |
| B0.2 | mock pipeline | `PipelineService.identify` on two random images returns 7 stages and a 512-d unit vector |
| B0.2 | NoFaceDetected | a uniform grey CCTV-only upload maps to 422 `no_face_detected` |
| B0.2 | no torch | `python -c "import app.main, sys; assert 'torch' not in sys.modules"` |
| B0.2 | media | saved stage image is served at its `/media/queries/...` URL; `../` traversal attempt returns 404 |
| B0.2 | mock demo | `scripts/make_mock_demo.py` writes 6 demo items + demo_samples.json validating against DemoSample |
