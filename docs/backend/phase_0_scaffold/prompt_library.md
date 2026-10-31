# Backend Phase 0: scaffold, config, model adapter, media (Monisha, Day 1 morning)

Setup once: Python 3.11, Docker Desktop. From the repo root: `cp .env.example .env` (if not done),
`docker compose up -d db`. Start Claude Code in the repo root.

---

## B0.1 Project scaffold and configuration

Model: Sonnet. Expected: 25 min.

~~~
Follow CLAUDE.md. Read docs/backend/expectations.md, docs/backend/phase_0_scaffold/context/01_backend_architecture.md,
docs/backend/phase_0_scaffold/material/rules.md and docs/master_phase_0/context/02_contracts.md.
Work only in backend/.
1. Create backend/.venv (Python 3.11), install backend/requirements.txt (add pydantic-settings and psycopg-pool if
   missing; lower bounds only).
2. Create the layout from the architecture doc: main.py (create_app + lifespan), config.py (Settings for every key in
   ../.env.example, paths resolved relative to the backend folder), errors.py (ApiError + handlers producing
   ErrorResponse with request_id), logging_setup.py (request middleware: X-Request-ID header, one log line per request
   with method, path, status, ms), deps.py, empty routers for every route file.
3. Implement GET /api/health now: db ping via pool (status "degraded" + db "down" if unreachable, never crash),
   model_mode from settings, model_version/threshold/temperature from the active model_registry row when the DB is up
   (fallback "unknown", 0.30, 0.05), gallery_size from v_gallery_stats.
4. tests/test_health.py and tests/test_settings.py with httpx TestClient.
Gate: B0.1 rows of docs/backend/phase_0_scaffold/tests/validation.md.
~~~

---

## B0.2 Model adapter, image IO, media store, mock demo

Model: Sonnet. Expected: 30 min.

~~~
Follow CLAUDE.md. Read docs/backend/phase_0_scaffold/context/01_backend_architecture.md (Model adapter, Media) and
model/visagetrace/interface.py.
1. services/pipeline_service.py: loads get_pipeline(settings.model_mode) at startup via MODEL_PACKAGE_PATH, thread
   lock around identify, maps NoFaceDetected -> ApiError 422 no_face_detected, ValueError -> 400 invalid_input, load
   failure -> health degraded and 503 model_unavailable on use.
2. services/image_io.py: bytes -> BGR uint8 with EXIF transpose (Pillow), allowed types png/jpeg/webp (415 otherwise),
   size limit MAX_UPLOAD_MB (413), minimum 64x64 (400).
3. services/media_service.py: save_stage(query_id, key, bgr) -> URL; safe resolve for every media root; mounts for
   /media/queries, /media/runs, /media/reports, /media/demo, and the /media/gallery/{subject_code} route (DB lookup of
   photo_path under GALLERY_ROOT; 404 if missing).
4. scripts/make_mock_demo.py: draws 6 synthetic demo identities with OpenCV (simple line-drawn face for the sketch, a
   blurred colour face with a drawn mask or glasses for the CCTV), saves to media/demo_mock/, writes demo_samples.json
   matching the DemoSample contract (expected_subject_code s-001..s-006 so they match the mock seed).
5. Tests: tests/test_pipeline_service.py, tests/test_media.py (traversal returns 404), tests/test_image_io.py.
Gate: B0.2 rows.
~~~
