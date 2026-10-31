# Hardening

## Error map (complete)

| Situation | Status | error code |
|---|---|---|
| no file in identify, bad fusion value, alpha outside [0,1], top_k outside 1..10, bad JSON in attributes | 400 | `invalid_input` |
| unknown query, subject, run, eval name, media file | 404 | `not_found` |
| upload larger than MAX_UPLOAD_MB | 413 | `file_too_large` |
| not png/jpeg/webp | 415 | `unsupported_media_type` |
| NoFaceDetected from the pipeline | 422 | `no_face_detected` (detail names which image) |
| FastAPI validation errors | 422 | `invalid_input` (detail lists the fields) |
| model failed to load | 503 | `model_unavailable` |
| database unreachable | 503 | `db_unavailable` |
| anything else | 500 | `internal_error` (detail generic, full traceback only in the log) |

## Logging

One line per request: time, request_id, method, path, status, ms, query_id when present. Pipeline timings at INFO.
No image bytes or embeddings in logs.

## Tests and performance

- `pytest -q` green, coverage report for `app/` (target 80% lines; `pip install pytest-cov`).
- Contract test: for every fixture in `frontend/src/mocks/fixtures`, the matching live endpoint response has the same
  key set (recursive, values may differ).
- Load: 20 sequential identify calls with both images, p95 under 1.5 s in mock mode. 5 parallel calls complete without
  error (the pipeline lock serialises them).
- Export OpenAPI to `backend/openapi.json` (`app.openapi()`), commit it so the frontend can diff against it.

## Handover README sections

How to run (mock), environment variables table, endpoints table with one curl each, how to switch to real mode
(MODEL_MODE=real, GALLERY_ROOT, DEMO_ROOT, run inside the model venv with `pip install -r backend/requirements.txt`),
known limitations.
