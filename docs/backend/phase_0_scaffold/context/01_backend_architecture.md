# Backend architecture

## Stack

Python 3.11, FastAPI, Uvicorn, Pydantic v2 + pydantic-settings, psycopg 3 (+ psycopg-pool) with `pgvector.psycopg`,
NumPy, OpenCV headless, Pillow, pytest + httpx. No ORM: the database contract is SQL functions and views.

## Layout

```
backend/
├── app/
│   ├── main.py                 create_app(): settings, logging, CORS, routers, static mounts, exception handlers, lifespan
│   ├── config.py               Settings(BaseSettings) reading ../.env (all keys from .env.example)
│   ├── deps.py                 get_settings, get_pool, get_pipeline_service (FastAPI dependencies)
│   ├── errors.py               ApiError(status, code, detail) + handlers -> ErrorResponse JSON with request_id
│   ├── logging_setup.py        JSON-ish single-line logs with request_id, method, path, status, ms
│   ├── schemas/contract.py     COPIED contract, never edited here
│   ├── services/
│   │   ├── pipeline_service.py loads the model interface once; thread lock around identify(); maps NoFaceDetected
│   │   ├── media_service.py    save stage PNGs, build /media URLs, safe path resolution
│   │   ├── search_service.py   top-k, probabilities (softmax with T), threshold flag, score-level variant
│   │   ├── feedback_service.py Rocchio re-rank
│   │   └── image_io.py         bytes -> BGR ndarray (EXIF transpose, size and type checks)
│   ├── db/
│   │   ├── pool.py             ConnectionPool with pgvector registered on every connection
│   │   └── repo/               subjects.py, queries.py, models.py, runs.py, evals.py
│   └── api/routes/             health.py, identify.py, queries.py, subjects.py, runs.py, evals.py, demo.py, media.py
├── scripts/make_mock_demo.py   draws simple synthetic sketch/CCTV demo images + demo_samples.json into media/demo_mock
├── tests/
├── requirements.txt
└── README.md
```

## Model adapter (pipeline_service.py)

```python
sys.path.insert(0, str(settings.model_package_path))          # ../model
from visagetrace.interface import get_pipeline, NoFaceDetected, STAGE_KEYS
pipeline = get_pipeline(settings.model_mode)                   # once, at startup (lifespan)
with self._lock:                                              # one GPU, one query at a time
    out = pipeline.identify(sketch, cctv, fusion, alpha)
```
`NoFaceDetected` -> `ApiError(422, "no_face_detected", ...)`. Any other ValueError -> 400 `invalid_input`.
Model load failure -> app starts, `/api/health` reports `status: degraded`, identify returns 503 `model_unavailable`.
Run `identify` in the threadpool (plain `def` route or `run_in_threadpool`) so the event loop stays free.

## Media

| URL prefix | Disk root | How |
|---|---|---|
| `/media/queries/<query_id>/<stage_key>.png` | `MEDIA_ROOT/queries/` | StaticFiles mount |
| `/media/gallery/<subject_code>` | `GALLERY_ROOT/<subjects.photo_path>` | route: look up the subject, FileResponse |
| `/media/runs/<run_id>/<path>` | `RUNS_ROOT` | StaticFiles mount |
| `/media/reports/<path>` | `REPORTS_ROOT` | StaticFiles mount |
| `/media/demo/<file>` | `DEMO_ROOT` | StaticFiles mount |

Never build file paths from user input without resolving and checking they stay under the root.
Uploaded originals are saved as `sketch_input.png` / `cctv_input.png` like every other stage.

## Ports and CORS

Uvicorn on 8000. CORS origins from `CORS_ORIGINS` (default `http://localhost:5173`).
