# backend/

FastAPI service between the frontend and the model. It accepts sketch and CCTV uploads, calls the model pipeline
(`MODEL_MODE=mock|real`), runs pgvector gallery search through the database's SQL functions, stores queries and
feedback rounds, and serves media. Port 8000. Owner: Monisha. Plans: [docs/backend/](../docs/backend/).

## How to run (mock mode)

```bash
docker compose up -d db                      # from the repo root, Postgres on 5433
cp .env.example .env                         # once
python -m venv backend/.venv                 # Python 3.11+ (3.12 tested)
backend/.venv/bin/pip install -r backend/requirements.txt pytest-cov      # Windows: backend\.venv\Scripts\...
DATABASE_URL=postgresql://visage:visage@localhost:5433/visagetrace python database/scripts/reset_dev.py   # migrate + seed mock + runs
cd backend && .venv/bin/python -m uvicorn app.main:app --port 8000
```

Without the database the API still starts: `/api/health` reports `degraded`/`db: down` and DB endpoints return 503
`db_unavailable`. Once the database is back the next request works without restarting uvicorn.

Tests: `cd backend && python -m pytest -q --cov=app`. DB-backed tests (`test_flow.py`, parts of
`test_contract_keys.py`) skip themselves when the database is not running or not seeded.
Other scripts: `scripts/make_mock_demo.py` (demo images), `scripts/bench_identify.py` (latency, needs the API running),
`scripts/export_openapi.py` (writes `openapi.json`).

## Environment variables (read from the repo-root `.env` by `app/config.py`)

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | `postgresql://visage:visage@localhost:5433/visagetrace` | Postgres DSN |
| `MODEL_MODE` | `mock` | `mock` or `real` |
| `MODEL_PACKAGE_PATH` | `../model` | added to `sys.path` to import `visagetrace.interface` |
| `MODEL_EXPORT_DIR` | `../model/export` | real-mode export folder |
| `MEDIA_ROOT` | `./media` | stage images are written to `queries/<query_id>/` |
| `GALLERY_ROOT` | `../database/seed/placeholder_photos` | gallery photos (real: `../dataset/processed/aligned/photos`) |
| `RUNS_ROOT` / `REPORTS_ROOT` | `../model/runs` / `../model/reports` | served at `/media/runs`, `/media/reports` |
| `DEMO_ROOT` | `./media/demo_mock` | demo samples (real: `../dataset/demo`) |
| `CORS_ORIGINS` | `http://localhost:5173` | comma separated |
| `MAX_UPLOAD_MB` | `10` | per-file upload limit |
| `TOP_K_DEFAULT` | `3` | default `top_k` |
| `SEARCH_SPLITS` | empty | comma separated splits to search; empty = whole gallery |

## Endpoints

| Method and path | Example |
|---|---|
| GET `/api/health` | `curl localhost:8000/api/health` |
| POST `/api/identify` | `curl -F sketch=@s.png -F cctv=@c.png -F fusion=auto -F top_k=3 localhost:8000/api/identify` |
| GET `/api/queries?limit=20&offset=0` | `curl "localhost:8000/api/queries?limit=5"` |
| GET `/api/queries/{id}` | `curl localhost:8000/api/queries/<query_id>` |
| POST `/api/queries/{id}/feedback` | `curl -H 'Content-Type: application/json' -d '{"subject_id":12,"label":-1}' localhost:8000/api/queries/<query_id>/feedback` |
| GET `/api/subjects?split=&q=` | `curl "localhost:8000/api/subjects?split=test&q=s-1"` |
| GET `/api/subjects/{id}` | `curl localhost:8000/api/subjects/1` |
| POST `/api/subjects` | `curl -F photo=@p.png -F display_name=Name -F 'attributes={"note":"x"}' localhost:8000/api/subjects` |
| GET `/api/runs`, `/api/runs/{run_id}` | `curl localhost:8000/api/runs` |
| GET `/api/runs/{run_id}/series?level=epoch&metrics=a,b` | `curl "localhost:8000/api/runs/<run_id>/series?level=step"` |
| GET `/api/runs/{run_id}/artifacts` | `curl localhost:8000/api/runs/<run_id>/artifacts` |
| GET `/api/eval/{name}` | `curl localhost:8000/api/eval/val_final` |
| GET `/api/demo/samples` | `curl localhost:8000/api/demo/samples` |
| GET `/media/...` | `queries/`, `runs/`, `reports/`, `demo/` static; `gallery/<subject_code>` via DB lookup |

Errors are always `ErrorResponse` with the `X-Request-ID` value: 400 `invalid_input`, 404 `not_found`,
413 `file_too_large`, 415 `unsupported_media_type`, 422 `no_face_detected` or `invalid_input` (validation),
503 `model_unavailable` or `db_unavailable`, 500 `internal_error` (generic detail, traceback only in the log).

## Switching to real mode

Set `MODEL_MODE=real`, `GALLERY_ROOT` and `DEMO_ROOT` in `.env`, seed the real export
(`database/seed/seed_from_export.py --export ../model/export`), activate the model venv and run
`pip install -r backend/requirements.txt` in it, then start uvicorn from `backend/`.
The backend never imports torch; only `visagetrace.interface` is imported.

## Known limitations

- `/api/identify` holds a process-wide lock around the pipeline, so parallel requests are served one at a time.
- Feedback re-ranks return `region_scores: {}` for rounds above 0 (regions are computed on round 0 only).
- Enrolled photos are written to `GALLERY_ROOT/enrolled/`; if embedding fails after that, the file is left behind.
- Status of the DB-backed test gates is recorded in `docs/status/logs/backend.md`.
