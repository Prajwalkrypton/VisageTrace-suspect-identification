# Switching to the real model

## Environment

The backend runs inside the MODEL venv on the GPU laptop (it needs torch, onnxruntime, gfpgan):

```bash
cd model && . .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r ../backend/requirements.txt
```

`.env` changes (Pranav's laptop only, never committed):

```
MODEL_MODE=real
GALLERY_ROOT=../dataset/processed/aligned/photos
DEMO_ROOT=../dataset/demo
SEARCH_SPLITS=                     # whole gallery of 188 for the demo
```

`get_pipeline("real")` imports `visagetrace.inference.RealPipeline.from_export_dir()` which reads `model/export/`.
Startup takes 10-30 s (GFPGAN, two generators, ArcFace, warm-up). `/api/health` must show `model_mode: real` and the
`vt-...` model version.

## Data swap (order matters)

1. `python database/seed/seed_from_export.py --export model/export` (real subjects `f-xxx-xx`/`m-xxx-xx`, real
   embeddings, activates `vt-...`).
2. `python database/seed/purge_model.py --model-version mock-0.1` and delete the placeholder subjects
   (`DELETE FROM subjects WHERE subject_code LIKE 's-%'` after the purge, inside a transaction, only if no
   query_results reference them; otherwise also delete the MOCK queries first).
3. Delete MOCK runs from `model/runs/` (folders with "mock" in the name) and `model/reports/mock_val_final/`, then
   `DELETE FROM train_runs WHERE title LIKE 'MOCK%'` and `DELETE FROM eval_reports WHERE payload->>'note' LIKE 'MOCK%'`.
4. Ingest real telemetry: `python database/ingest/ingest_runs.py --runs model/runs --reports model/reports`.
5. Restart the backend.

## Real-mode smoke

- `/api/health`: real, vt-..., gallery_size 188, threshold and temperature from calibration.json.
- `/api/demo/samples`: 12 items, images served from `/media/demo/`.
- `/api/identify` with one demo case (sketch + hard CCTV): 7 stages with real images, 3 results with real photos.
  Do NOT score correctness here (demo people are test people; accuracy is measured once in T0).
- Latency of 5 identify calls (validation people's images from dataset/cctv/val/input + aligned sketches):
  p50 and p95 recorded.
- Frontend (VITE_USE_MSW=false): Investigate animates real stages; Training shows real runs; Evaluation shows
  baselines and val_final.
