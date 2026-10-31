# Endpoint behaviour

Shapes: `docs/master_phase_0/context/02_contracts.md` and `app/schemas/contract.py`. Search logic:
`docs/backend/phase_1_api_core/material/search_reference.py` (tested against Postgres + pgvector, including the two
pitfalls it handles: explicit casts for SQL function arguments, and pgvector returning `Vector` objects).

## POST /api/identify (multipart)

Fields: `sketch` (file, optional), `cctv` (file, optional), `fusion` (default "auto"), `alpha` (float, optional),
`top_k` (int 1..10, default `TOP_K_DEFAULT`).

1. Read both files with `image_io` (type, size, min dimension). Neither present -> 400 `invalid_input`.
2. `query_id = uuid4()`. `out = pipeline_service.identify(...)` (NoFaceDetected -> 422).
3. Save every stage image: `MEDIA_ROOT/queries/<query_id>/<key>.png`, collect `Stage(key, label, image_url, ms)`.
4. Search scope `splits` from `SEARCH_SPLITS` (empty = whole gallery).
   - method "score": `topk_score_level(e_s, e_c, w_sketch=out.fusion.score_weights["sketch"])`
   - otherwise: `topk(out.fused_embedding)`
5. Region scores for each hit: query face = `cctv_restored` stage image if present else `sketch_photo`; gallery photo
   read from `GALLERY_ROOT/<photo_path>` (resize to 256 if needed); `pipeline.region_scores(query_face, photo)`.
   If the photo file is missing, return `{}` for that hit (do not fail the request).
6. One transaction: insert `queries` (embeddings, fusion, alpha, has_*, stage_paths, branch_info with qualities and
   gate_hist, timings) and `query_results` round 0.
7. Return `IdentifyResponse` with `threshold` from the active model and `timings_ms` including `search` and
   `region_scores` in addition to the pipeline timings.

## GET /api/queries, GET /api/queries/{id}

- List from `v_query_history` ordered by `created_at DESC`, `limit` (max 100) and `offset`; `top1` built from the
  view columns plus the subject row; `thumbnail_url` = the `cctv_input` stage if present else `sketch_input`.
- Detail rebuilds `IdentifyResponse` from the stored row and the LATEST round of `query_results`.

## POST /api/queries/{id}/feedback

Insert into `feedback`, then collect ALL labels for this query (latest label per subject wins), base vector =
`e_fused` (for "score" queries: `norm(w * e_sketch + (1 - w) * e_cctv)`), `rocchio_rerank`, store results as
`round = previous max + 1`, return `FeedbackResponse`. Label 0 is stored but does not move the query.

## Subjects

- `GET /api/subjects?split=&q=&limit=&offset=`: `q` matches `subject_code` or `display_name` (ILIKE).
- `GET /api/subjects/{id}`.
- `POST /api/subjects`: multipart photo + display_name + attributes (JSON object of strings). Save the photo to
  `GALLERY_ROOT/enrolled/<subject_code>.png` (code `e-<6 hex>`), `pipeline.embed_gallery_photo`, insert subject
  (split "enrolled") and its embedding for the active model in one transaction.

## Runs, eval, demo

- `GET /api/runs`: from `train_runs` (summary JSON -> `best_epoch`, `best`).
- `GET /api/runs/{run_id}`: `RunDetail` = the summary fields plus `config` (train_runs.config, the run's full
  hyperparameters) and `summary` (train_runs.summary). 404 if unknown.
- `GET /api/runs/{run_id}/series?level=epoch|step&metrics=a,b`: from `train_metrics` / `train_steps`. If `metrics` is
  empty return every metric. Points sorted by x. Step level: thin to at most 2,000 points per metric.
- `GET /api/runs/{run_id}/artifacts`: from `run_artifacts`, URL `/media/runs/<path>`.
- `GET /api/eval/{name}`: from `eval_reports`; 404 if missing.
- `GET /api/demo/samples`: read `DEMO_ROOT/demo_samples.json`, validate as `DemoSample[]`.

## Health

As in B0.1. `gallery_size` = embeddings for the active model.
