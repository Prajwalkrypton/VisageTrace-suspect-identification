# Contracts (the interfaces everyone codes against)

Files: `docs/master_phase_0/material/contracts/`. They are tested: the SQL was applied to Postgres 16 + pgvector
and queried, the fixtures validate against the Pydantic models, and the TypeScript types compile against the fixtures.

| Contract | File | Producer | Consumer | Copied to |
|---|---|---|---|---|
| Model interface | `model_interface.py` | model | backend | `model/visagetrace/interface.py` |
| REST schemas | `api_schemas.py` | backend | frontend | `backend/app/schemas/contract.py` |
| TS types | `api_types.ts` | backend | frontend | `frontend/src/api/types.ts` |
| DB schema + functions | `db_schema.sql` | database | backend, model | `database/migrations/001_init.sql` |
| Example payloads | `fixtures/*.json` | backend | frontend (MSW), backend tests | `frontend/src/mocks/fixtures/` |
| Export format | `export_format.md` | model | database seed, backend | n/a |

## REST API (base `/api`, JSON snake_case, errors use `ErrorResponse`)

| Method | Path | Request | Response |
|---|---|---|---|
| GET | `/api/health` | | `HealthResponse` |
| POST | `/api/identify` | multipart: `sketch` file?, `cctv` file?, `fusion` (auto\|fixed\|quality\|score\|sketch_only\|cctv_only, default auto), `alpha` float?, `top_k` int=3 | `IdentifyResponse` |
| GET | `/api/queries?limit=20&offset=0` | | `Page[QueryHistoryItem]` |
| GET | `/api/queries/{query_id}` | | `IdentifyResponse` (latest round) |
| POST | `/api/queries/{query_id}/feedback` | `FeedbackRequest` | `FeedbackResponse` |
| GET | `/api/subjects?split=&q=&limit=50&offset=0` | | `Page[Subject]` |
| GET | `/api/subjects/{id}` | | `Subject` |
| POST | `/api/subjects` | multipart: `photo` file, `display_name`, `attributes` (JSON string) | `Subject` (split `enrolled`) |
| GET | `/api/runs` | | `RunSummary[]` |
| GET | `/api/runs/{run_id}` | | `RunDetail` (summary + full config = hyperparameters) |
| GET | `/api/runs/{run_id}/series?level=epoch&metrics=a,b` | | `RunSeries` |
| GET | `/api/runs/{run_id}/artifacts` | | `Artifact[]` |
| GET | `/api/eval/{name}` | name: baselines, val_final, test_final, ablations | `EvalReport` |
| GET | `/api/demo/samples` | | `DemoSample[]` |
| GET | `/media/{path}` | static files: queries/, gallery/, runs/, demo/ | image bytes |

Error codes: 400 `invalid_input`, 404 `not_found`, 413 `file_too_large`, 415 `unsupported_media_type`,
422 `no_face_detected`, 503 `model_unavailable` or `db_unavailable`.

## Identify behaviour (backend owns, model and DB provide pieces)

1. Validate: at least one file; png/jpg/webp; size <= MAX_UPLOAD_MB.
2. `out = pipeline.identify(sketch, cctv, fusion, alpha)` (model interface).
3. Save every `out.stages[i].image` to `MEDIA_ROOT/queries/<query_id>/<key>.png`.
4. Search: if `fusion.method == "score"` call `search_gallery_score(e_s, e_c, w)`, else `search_gallery(fused, k)`.
5. Probabilities: `gallery_cosines(...)` -> softmax(cos / T) with T from the active `model_registry` row.
   `above_threshold = cosine >= threshold`.
6. Region scores: `pipeline.region_scores(query_face, gallery_photo)` for each top-k subject, where query_face is
   the `cctv_restored` stage if present, else `sketch_photo`.
7. Insert `queries` + `query_results` (round 0), return `IdentifyResponse`.

Feedback: store the label, re-rank with Rocchio (beta 0.5, gamma 0.25) using gallery embeddings of subjects marked
1 (relevant) and -1 (rejected), exclude rejected subjects, store as round + 1.

## Stage keys (fixed order, frontend animates in this order)

`sketch_input, sketch_aligned, sketch_photo, cctv_input, cctv_enhanced, cctv_occlusion_mask, cctv_restored`

## Embeddings

512 float32, L2-normalised, ArcFace space. Gallery embedding = ArcFace of the aligned ground-truth photo.
`model_version` ties gallery rows to the model that produced them; exactly one model is active.
