# Database design

## Entities

```mermaid
erDiagram
    model_registry ||--o{ gallery_embeddings : "model_version"
    subjects ||--o{ gallery_embeddings : "subject_id"
    model_registry ||--o{ queries : "model_version"
    queries ||--o{ query_results : "query_id"
    subjects ||--o{ query_results : "subject_id"
    queries ||--o{ feedback : "query_id"
    subjects ||--o{ feedback : "subject_id"
    train_runs ||--o{ train_metrics : "run_id"
    train_runs ||--o{ train_steps : "run_id"
    train_runs ||--o{ run_artifacts : "run_id"
    model_registry { text model_version PK  text mode  real temperature  real threshold  bool is_active }
    subjects { int id PK  text subject_code UK  text split  text photo_path  jsonb attributes }
    gallery_embeddings { int id PK  int subject_id FK  text model_version FK  vector_512 emb }
    queries { uuid id PK  text fusion_method  vector_512 e_sketch  vector_512 e_cctv  vector_512 e_fused  jsonb stage_paths }
    query_results { uuid query_id FK  int round  int rank  int subject_id FK  real cosine  real probability }
    feedback { int id PK  uuid query_id FK  int subject_id FK  smallint label }
    train_runs { text run_id PK  text phase  jsonb summary }
    train_metrics { text run_id FK  int epoch  text metric  float value }
    train_steps { text run_id FK  int step  text metric  float value }
    run_artifacts { text run_id FK  text kind  text name  text path }
    eval_reports { text name PK  jsonb payload }
```

## Key decisions (already in the contract)

- Embeddings are `vector(512)`, cosine distance (`<=>`), HNSW index `vector_cosine_ops` (m 16, ef_construction 64).
- Embeddings are tied to a `model_version`; exactly one model is active (partial unique index). Swapping the real model
  in is a seed + activation, no schema change.
- Gallery reads go through `search_gallery`, `gallery_cosines`, `search_gallery_score`, `active_model_version()` and the
  views `v_query_history`, `v_gallery_stats`. The backend never writes its own similarity SQL.
- Telemetry is stored in long format (`run_id, epoch|step, metric, value`) so any new metric needs no migration.
- `query_results.round` keeps every feedback re-rank.

## Known pitfalls (found while testing the contract)

- Pass Python floats to `search_gallery_score` as `%s::float8` or rely on the DOUBLE PRECISION parameter (fixed in the
  contract). Pass `k` as `%s::int` and splits as `%s::text[]` to avoid "function does not exist" errors from
  psycopg's type inference.
- pgvector-python may return `Vector` objects; convert with `.to_numpy()`.
- With under ~1,000 rows the planner usually prefers a sequential scan over HNSW. That is correct and fast. Use
  `SET enable_seqscan = off` only in the benchmark to prove the index works.

## Migration rules

Numbered files in `database/migrations/` (`001_init.sql`, `002_...`). Never edit an applied migration; add a new one.
Each migration ends with its own `INSERT INTO schema_migrations`. The runner also records it.
