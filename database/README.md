# database/

Postgres 16 + pgvector schema, migrations, seeds, and telemetry ingestion for VisageTrace. Owned by Piyush.

## Quick start

```bash
# 1. Start the database
docker compose up -d db          # starts visagetrace-db on port 5433

# 2. Create virtualenv (Python 3.11)
python3.11 -m venv database/.venv
database/.venv/bin/pip install -r database/requirements.txt pytest

# 3. Copy environment variables
cp .env.example .env             # from repo root

# 4. One-command fresh dev database (migrate + seed + mock runs + ingest):
DATABASE_URL=postgresql://visage:visage@localhost:5433/visagetrace \
  database/.venv/bin/python database/scripts/reset_dev.py

# Or step by step:
DATABASE_URL=... database/.venv/bin/python database/scripts/migrate.py
DATABASE_URL=... database/.venv/bin/python database/seed/seed_mock.py
DATABASE_URL=... database/.venv/bin/python database/ingest/ingest_runs.py \
  --runs model/runs --reports model/reports

# Run tests
DATABASE_URL=... database/.venv/bin/pytest database/tests/ -q
```

## ERD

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

## How the backend must query

The backend **never** writes raw similarity SQL. It calls only these functions and views:

| Function / View | Signature | Purpose |
|---|---|---|
| `search_gallery` | `(q vector(512), k int, p_model_version text, p_splits text[])` | Top-k cosine results for one fused query vector |
| `gallery_cosines` | `(q vector(512), p_model_version text, p_splits text[])` | All cosines — needed for softmax probabilities |
| `search_gallery_score` | `(q_sketch vector(512), q_cctv vector(512), w_sketch float8, k int, p_model_version text, p_splits text[])` | Score-level fusion: weighted sum of two cosines |
| `active_model_version()` | `() → text` | Returns the `model_version` with `is_active = TRUE` |
| `v_query_history` | view | Latest-round top-1 for every past query |
| `v_gallery_stats` | view | Embedding count and split count per model |

**Calling conventions — always use explicit casts to avoid "function does not exist" errors:**

```python
from pgvector.psycopg import register_vector
register_vector(conn)

# Top-k search
rows = conn.execute(
    "SELECT * FROM search_gallery(%s::vector, %s::int, NULL, %s::text[])",
    (embedding_list, k, splits_list),  # splits_list can be None
).fetchall()

# All cosines for softmax
rows = conn.execute(
    "SELECT * FROM gallery_cosines(%s::vector, NULL, NULL)",
    (embedding_list,),
).fetchall()

# Score-level fusion
rows = conn.execute(
    "SELECT * FROM search_gallery_score(%s::vector, %s::vector, %s::float8, %s::int, NULL, NULL)",
    (e_sketch, e_cctv, w_sketch, k),
).fetchall()

# Convert pgvector Vector object to numpy
emb = row[0].to_numpy() if hasattr(row[0], "to_numpy") else np.asarray(row[0])
```

## Schema overview

| Table | Purpose |
|---|---|
| `model_registry` | One row per model version; exactly one has `is_active = TRUE` (partial unique index) |
| `subjects` | 188 people; split in ('train','val','test','distractor','sanity','enrolled') |
| `gallery_embeddings` | 512-d ArcFace vectors, HNSW index (cosine, m=16, ef=64) |
| `queries` | Every investigator query; CHECK (has_sketch OR has_cctv) |
| `query_results` | Top-k results per round (round 0 = initial, 1+ = after feedback) |
| `feedback` | Investigator labels: -1 not him / 0 unsure / 1 likely |
| `train_runs` | One row per training run folder under `model/runs/` |
| `train_metrics` | Epoch-level metrics, long format (run_id, epoch, metric, value) |
| `train_steps` | Step-level metrics, every 10th iteration |
| `run_artifacts` | Paths to plots, samples, GIFs, reports relative to RUNS_ROOT |
| `eval_reports` | Named JSON eval reports (baselines, val_final, test_final, ablations) |
| `schema_migrations` | Migration version log |

## Seeding

### Mock seed (default for all teammates)

```bash
DATABASE_URL=... python database/seed/seed_mock.py
```

Creates `seed/placeholder_photos/` (188 drawn 256×256 PNGs) and `seed/mock_export/`, then seeds `mock-0.1`
into the database and activates it. Set `GALLERY_ROOT=database/seed/placeholder_photos` in `.env`.

### Activation swap

```bash
# Seed a second model and make it active (mock-0.1 becomes inactive):
python database/seed/seed_from_export.py --export path/to/other_export
```

### Purging a model

```bash
python database/seed/purge_model.py --model-version mock-0.1
# Add --force to purge the currently active model
```

### Real seed (Integration I1.2, run by Pranav)

```bash
python database/seed/seed_from_export.py --export ../model/export
```

Validates shapes and unit norms, upserts 188 real subjects, inserts `vt-...` embeddings, activates the real model.

## Telemetry ingestion

```bash
# One-off after training:
python database/ingest/ingest_runs.py \
  --runs ../model/runs \
  --reports ../model/reports

# Single run only:
python database/ingest/ingest_runs.py --runs ../model/runs --only 20261102-1030_M2_gan1

# Live during training (re-ingests every 60 s so the dashboard updates):
python database/ingest/ingest_runs.py --runs ../model/runs --watch 60
```

Artifact paths are stored relative to `RUNS_ROOT`; the backend serves them at `/media/runs/<path>`.  
Ingestion is idempotent: a run is deleted and fully re-inserted on every call.  
NaN and Inf values are skipped rather than stored.

## Ops scripts

All scripts read `DATABASE_URL` via `migrate.database_url()` and print a final `PASS`/`FAIL` line.

| Script | What it does |
|---|---|
| `scripts/migrate.py` | Apply pending migrations / show status / reset schema |
| `scripts/reset_dev.py` | Full reset: drop + migrate + seed mock + create MOCK runs + ingest |
| `scripts/backup.py` | `docker exec pg_dump -Fc` into `database/backups/<timestamp>.dump` |
| `scripts/restore.py <file>` | `pg_restore --clean --if-exists` from a dump file |
| `scripts/db_stats.py` | Row counts, index sizes, active model, latest ingested run |
| `scripts/bench_search.py` | Latency + recall benchmark at 188 and 5,000 rows; writes table to README |

```bash
DATABASE_URL=... python database/scripts/backup.py
DATABASE_URL=... python database/scripts/restore.py database/backups/20261101-120000.dump
DATABASE_URL=... python database/scripts/db_stats.py
```

## Search benchmark

| Gallery size | Method | p50 (ms) | p95 (ms) | recall@3 |
|---|---|---|---|---|
| 188 | seq scan | 2.92 | 5.39 | 0.530 |
| 188 | HNSW | 3.02 | 6.63 | 0.530 |
| 5000 | seq scan | 3.52 | 4.72 | 1.000 |
| 5000 | HNSW | 3.58 | 5.79 | 1.000 |

At < 1,000 rows the Postgres planner naturally prefers the exact seq scan over HNSW — this is correct and fast.
HNSW recall@3 vs exact is 1.00 at 5,000 rows. Force the index with `SET enable_seqscan = off` only in benchmarks.

## Migration rules

- Files are in `database/migrations/`, named `001_init.sql`, `002_...sql`, etc.
- Never edit an applied migration — add a new numbered file instead.
- Each migration ends with `INSERT INTO schema_migrations (version) VALUES ('...')`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `port 5433 already in use` | `docker ps` — change `POSTGRES_PORT` in `.env` if another container uses 5433 |
| `extension "vector" does not exist` | Image must be `pgvector/pgvector:pg16`, not plain `postgres:16` |
| `function search_gallery does not exist` | Use explicit casts: `%s::vector`, `%s::int`, `%s::text[]` |
| `Vector` object instead of numpy array | Call `.to_numpy()` or wrap with `np.asarray()` |
| `NotNullViolation` on embeddings | Embeddings must be float32 and L2-normalised before inserting |
| `could not connect to server` | Run `docker compose up -d db` and wait for the healthcheck (`healthy`) |
