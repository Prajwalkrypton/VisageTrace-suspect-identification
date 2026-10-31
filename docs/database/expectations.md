# Database: expectations (Piyush)

## What you build

The Postgres 16 + pgvector layer in `database/`: migrations, a migration runner, seeding from a model export (mock now,
real on Day 4), search functions tested for correctness and speed, training-telemetry ingestion for the dashboard,
and ops scripts. The schema contract is `database/migrations/001_init.sql` (copied from
`docs/master_phase_0/material/contracts/db_schema.sql`; tested against Postgres 16 + pgvector).

Most of the code exists as tested material in this docs area. Your job is to install it, test it hard, document it,
and support Monisha. That leaves time for the database being genuinely solid.

## Placeholders you must keep working

| Placeholder | Now | Integration |
|---|---|---|
| gallery | 188 drawn placeholder faces `s-001..s-188`, mock embeddings | 188 real aligned photos and ArcFace embeddings from `model/export/` |
| active model | `mock-0.1` | `vt-...` (the seed switches `is_active`) |
| runs | MOCK runs from `make_mock_run.py` | real `model/runs/*` ingested with `--watch` during training |

## Definition of done

- `docker compose up -d db` + `python scripts/migrate.py` + `python seed/seed_mock.py` works from a clean clone.
- Tests in `database/tests/` green: schema constraints, every function, idempotent seed, ingestion, search correctness.
- Search benchmark recorded (exact vs HNSW, recall@3, latency) in `database/README.md`.
- ERD (mermaid) and a "how the backend should query" section in `database/README.md`.
- Backup/restore and reset scripts.
- Handover by Tue 3 Nov 18:00.

## Phases

| Phase | Folder | Prompts |
|---|---|---|
| 0 Migrations runner, schema tests | `phase_0_schema` | D0.1, D0.2 |
| 1 Placeholder photos, mock export, seed, search tests + benchmark | `phase_1_seed_search` | D1.1 - D1.3 |
| 2 Telemetry ingestion, ops scripts, docs, handover | `phase_2_metrics_ops` | D2.1, D2.2 |

## Priority

Day 1 by 13:00: D0.1, D0.2 and D1.1-D1.2 pushed, because Monisha's backend needs a seeded database.

## Stretch

`002_` migration adding `pg_trgm` index for subject search; a nightly `pg_dump` script; Adminer in docker compose
(behind a profile so it does not start by default).
