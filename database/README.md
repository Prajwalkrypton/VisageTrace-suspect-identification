# database/

Postgres 16 + pgvector schema, migrations, seeds, and telemetry ingestion. Owned by Piyush (database).

This folder contains the database migration files, seed scripts for the mock and real gallery, and ingest scripts that load training telemetry from `model/runs/` into the database. The schema is in `migrations/001_init.sql`. Run via Docker Compose (`docker compose up -d db`) on port 5433.

See [docs/database/](../docs/database/) for phase plans, prompts, and validation checklists.
