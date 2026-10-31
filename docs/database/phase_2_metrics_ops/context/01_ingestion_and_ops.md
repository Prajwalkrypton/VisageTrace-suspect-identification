# Telemetry ingestion and operations

## Ingestion (tested material: ingest_runs.py, make_mock_run.py)

- Source: `model/runs/<run_id>/` (format in `docs/model/shared/training_protocol.md` section 4) and
  `model/reports/<name>/summary.json` (eval payload format in `docs/model/shared/metrics_and_plots.md`).
- `ingest_runs.py` writes `train_runs`, `train_metrics` (epoch level), `train_steps` (step level), `run_artifacts`
  (plots, gif, samples, summary, anomalies), `eval_reports`. Idempotent per run; `--watch 60` re-ingests during training
  so the dashboard updates live.
- Artifact paths are stored relative to `RUNS_ROOT`; the backend serves them at `/media/runs/<path>`.
- `make_mock_run.py` writes MOCK runs (GAN 1.0 style and GAN 2.0 style with `--mask`) with plausible curves and
  placeholder PNGs, so backend and frontend have data. Its CSVs are also valid input for the model's real plot renderer.
- Tested result on the contract schema: 2 mock runs -> 708 epoch values, 4,218 step values, 64 artifacts.

## Ops scripts (database/scripts/)

| Script | Does |
|---|---|
| `migrate.py` | apply / status / reset (from Phase 0) |
| `reset_dev.py` | reset schema, migrate, seed_mock, mock runs, ingest: a fresh dev database in one command |
| `backup.py` | `docker exec visagetrace-db pg_dump -Fc` to `database/backups/<timestamp>.dump` (folder is gitignored) |
| `restore.py <file>` | `pg_restore --clean --if-exists` into the container |
| `db_stats.py` | table row counts, index sizes, active model, latest ingested run |

All scripts read `DATABASE_URL` via `migrate.database_url()` and print a final PASS/FAIL line.

## README sections for handover

Quick start, ERD, "How the backend must query" (functions and views with signatures and the cast rules),
seeding (mock and real), ingestion (one-off and `--watch`), ops scripts, search performance table, troubleshooting
(port in use, extension missing, function does not exist errors, Vector type).
