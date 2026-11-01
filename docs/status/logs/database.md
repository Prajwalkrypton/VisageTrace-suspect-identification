# Database (Piyush): log

Only this area's owner (and their AI agent) edits this file, so it never causes merge conflicts.
Pranav may add answers under Questions.

## Run log

Appended by the agent at the end of every prompt (format in CLAUDE.md). Humans may add manual steps
(e.g. "committed backend phase 1").

| time (IST) | prompt | gate | who | key number or note |
|---|---|---|---|---|
| 2026-11-01 23:00 | D0.1 | PASS | Piyush | pgvector 0.8.7; migrate.py status/apply/reset/re-apply OK |
| 2026-11-01 23:00 | D0.2 | PASS | Piyush | pytest 12/12 green; temp DB lifecycle correct |
| 2026-11-01 23:30 | D1.1 | PASS | Piyush | 188 PNGs 256x256; mock export validated (shapes, unit norms, csv columns) |
| 2026-11-01 23:30 | D1.2 | PASS | Piyush | mock-0.1 seeded; v_gallery_stats=188; splits 76/12/100; idempotent; purge_model.py tested |
| 2026-11-01 23:30 | D1.3 | PASS | Piyush | 50-query correctness; prob sum=1; bench script run (188/5k rows); bench rows cleaned |
| 2026-11-01 23:55 | D2.1 | PASS | Piyush | 2 MOCK runs (M2/M3); 708 epoch / 4218 step / 64 artifacts; idempotent re-ingest; NaN skipped |
| 2026-11-01 23:55 | D2.2 | PASS | Piyush | reset_dev/backup/restore/db_stats scripts; README complete; 31/31 tests green |

## Daily updates

Newest at the top, by 21:00 every day.

```
### 2026-11-01
Done: D0.1 PASS, D0.2 PASS, D1.1 PASS, D1.2 PASS, D1.3 PASS, D2.1 PASS, D2.2 PASS
Today/next: handover complete — all database phases done
Blocked: none
NOTE FOR MONISHA: Full database is ready. Run `docker compose up -d db && DATABASE_URL=postgresql://visage:visage@localhost:5433/visagetrace python database/scripts/reset_dev.py` to get a full dev DB with 188 gallery subjects (mock-0.1 active) + 2 MOCK training runs. GALLERY_ROOT=database/seed/placeholder_photos. RUNS_ROOT=model/runs. All 31 tests pass.
```

## Questions

Ask here instead of guessing; tag who should answer and tell them. Answers go under the question. Never delete a
question; mark it answered.

```
### Q-D1 [open] to Monisha, 2026-11-01
Question: Can you confirm that GET /api/runs and GET /api/runs/{id}/series return data from the two MOCK runs
  (20261101-0900_M2_mock_gan1 and 20261101-0900_M3_mock_gan2) once your backend is running?
Context: Runs are ingested into train_runs / train_metrics / train_steps / run_artifacts.
  DATABASE_URL=postgresql://visage:visage@localhost:5433/visagetrace.
  Start DB: docker compose up -d db, then python database/scripts/reset_dev.py.
Answer (Monisha, <date>): ...
```
