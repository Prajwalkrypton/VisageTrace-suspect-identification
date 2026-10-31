# Database Phase 2: telemetry ingestion, ops, handover (Piyush, Day 2)

---

## D2.1 Training telemetry ingestion

Model: Sonnet. Expected: 30 min.

~~~
Follow CLAUDE.md. Read docs/database/phase_2_metrics_ops/context/01_ingestion_and_ops.md,
docs/model/shared/training_protocol.md section 4 and docs/model/shared/metrics_and_plots.md (eval report payload).
Copy docs/database/phase_2_metrics_ops/material/{ingest_runs.py, make_mock_run.py} to database/ingest/ unchanged.
Create the two MOCK runs (M2 default, M3 with --mask --epochs 60). Write one MOCK eval report to
model/reports/mock_val_final/summary.json: the payload of the fixture eval_report.json plus "name": "val_final".
Ingest, re-ingest, print counts. Write tests/test_ingest.py per the D2.1 rows.
model/runs and model/reports are Pranav's folders: never commit the MOCK files you create there (model/runs is
gitignored; leave model/reports/mock_val_final/ out of your commits; Integration I1.2 deletes it).
Gate: D2.1 rows.
~~~

---

## D2.2 Ops scripts and handover

Model: Sonnet. Expected: 35 min.

~~~
Follow CLAUDE.md. Write database/scripts/{reset_dev.py, backup.py, restore.py, db_stats.py} as specified in context/01.
Test reset_dev from an empty database and a backup/restore round trip. Complete database/README.md with every handover
section. Ask Monisha (Questions section of docs/status/logs/database.md, and message her) to confirm /api/runs works on the ingested data.
Update PROGRESS.md (database table) and post a daily update in docs/status/logs/database.md.
Gate: D2.2 rows. Then Piyush commits database/ and tells Pranav.
~~~
