# Database Phase 2: validation

| Prompt | Check | Pass condition |
|---|---|---|
| D2.1 | mock runs | two MOCK runs created under model/runs (M2 and M3 style) |
| D2.1 | ingestion | counts per table printed; re-ingest gives identical counts; `--only` ingests one run |
| D2.1 | reports | a summary.json under model/reports/<name>/ lands in eval_reports |
| D2.1 | tests | tests/test_ingest.py on a temporary DB: idempotency, partial CSV (header only) handled, NaN values skipped |
| D2.2 | ops | reset_dev.py produces a full dev DB from scratch; backup then restore round-trips row counts |
| D2.2 | README | every handover section present |
| D2.2 | backend check | Monisha's /api/runs and /api/runs/{id}/series return the ingested MOCK runs |
