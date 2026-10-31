# Database Phase 1: validation

| Prompt | Check | Pass condition |
|---|---|---|
| D1.1 | placeholder photos | 188 PNGs 256x256 in seed/placeholder_photos, visually distinct (open 3) |
| D1.1 | mock export | manifest, calibration, fusion json, subjects.csv (188 rows), embeddings.npy (188, 512) unit norm |
| D1.2 | seed | v_gallery_stats: mock-0.1 active with 188 embeddings; subjects per split 76/12/100 |
| D1.2 | idempotent | second seed run: same counts, no duplicates |
| D1.2 | activation swap | seeding a second export (copy of mock with model_version mock-0.2) makes it active and mock-0.1 inactive |
| D1.2 | purge | purge_model.py removes a model and its embeddings, refuses to purge the active one without --force |
| D1.3 | correctness | 50 random queries: DB top-3 == numpy top-3 |
| D1.3 | benchmark | table for 188 and 5,000 rows (seq vs HNSW latency, recall@3); bench rows deleted afterwards |
| all | backend unblocked | Monisha confirms her tests run on this seed (note in PROGRESS.md) |
