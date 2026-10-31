# Backend Phase 1: validation

Prerequisite: database running and seeded with the mock export (Database Phase 1). If Piyush's seed is not ready
yet, B1.1 includes a temporary fixture loader for tests only (tests/conftest.py), removed once the seed exists.

| Prompt | Check | Pass condition |
|---|---|---|
| B1.1 | pool + pgvector | repo functions return numpy vectors (via `as_numpy`) and accept numpy inputs |
| B1.1 | search port | `search_service.topk` reproduces the reference results on the seeded DB (s-151 style test) |
| B1.2 | identify both | 200, 7 stages, 3 results, probabilities descending and in [0,1], stage URLs fetchable |
| B1.2 | identify one input | sketch only -> 3 stages, fusion sketch_only; cctv only -> 4 stages, cctv_only |
| B1.2 | each fusion method | auto, fixed (alpha honoured), quality, score, sketch_only, cctv_only all return 200 |
| B1.2 | errors | no files 400; .gif 415; 11 MB 413; blank grey CCTV-only 422 no_face_detected |
| B1.2 | persistence | queries row + 3 query_results rows round 0 |
| B1.3 | history + detail | new query appears first in /api/queries; detail equals the identify response (ignoring timings) |
| B1.3 | feedback | rejecting the top-1 removes it from the next round; round increments; confirming a subject lifts it |
| B1.3 | subjects | list with split filter and search; enrol a photo -> appears with split enrolled and is searchable |
| B1.4 | runs/eval/demo | endpoints return contract shapes from ingested mock data; demo samples validate |
| all | contract | every response validates against app/schemas/contract.py in tests |
