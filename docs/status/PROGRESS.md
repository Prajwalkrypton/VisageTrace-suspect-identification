# Progress board

Updated by the agent after each prompt (gate column). Edit ONLY your own area's table. Run logs, daily updates and
questions live in `docs/status/logs/<area>.md` (see `docs/status/README.md`).
Status values: `todo`, `running`, `PASS`, `FAIL`, `skipped (reason)`.

Start date: Sat 31 Oct 2026. Demo: Wed 4 Nov 2026.

## Master Phase 0 (Pranav)

| prompt | status | date | note |
|---|---|---|---|
| MP0.1 root files and skeleton | PASS | 2026-10-31 | check_structure 59/59 |
| MP0.2 contracts and mock mode | PASS | 2026-10-31 | check_structure 59/59, check_spec_consistency 155/155 |
| MP0.3 status board and handover | PASS | 2026-10-31 | check_structure 61/61 with --db; git clean confirmed |
| MP0.4 gate review + first push | todo | | |

## Model (Pranav)

| prompt | status | date | note |
|---|---|---|---|
| M0.0 project induction | todo | | |
| M0.1 environment | todo | | |
| M0.2 package skeleton + material install | todo | | |
| M0.3 dataset intake + EDA | todo | | |
| M1.1 alignment + splits | todo | | |
| M1.2 synthetic CCTV | todo | | |
| M1.3 GFPGAN cache + canonical unwarp | todo | | |
| M1.4 baselines + recognizer choice | todo | | |
| M1.5 pseudo-sketch pretrain set (optional) | todo | | |
| M2.1 GAN 1.0 trainer + smoke test | todo | | |
| M2.2 GAN 1.0 pretrain (optional) | todo | | |
| M2.3 GAN 1.0 fine-tune | todo | | |
| M2.4 GAN 1.0 report | todo | | |
| M3.1 GAN 2.0 trainer + smoke test | todo | | |
| M3.2 GAN 2.0 train | todo | | |
| M3.3 GAN 2.0 report | todo | | |
| M4.1 embeddings cache + fusion | todo | | |
| M4.2 calibration + validation report | todo | | |
| M4.3 RealPipeline + export + demo set | todo | | |
| M5.1 diagnose and targeted fine-tune | todo | | |
| M5.2 ablations | todo | | |
| M5.3 freeze | todo | | |

## Backend (Monisha)

| prompt | status | date | note |
|---|---|---|---|
| B0.1 project scaffold + config | PASS | 2026-11-02 | error map, request id, CORS tests green; DB-down path verified |
| B0.2 model adapter + media store | PASS | 2026-11-02 | 7 stages, 422 no_face, media traversal 404; no torch import |
| B1.1 db access layer | PASS | 2026-11-02 | search/feedback services + repos; 91% cov |
| B1.2 identify endpoint | PASS | 2026-11-02 | all fusion methods; p50 1081 ms p95 1122 ms (20 seq); 5 parallel ok |
| B1.3 queries, feedback, subjects | PASS | 2026-11-02 | history/detail match; feedback rounds; enrol searchable |
| B1.4 runs, eval, demo, media | PASS | 2026-11-02 | runs/series/artifacts/demo vs ingested mock runs |
| B2.1 errors, logging, limits | PASS | 2026-11-02 | 22 error-map/db-down/logging tests green |
| B2.2 test suite + perf | PASS | 2026-11-02 | 56 passed, 91% cov; fixture keys match; openapi.json exported |
| B2.3 handover | PASS | 2026-11-02 | README done; no torch import; db-down/restart verified live |

## Frontend (Prajwal)

| prompt | status | date | note |
|---|---|---|---|
| F0.1 Vite + TS + Tailwind + shadcn | todo | | |
| F0.2 design system + app shell | todo | | |
| F0.3 API client + MSW | todo | | |
| F1.1 evidence panel | todo | | |
| F1.2 pipeline animation | todo | | |
| F1.3 results + feedback + compare | todo | | |
| F2.1 history + gallery | todo | | |
| F2.2 training dashboard | todo | | |
| F2.3 evaluation + system pages | todo | | |
| F3.1 polish, a11y, responsive | todo | | |
| F3.2 tests + handover | todo | | |

## Database (Piyush)

| prompt | status | date | note |
|---|---|---|---|
| D0.1 migrations runner | PASS | 2026-11-01 | pgvector 0.8.7; status/apply/reset/re-apply all correct |
| D0.2 schema tests | PASS | 2026-11-01 | pytest 12/12 green; temp DB created and dropped |
| D1.1 placeholder photos + mock export | PASS | 2026-11-01 | 188 PNGs 256x256; export validated 7/7; unit norms OK |
| D1.2 seed from export | PASS | 2026-11-01 | mock-0.1 active; 188 emb; splits 76/12/100; idempotent; purge_model.py |
| D1.3 search tests + benchmark | PASS | 2026-11-01 | 50 query correctness; prob sum=1; bench table in README |
| D2.1 training telemetry ingestion | PASS | 2026-11-01 | 2 MOCK runs; 708 epoch / 4218 step / 64 artifact; idempotent; NaN skipped |
| D2.2 ops scripts + handover | PASS | 2026-11-01 | reset_dev / backup / restore / db_stats; README complete; 31 tests green |

## Integration and final testing (Pranav)

| prompt | status | date | note |
|---|---|---|---|
| I0.1 contract conformance | todo | | |
| I1.1 real model in backend | todo | | |
| I1.2 real gallery + telemetry | todo | | |
| I2.1 end-to-end tests | todo | | |
| I2.2 one-command run | todo | | |
| T0.1 frozen test evaluation | todo | | |
| T0.2 final report + figures | todo | | |
| T1.1 system QA | todo | | |
| T1.2 demo rehearsal + sign-off | todo | | |
