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
| MP0.4 gate review + first push | PASS | 2026-10-31 | committed and pushed by Pranav |

## Model (Pranav)

| prompt | status | date | note |
|---|---|---|---|
| M0.0 project induction | PASS | 2026-10-31 | check_spec_consistency 155/155; PROJECT_UNDERSTANDING.md written; 0 mismatches |
| M0.1 environment | PASS | 2026-11-01 | torch 2.11.0+cu128 CUDA True RTX4050; imports ok; CUDA+TensorRT providers; download PASS |
| M0.2 package skeleton + material install | PASS | 2026-11-01 | 17 modules copied, 43/43 ref tests, 17/17 pytest, train_loop PASS; D-7 batch=8, D-8 mask-detach fix |
| M0.3 dataset intake + EDA | PASS | 2026-11-01 | 188/188 pairs, 100% YuNet det, cos(own)=0.383 vs cos(other)=0.043; D-9 key fix |
| M1.1 alignment + splits | PASS | 2026-11-01 | 188+188 PNGs 256×256; eye-std 1.49 px; splits 76/12/100 disjoint; lowest-overlap QC inspected — strokes on features |
| M1.2 synthetic CCTV | PASS | 2026-11-01 | 2112 images, input/occ_mask/target each 2112, no failures, 0 balance issues; masks+glasses on correct facial regions |
| M1.3 GFPGAN cache + canonical unwarp | PASS | 2026-11-01 | 2112/2112 cached; det 100% all cells; eye-err 5.91 px; 2103 gfpgan_retinaface / 9 yunet_restored; 18.0 min GPU |
| M1.4 baselines + recognizer choice | PASS | 2026-11-01 | oracle R1=1.000; raw_sketch=0.917; raw_cctv=0.943; gfpgan_cctv=0.865; B6 triggered both/degraded+glasses/degraded; weight=0.5 already applied |
| M1.5 pseudo-sketch pretrain set (optional) | todo | | |
| M2.1 GAN 1.0 trainer + smoke test | PASS | 2026-11-02 | train_id_cos=0.741 (G), g_l1 -65%, VRAM 3.811 GB @batch8, interrupt STOP-file PASS |
| M2.2 GAN 1.0 pretrain (optional) | todo | | |
| M2.3 GAN 1.0 fine-tune | FAIL | 2026-11-02 | val_rank1=0.917=raw_sketch (tied, not strictly beats); best_epoch=89 resume run, gap=0.000, LPIPS 0.230 |
| M2.4 GAN 1.0 report | PASS | 2026-11-02 | reports/gan_sketch/REPORT.md; 19 plots; 3 sample grids; progress.gif; 5 findings |
| M3.1 GAN 2.0 trainer + smoke test | PASS | 2026-11-02 | 11/11 tests, smoke 3ep clean (G=64.4M), per_cell+mask_head OK, VRAM 4.509 GB @batch8, feedback logged |
| M3.2 GAN 2.0 train | PASS* | 2026-11-03 | fix run val_rank1=0.812 (mask-composite + w_nce0.1 killed the NCE@15 collapse); beats gfpgan on glasses/degraded (0.833>0.750); mask IoU 0.910, det 1.0; still < gfpgan 0.865/raw 0.943 overall mean (both/*, mask/degraded) |
| M3.3 GAN 2.0 report | PASS | 2026-11-03 | reports/gan_cctv/REPORT.md; 21 plots; 3 sample grids; progress.gif; 5 findings; per-cell table vs gfpgan/raw |
| M4.1 embeddings cache + fusion | PASS | 2026-11-03 | F3 gate fused rank-1=1.000 > sketch 0.917 & cctv 0.812; both/degraded 1.000; gate ships (+2/96 over F4 0.979); modality-missing exact; fusion.json+gate exported |
| M4.2 calibration + validation report | PASS | 2026-11-03 | T=0.010 (lb), ECE=0.0082, thr=0.2877 (FAR1%), TAR@thr=1.000, bal_acc=0.995; 9-system summary.json; 10 plots (reliability, cmc, roc, 7 heatmaps); REPORT.md |
| M4.3 RealPipeline + export + demo set | PASS | 2026-11-03 | model_version vt-2026.11.03-r1; export reload cosine 1.000>0.999; RealPipeline 7/7 tests; demo 12 ids/24 samples/36 imgs; bench mean 1291 ms p95 1546 ms <2000 (VRAM 1.55 GB); interface imports w/o torch PASS. Conflicts: check_structure asserts export manifest still mock (stale Phase-0 gate, M4.3 writes real); check_spec_consistency needs PYTHONUTF8 + has pre-existing gan_sketch.yaml in_ch gap |
| M5.1 diagnose and targeted fine-tune | PASS | 2026-11-04 | diagnose->branch B1 (gan1 0.917 ties raw_sketch); retrained w_id_max8/nce10 run 20261103-2121 best ep109=0.917; TIES incumbent on rank-1, worse AUC/F1/SSIM/LPIPS -> did not win, keep 20261102-0110, no M4 re-run; config reverted; D-M5.1 logged |
| M5.2 ablations | PASS | 2026-11-04 | 14/16 rows filled (A4/E1 skipped); A2 rank1=0.917 (id/NCE no effect on 12-id val); B4 rank1=0.781 < B3 0.812 (GFPGAN helps); fusion gate 1.000 beats all branches; reports/ablations/{md,png,summary.json} |
| M5.3 freeze | PASS | 2026-11-04 | export vt-2026.11.04-r1 (reload cos 1.000); MODEL_CARD.md written; RUNS.md shipped runs marked; test-split grep clean (all hits in allowed: intake/cache/gen/export/demo); model frozen until T0 |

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
| F0.1 Vite + TS + Tailwind + shadcn | PASS | 2026-11-03 | strict TS build, lint, vitest pass, contracts SHA256 verified, shadcn zinc |
| F0.2 design system + app shell | PASS | 2026-11-03 | sidebar 240/56, header 56px, status chips, 3-col investigate, empty/error/skeleton states |
| F0.3 API client + MSW | PASS | 2026-11-03 | typed fetch client, hooks with TanStack Query, MSW v2 handlers for all endpoints, unit tests green |
| F1.1 evidence panel | PASS | 2026-11-03 | 3-col layout, dropzones, demo picker, fusion controls, FormData tests 12/12 pass |
| F1.2 pipeline animation | PASS | 2026-11-03 | usePipelineAnimation, Lane, StageTile, Connector, FusionNode, SearchNode, QualityStrip; vitest 16/16 pass |
| F1.3 results + feedback + compare | PASS | 2026-11-03 | MatchCard, BeforeAfter, CompareDialog, ResultsPanel (re-rank), QueryDetailPage; vitest 24/24 pass |
| F2.1 history + gallery | PASS | 2026-11-03 | HistoryTable (server pagination, IST tooltips), GalleryGrid (cards + sheets), EnrolDialog; vitest 32/32 pass |
| F2.2 training dashboard | PASS | 2026-11-03 | 10-tab dashboard, RunPicker, KpiTiles, MetricChart (EMA+logY), SampleScrubber, PlotGallery, Config; vitest 39/39 pass |
| F2.3 evaluation + system pages | PASS | 2026-11-03 | SystemsTable (sortable+bold best+CI+significance), CmcChart, RocChart, CellHeatmap (4x2), AblationChart, ReliabilityChart, SystemPage; vitest 44/44 pass |
| F3.1 polish, a11y, responsive | PASS | 2026-11-03 | Visual audit (1440x900 screens captured), code-split Training & Eval (bundle 899kB), alt text compliance, keyboard focus rings |
| F3.2 tests + handover | PASS | 2026-11-03 | 14/14 test suites green (44 tests), bundle 899kB, byte-identical contracts verified, README written |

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
