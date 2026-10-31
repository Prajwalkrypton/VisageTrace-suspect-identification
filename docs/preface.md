# VisageTrace: preface

Project: "Investigating the Efficacy of Forensic Facial Reconstructions: A Dual Approach Using Sketches and CCTV Images"
Deep Learning EL, R.V. College of Engineering. Build window: Sat 31 Oct to Wed 4 Nov 2026.

| Person | Role |
|---|---|
| Pranav V Jambur | Coordinator. Model training, evaluation, integration, final testing |
| Monisha | Backend (FastAPI) |
| Prajwal | Frontend (React, TypeScript, shadcn/ui) |
| Piyush | Database (Postgres + pgvector) |

---

## 1. What we are building

An investigator has up to two pieces of evidence about an unknown person: a forensic sketch and a CCTV frame. The frame
may be blurred, dark, or show the person wearing a mask or sunglasses. VisageTrace turns both into the same face
"language", combines them, and searches a database of known people. It returns the 3 most likely people with their
photos, a calibrated confidence, a pass or fail against a match threshold, and a per-region comparison (eyes, brows,
nose, mouth, jaw). Every intermediate image is shown, animated stage by stage, on a professional dashboard. The
dashboard also shows every training curve and evaluation result.

## 2. The approach in one table

| Step | Sketch branch | CCTV branch |
|---|---|---|
| Prepare | align to one fixed 256 x 256 face frame | detect the face, GFPGAN v1.4 restoration (frozen; contains the StyleGAN2 prior) |
| Generate | GAN 1.0: pix2pix U-Net with self-attention turns the sketch into a photo (trained) | GAN 2.0: U-Net with gated convolutions and an occlusion-mask head removes masks and glasses (trained) |
| Describe | ArcFace (frozen) gives a 512-number identity vector + 4 quality signals | same |
| Combine | a learned gate decides, for each of the 512 numbers, how much to trust the sketch versus the CCTV ("suppress or raise"); a missing input is handled | |
| Search | cosine similarity in Postgres + pgvector, top 3, probability via a temperature fitted on validation | |

Why this design:
- 188 people cannot train GFPGAN or StyleGAN, so those are used pretrained and frozen. Only the two pix2pix-style
  generators, a 0.4 M-parameter fusion gate and one temperature are trained.
- The feedback loop is real and differentiable: an identity loss and a retrieval loss (InfoNCE against all training
  people) reward each generator when its output ranks the right person first. Validation rank-1 picks checkpoints. The
  investigator's feedback re-ranks results in the app.
- One recognizer (FaceNet) is used inside the training losses and a different one (ArcFace) for search and evaluation,
  so a generator is never graded by the network it was optimised to please.

## 3. Data

- CUHK student part of the CUHK Face Sketch Database (CUFS): 188 people, one photo and one artist sketch each.
  Kaggle mirror: https://www.kaggle.com/datasets/arbazkhan971/cuhk-face-sketch-database-cufs
- Split by person, seed 42, stratified by sex: 76 train, 12 validation, 100 test (the standard 88/100 protocol with
  validation carved out of the 88). The 100 test people are the "100 people" database in our original diagram.
- Synthetic CCTV made by a tested script in about 25 seconds: every person gets every one of 8 conditions
  (no cover, mask, sunglasses, both; each clean or degraded). Training people get 2 versions per condition.
  2,112 images, with exact occlusion masks and pixel-aligned clean targets for training.
- The test split is used exactly once, in Final Testing, with a frozen model.

Honest limitations we state in the paper: CUFS sketches were drawn while looking at the photo, so they are easier than
real witness sketches; the synthetic CCTV comes from the same single photo that is in the database; 100 test people
give wide confidence intervals (we report them); the recognizer is weaker on East Asian faces according to its own
benchmark.

## 4. Training: what you will see

Every training run writes one folder with its config, step-level and epoch-level CSVs, evaluation JSON per eval, sample
grids, checkpoints, an anomaly log and these plots, regenerated after every evaluation:

| Group | Plots |
|---|---|
| GAN health | generator losses by term, discriminator losses, D(real) vs D(fake), gradient norms, learning rate, VRAM |
| Identification | rank-1/3/5 train vs validation (overfitting gap), identity cosine, CMC curve |
| Verification | ROC with AUC, precision-recall with AP, accuracy, precision, recall, F1 at the FAR 1% threshold, score histograms |
| Image quality | SSIM, PSNR, LPIPS |
| GAN 2.0 | occlusion-mask IoU, Dice, precision, recall, F1; rank-1 per CCTV condition (heatmap) |
| Progress | sample grids every evaluation and an animated GIF of outputs across epochs |

An anomaly monitor checks for NaNs, discriminator dominance, mode collapse, an overfitting gap and validation decline
after every evaluation, and the playbook says exactly what to change. A second terminal can render plots live; the
dashboard's Training page shows the same data from the database.

Hardware: training runs only on Pranav's laptop (6 GB GPU). Estimated GPU time: GAN 1.0 about 1 to 2 hours, GAN 2.0
about 2 to 4 hours, everything else under an hour. A buffer phase on Day 3 night and Day 4 morning absorbs one retrain.

## 5. Roles, responsibilities and expectations

Everyone works only in their own folder and only against the shared contracts (model interface, REST schemas,
TypeScript types, database schema, example payloads). That is what lets four people build in parallel without
conflicts. Nobody needs the GPU, the dataset or trained weights except Pranav: everything runs in mock mode.

### Pranav (coordinator, model, integration, final testing)

Responsibilities:
- Day 0: run Master Phase 0 (repository skeleton, contracts, mock mode, status board), push, brief the team.
- Model phases 0 to 5: environment, dataset intake and EDA, alignment and splits, synthetic CCTV, GFPGAN cache,
  baselines, GAN 1.0, GAN 2.0, fusion and calibration, real pipeline and export, buffer and ablations, freeze.
- Answer questions in the teammates' logs (`docs/status/logs/<area>.md`) within a few hours; approve or reject contract changes.
- Day 4: integration (real model into the backend, real gallery and telemetry into the database, end-to-end tests,
  one-command run), final testing (frozen test evaluation with confidence intervals and significance tests, final
  report and figures, QA, demo rehearsal, sign-off).

Expected outcome: a fused system that beats both single branches on validation and on the hardest CCTV conditions,
fully documented runs, an exported model the backend loads unchanged, and a test report with every metric.

### Monisha (backend)

Builds: a FastAPI service with every endpoint in the contract: identify (multipart upload of sketch and/or CCTV, fusion
method, top-k), query history and detail, investigator feedback with re-ranking, subjects (list, detail, enrol),
training runs and series, evaluation reports, demo samples, and media serving for stage images, gallery photos, plots
and demo files.

Placeholders she keeps working: `MODEL_MODE=mock` (a deterministic mock pipeline with real images), placeholder gallery
photos, mock demo samples, mock training runs. The switch to the real model on Day 4 must need no code change.

Key rules: talk to the model only through `visagetrace.interface`; talk to the database only through the contract SQL
functions and views (tested search code is provided); never import torch; every error is a typed `ErrorResponse`.

Done when: all endpoints validate against the contract, test suite green with 80% coverage, identify p95 under 1.5 s in
mock mode, OpenAPI exported, README lets a teammate start it in 5 minutes. Handover Tue 3 Nov 18:00.

### Prajwal (frontend)

Builds: a dark, dense, professional dashboard (React, TypeScript, Vite, Tailwind, shadcn/ui, Motion, Recharts,
TanStack Query) with seven pages: Investigate, Query detail, History, Gallery (with enrolment), Training,
Evaluation, System.

The heart is Investigate: upload a sketch and/or CCTV frame (or pick a demo case), run, and watch the pipeline reveal
stage by stage in two lanes (sketch: input, aligned, GAN 1.0 photo; CCTV: input, GFPGAN, occlusion mask, GAN 2.0
restored), merging into a fusion node with the gate histogram, then the search node, then the top 3 match cards with the
real gallery photos, a probability count-up, a threshold marker, per-region bars, feedback buttons and a before/after
compare slider. The animation timing is a tested pure function that replays real stage timings in at most 4 seconds and
respects reduced-motion settings.

Design is binding: zinc dark theme, one blue accent, emerald and amber only for meaning, Geist fonts, tabular numbers,
no gradients, no glassmorphism, no emoji, no hero section, no marketing copy. It should look like an internal tool built
by a careful team, not a template.

Placeholders: Mock Service Worker serves every endpoint from the contract fixtures (and draws placeholder images), so
the frontend runs with no backend. A Vite proxy points at the real backend when it is ready.

Done when: every page works against both the mocks and the backend, build, lint and tests pass, keyboard accessible,
screenshots in the README. Handover Tue 3 Nov 18:00.

### Piyush (database)

Builds: the Postgres 16 + pgvector layer: migrations and a migration runner, schema tests, placeholder gallery photos
and a mock model export, a seed script that loads any export (mock now, real on Day 4) and activates its model,
search correctness tests and a benchmark (exact versus HNSW, recall at 3, latency), ingestion of training runs and
evaluation reports into telemetry tables (with a live watch mode during training), mock training runs, and ops scripts
(reset, backup, restore, stats).

Most of this exists as tested code in the docs; his job is to install it, test it hard, document it (ERD, how the
backend must query, cast rules, troubleshooting) and unblock Monisha early.

Priority: schema + mock seed pushed by Day 1, 13:00. Handover Tue 3 Nov 18:00.

## 6. How the work runs

- `docs/PROJECT_SPEC.md` is the authoritative specification: every number, output, display and acceptance
  criterion is defined there once (with `docs/project_spec.yaml` and a script that checks every other file against it).
  `CLAUDE.md` carries a one-page summary so every AI session starts with the full picture.
- Docs live in `docs/`. Each area has an `expectations.md` and numbered phases. Every phase has `context/` (specs the
  AI agent reads), `material/` (tested code to copy in), `tests/validation.md` (the gate) and `prompt_library.md`
  (prompts to paste into Claude Code or Codex, in order, each naming the model to use).
- Every prompt ends with a PASS/FAIL gate block, a line in the area's log (`docs/status/logs/<area>.md`) and an update
  to that area's table in `docs/status/PROGRESS.md`. Nobody moves to the next prompt on a FAIL. One log file per area
  means nobody's pushes collide.
- The AI agent never commits or pushes (rule in `CLAUDE.md`). Each person reviews the diff and commits their own folder.
- Daily update by 21:00 in your area's log: done, next, blocked. Questions go in the same log; contract decisions go
  to `DECISIONS.md` (Pranav).

## 7. Timeline

| Day | Date | Pranav | Monisha | Prajwal | Piyush |
|---|---|---|---|---|---|
| 0 | Sat 31 Oct, evening | Master Phase 0, push; model environment | clone, read preface + instructions | same | same |
| 1 | Sun 1 Nov | Model 0-1: data, CCTV, GFPGAN, baselines | Backend 0-1 | Frontend 0, start 1 | Database 0-1 (seed by 13:00) |
| 2 | Mon 2 Nov | Model 2: GAN 1.0; start Model 3 | Backend 1-2 | Frontend 1-2 | Database 2, support backend |
| 3 | Tue 3 Nov | Model 3-4: GAN 2.0, fusion, export; buffer starts | handover 18:00 | Frontend 3, handover 18:00 | handover 18:00 |
| 4 | Wed 4 Nov | buffer until 11:00; integration; final testing; demo | on call | on call | on call |

## 8. What Pranav does after the handovers (integration, Day 4)

1. Pull everything; verify all contracts are byte-identical; run each area's suite; run the whole system in mock mode
   end to end with the browser and the API checker; fix or assign defects.
2. Install the backend into the model environment, set `MODEL_MODE=real`, point the gallery and demo folders at the real
   data; check health, one identification and latency.
3. Seed the real export into the database, purge the mock gallery and mock runs, ingest the real training runs and
   reports.
4. Run the API end-to-end checker and the browser test against the real system; start everything with `run_dev.py`.
5. Final testing: evaluate the frozen system on the 100 test people once, with confidence intervals and significance
   tests; produce the report and figures; QA every page; rehearse the 8-minute demo; sign off.

## 9. Definition of success

- The fused system beats both single branches on validation, overall and on the hardest CCTV conditions, and the test
  report shows the same with confidence intervals.
- Every number in the paper traces to a run folder and a gate in the run log.
- The demo runs on one laptop with one command, animates every stage, and shows the top 3 with real photos.
- No test leakage, no AI commits, no secrets or dataset in Git.

## 10. Where to go next

`docs/PROJECT_SPEC.md`, `docs/INSTRUCTIONS.md`, then your `docs/<area>/expectations.md`, then the first prompt in your first phase.
