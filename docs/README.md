# docs: index

Start here: [PROJECT_SPEC.md](PROJECT_SPEC.md) (what we build, every number, outputs, acceptance; authoritative),
[preface.md](preface.md) (plan, roles, expectations), then [INSTRUCTIONS.md](INSTRUCTIONS.md) (how to work).
`project_spec.yaml` holds the spec's numbers; `master_phase_0/tests/check_spec_consistency.py` keeps every config,
material file and doc in line with it.

## Order of execution

| Step | Who | Folder | First prompt |
|---|---|---|---|
| 1 | Pranav | [master_phase_0/](master_phase_0/prompt_library.md) | MP0.1 |
| 2a | Pranav | [model/](model/expectations.md) phases 0-5 | M0.0 |
| 2b | Monisha | [backend/](backend/expectations.md) phases 0-2 | B0.1 |
| 2c | Prajwal | [frontend/](frontend/expectations.md) phases 0-3 | F0.1 |
| 2d | Piyush | [database/](database/expectations.md) phases 0-2 | D0.1 |
| 3 | Pranav | [integration/](integration/expectations.md) phases 0-2 | I0.1 |
| 4 | Pranav | [final_testing/](final_testing/expectations.md) phases 0-1 | T0.1 |

Steps 2a to 2d run in parallel. Step 2 areas depend only on the contracts from step 1.

## Map

```
docs/
├── README.md                     this index
├── PROJECT_SPEC.md               authoritative project specification
├── project_spec.yaml             its numbers, machine-readable
├── preface.md                    project plan, roles, expectations, timeline
├── INSTRUCTIONS.md               onboarding, prompt loop, rules, daily update, FAQ
├── status/                       PROGRESS (gates), DECISIONS, logs/<area>.md (run log, daily updates, questions)
├── master_phase_0/               skeleton + contracts (run once by Pranav)
│   ├── context/                  overview, repo structure, contracts, team and timeline
│   ├── material/contracts/       model_interface.py, api_schemas.py, api_types.ts, db_schema.sql, fixtures/, export_format.md
│   ├── material/required_files/  CLAUDE.md, README.md, gitignore, env.example, docker-compose.yml, assets/pipeline.svg
│   ├── tests/                    check_structure.py, validation.md
│   └── prompt_library.md
├── model/
│   ├── expectations.md
│   ├── shared/                   training_protocol, metrics_and_plots, anomaly_playbook, reference_material_tests.py
│   ├── phase_0_environment/      venv, CUDA torch, pretrained weights, package layout, dataset intake, EDA
│   ├── phase_1_data/             alignment, splits, synthetic CCTV, GFPGAN cache, baselines, pseudo-sketches
│   ├── phase_2_gan_sketch/       GAN 1.0 (nets, losses, diffaug, metrics, plots, train loop, config, tests)
│   ├── phase_3_gan_cctv/         GAN 2.0 (sampler, config, spec)
│   ├── phase_4_fusion_export/    fusion, calibration, RealPipeline, export, demo set
│   └── phase_5_buffer_finetune/  diagnose, targeted fine-tune, ablations, freeze
├── backend/                      expectations + phases 0-2 (scaffold, endpoints, hardening)
├── frontend/                     expectations + phases 0-3 (design system, investigate flow, dashboards, polish)
├── database/                     expectations + phases 0-2 (schema, seed + search, telemetry + ops)
├── integration/                  expectations + phases 0-2 (conformance, real model, e2e + run_dev.py)
└── final_testing/                expectations + phases 0-1 (frozen test eval, QA + demo + sign-off)
```

Every phase folder has the same four parts: `context/` (what and why, read by the agent), `material/` (tested code and
rules to copy in), `tests/validation.md` (the gate), `prompt_library.md` (the prompts to paste, in order).

## What was tested before these docs were shipped

| Material | Test | Result |
|---|---|---|
| model material (nets, diffaug, losses, metrics, plots, train utils, fusion, calibration, alignment, CCTV generator, sampler) | `model/shared/reference_material_tests.py` on CPU | 43/43 |
| reference trainer (GAN 1.0 and GAN 2.0 paths, logging, anomalies, plots, checkpoints) | `model/phase_2_gan_sketch/tests/test_train_loop_reference.py` | PASS, L1 0.17 -> 0.08, mask IoU 0.30 -> 0.60 |
| CCTV generator at full scale | 188 identities | 2,112 images in about 25 s on 4 cores |
| DB contract | applied to Postgres 16 + pgvector; functions, views, mock pipeline end to end | PASS |
| backend search reference | top-k, probabilities, score-level fusion, Rocchio reject/confirm on pgvector | PASS |
| REST contract (incl. RunDetail with hyperparameters) | fixtures validate with Pydantic; TypeScript types compile against fixtures | PASS |
| MSW handlers | type-checked against msw v2 and the contract | PASS |
| reveal animation schedule | `frontend/phase_1_investigate_flow/tests/revealSchedule.check.ts` | PASS |
| database scripts | migrate, mock export, seed (idempotent), mock runs, ingestion | PASS |
| Master Phase 0 | dry run of MP0.1-MP0.2 + `check_structure.py --db` | 57/57 |
| spec consistency | `check_spec_consistency.py` on the docs; `--repo` on a simulated repo; 3 planted errors all caught | 155/155, 278/278 |
| final-test statistics | person bootstrap CI, exact McNemar | PASS |

Not executable in the docs environment (needs the dataset, GPU or 350 MB weights): `gfpgan_wrapper.py`,
`download_pretrained.py`, `check_env.py`'s GPU probe, `arcface_onnx.py` inference. Their prompts verify them on the
first real run (M0.1, M0.2, M1.3).
