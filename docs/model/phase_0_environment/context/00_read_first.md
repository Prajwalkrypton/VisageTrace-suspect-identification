# Read first: what the model area builds, and what every phase must produce

The project itself (mission, architecture, every hyperparameter, metrics, displays, acceptance) is specified in
`docs/PROJECT_SPEC.md`; its numbers live in `docs/project_spec.yaml`. Read the whole spec before M0.1. This page adds
only the model-area view: the order of work and the exact outputs of each prompt, so nothing is built blindly.

## Reading order for any model session

1. `docs/PROJECT_SPEC.md` (all sections)
2. `CLAUDE.md` (rules, gate format)
3. `docs/model/expectations.md`
4. `docs/model/shared/training_protocol.md`, `metrics_and_plots.md`, `anomaly_playbook.md`
5. The current phase's `context/`, then its `material/`, then `tests/validation.md`

## Output map (prompt -> files -> what you can look at -> gate numbers)

| Prompt | Produces | Look at | Gate numbers |
|---|---|---|---|
| M0.0 | `model/PROJECT_UNDERSTANDING.md` | the answers | spec checker PASS, checklist complete |
| M0.1 | `model/.venv`, `model/weights/pretrained/` + MANIFEST.json | download log | torch CUDA True, file sizes |
| M0.2 | `visagetrace` package, `model/tests/`, `reports/env/env_report.md` | env report | peak VRAM per batch, recommended batch, 43/43, trainer test PASS |
| M0.3 | `dataset/raw/`, `inventory.csv`, `reports/eda/` (11 items) | EDA_REPORT.md, modality-gap histogram | 188 pairs, f/m counts, detection rates, cos(photo, own sketch) vs cos(photo, other photo) |
| M1.1 | `processed/aligned/`, `canonical_template.json`, `pairs.csv`, `splits/` | QC overlay sheets | eye std after alignment, 76/12/100, fallbacks |
| M1.2 | `dataset/cctv/` (2,112), `reports/data/cctv_report.md` | preview.jpg | counts per split x cell |
| M1.3 | `dataset/cctv_canonical/` | 4 opened samples | detection rate per cell, eye error after unwarp |
| M1.4 | `reports/baselines/` | CMC, ROC, per-cell heatmaps | oracle 1.0, rank-1/3/AUC of raw_sketch, raw_cctv, gfpgan_cctv |
| M1.5 | `external/celeba_pseudo/` (optional) | comparison sheet | pair count or "skipped" |
| M2.1 | trainer, dataset, tests | smoke run folder | overfit check numbers, VRAM, s/epoch |
| M2.2 | pretrain run (optional) | plots, samples | best val id_cos, SSIM |
| M2.3 | GAN 1.0 run + `best_ema.pth` | all run plots, progress.gif | val rank-1/3/5, MRR, AUC, AP, F1, P, R, id_cos, SSIM, PSNR, LPIPS, gap, vs raw_sketch |
| M2.4 | `reports/gan_sketch/REPORT.md` | report | 5 findings |
| M3.1 | trainer, dataset, tests | smoke run folder | forced-miss test, VRAM |
| M3.2 | GAN 2.0 run + `best_ema.pth` | per-cell heatmap, mask plots | per-cell vs baselines, mask IoU/F1, detection rate, gap |
| M3.3 | `reports/gan_cctv/REPORT.md` | report | 5 findings |
| M4.1 | embedding cache, fusion run, `export/fusion.json` | method bars, gate-by-cell | rank-1/3/AUC per method, ship decision |
| M4.2 | `export/calibration.json`, `reports/val_final/` | reliability, multi-system CMC/ROC | T, ECE, threshold, system table |
| M4.3 | `visagetrace/inference.py`, `model/export/`, `dataset/demo/`, `reports/inference_bench.md` | bench report | model_version, reload cosine, latency |
| M5.1-M5.3 | buffer runs, `reports/ablations/`, `export/MODEL_CARD.md` | compare tables | before/after, ablation table, frozen version |
| T0.1-T0.2 | `reports/test_final/` | all paper figures | test table with CIs, McNemar |

Every run folder, plot and metric named above is defined in `docs/PROJECT_SPEC.md` section 7 and
`docs/model/shared/metrics_and_plots.md`; use exactly those names, because the database ingester and the dashboard
read them by name.
