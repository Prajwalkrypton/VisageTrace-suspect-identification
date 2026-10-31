# Model: expectations (Pranav)

## Deliverables

1. Reproducible environment on the GPU laptop: `model/.venv`, `model/reports/env/env_report.md` PASS.
2. Organised dataset: raw untouched, aligned pairs, splits, 2,112 synthetic CCTV images, GFPGAN cache, EDA report.
3. GAN 1.0 (sketch -> photo) and GAN 2.0 (CCTV -> clean face with mask head), each with a full run directory,
   REPORT.md and the standard plot set.
4. Fusion module, calibration (temperature, threshold), validation report comparing every system and fusion method.
5. `RealPipeline` implementing `visagetrace.interface.Pipeline`, plus `model/export/` in the contract format.
6. Final test report (T0) with every metric and figure in `docs/model/shared/metrics_and_plots.md`.

## Definition of good

- Fused validation Rank-1 above both single branches; on the hardest cell (both/degraded) the fused query beats
  the best single branch.
- No test split use before T0. Every reported number traceable to a run_id.
- Train-val gap under 35 rank-1 points at the selected checkpoint.
- Inference on one query (both inputs) under 2 s on the laptop GPU.

## Phases

| Phase | Folder | Day | GPU time |
|---|---|---|---|
| 0 Environment, package, dataset intake, EDA | `phase_0_environment` | 0-1 | 5 min |
| 1 Alignment, splits, CCTV, GFPGAN cache, baselines | `phase_1_data` | 1 | 30 min |
| 2 GAN 1.0 sketch -> photo | `phase_2_gan_sketch` | 2 | 1-4 h |
| 3 GAN 2.0 CCTV de-occlusion | `phase_3_gan_cctv` | 2-3 | 2-4 h |
| 4 Fusion, calibration, export, RealPipeline | `phase_4_fusion_export` | 3 | 20 min |
| 5 Buffer: diagnose, targeted fine-tune, ablations, freeze | `phase_5_buffer_finetune` | 3-4 | up to 4 h |

Shared references: `shared/training_protocol.md`, `shared/metrics_and_plots.md`, `shared/anomaly_playbook.md`,
`shared/reference_material_tests.py`.

## Stretch (only if everything above is PASS)

3 random identity splits with mean ± std; real-photo sanity set; CelebA pretraining for GAN 2.0; FID.
