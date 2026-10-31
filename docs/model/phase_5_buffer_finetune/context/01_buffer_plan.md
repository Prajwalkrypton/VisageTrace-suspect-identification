# Buffer phase: diagnose, targeted fine-tune, ablations, freeze

This phase exists because something always underperforms. It is time-boxed: start no new training after
Wed 4 Nov 11:00 IST. Everything here uses validation only.

## Decision tree (M5.1)

Read `model/reports/val_final/summary.json` and the per-cell heatmaps, then take the FIRST branch that applies:

| Observation (validation) | Action | Budget |
|---|---|---|
| gan1_sketch rank-1 <= raw_sketch + 1 person | GAN 1.0 is not helping: retrain from the pretrain checkpoint with w_id_max 8 and nce_start_epoch 10 | 1.5 h |
| gan2_cctv below gfpgan_cctv on >= 3 cells | GAN 2.0 is hurting: retrain with GAN 1.0 warm start; if there is no time, set `"deocc_enabled": false` in fusion.json so the CCTV branch embeds the GFPGAN output directly (the condition of a real image is unknown at inference, so a per-cell bypass is not possible). Re-run M4.1-M4.3 either way | 2 h / 20 min |
| one cell > 15 points below the mean | targeted fine-tune of GAN 2.0 from best EMA: 20 epochs, LR 5e-5, weak_cell_boost 2.0 for that cell | 45 min |
| train-val gap > 35 points | fine-tune 15 epochs at LR 2e-5 with DiffAugment p 1.0 and dropout kept, select by val | 30 min |
| detection rate < 85% on degraded cells | lower YuNet threshold floor to 0.2 and add a 3x upscale retry in `cctv_to_canonical`; re-cache val only | 20 min |
| calibration ECE > 0.10 | refit T with the bound relaxed to 0.005; check reliability diagram | 5 min |
| everything fine | skip to M5.2 | |

Optional joint stage (only if time remains and the above is clean): unfreeze the last two decoder blocks of both
generators and the fusion gate; train 10 epochs at LR 1e-5 with only identity + InfoNCE losses computed on the FUSED
embedding (FaceNet space for gradients); select by val fused rank-1. Batch 2 with AMP on 6 GB.

Every action: new run_id, compared against the previous best on validation, decision logged in DECISIONS.md.
Re-run M4.1 to M4.3 if any generator changes (embedding cache, fusion, calibration, export).

## Ablations (M5.2)

Rows for the paper, all on validation, reported in `model/reports/ablations/`:

| Row | Variant | Source |
|---|---|---|
| A1 | raw sketch -> ArcFace | baselines |
| A2 | GAN 1.0 without identity / InfoNCE losses (w_id_max 0, w_nce 0), 100 epochs | new short run |
| A3 | GAN 1.0 full | M2.3 |
| A4 | GAN 1.0 with vs without pretraining | M2.2/M2.3 (if pretraining ran) |
| B1 | raw CCTV | baselines |
| B2 | GFPGAN only | baselines |
| B3 | GFPGAN + GAN 2.0 | M3.2 |
| B4 | GAN 2.0 without GFPGAN (cond = unrestored canonical CCTV), 40 epochs | new short run, only if time |
| C1-C6 | F0a, F0b, F1, F2, F3, F4 | M4.1 |
| E1 | identity loss with ArcFace instead of FaceNet, evaluated with ArcFace | new short run, only if time; expect inflated numbers, explains decision D-5 |

Output: `ablations.md` table, `ablations.png` grouped bar chart (rank-1, rank-3, AUC), `summary.json` rows in the
eval payload `ablations` format. Skip rows marked "only if time" before skipping anything else.

## Freeze (M5.3)

Final export with the chosen checkpoints, `MODEL_CARD.md` in model/export/ (data, splits, intended use, limitations:
viewed sketches, synthetic CCTV derived from the gallery photo, licences), RUNS.md tidy, DECISIONS.md complete.
After M5.3 the model is frozen: no more changes before T0.
