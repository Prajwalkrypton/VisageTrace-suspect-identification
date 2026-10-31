# GAN 2.0 specification (GFPGAN-restored CCTV -> clean face + occlusion mask)

## Files

| File | Content |
|---|---|
| `visagetrace/data/datasets.py::DeoccDataset` | training pairs from `cctv_canonical/manifest_canonical.csv` |
| `visagetrace/train/train_deocc.py` | trainer, same structure as train_sketch.py |
| `scripts/30_train_deocc.py` | CLI, same flags as 20_train_sketch.py |
| `scripts/31_report_deocc.py` | `model/reports/gan_cctv/REPORT.md` |

## DeoccDataset

- Train rows: `cond` = `restored/<name>.png` (canonical, with jitter baked in), `occ_mask` = `mask/<name>.png` (0/1),
  `target` = aligned photo of the identity, `bank_idx`, `identity`, `cell` = "occlusion/quality".
- Train augment: horizontal flip p 0.5 applied to cond, mask and target together. Nothing else (the CCTV
  synthesis already randomised pose, light and degradation).
- Sampler: `CellBalancedSampler(cells, identities, batch_size)`; batch 8 gives one image per cell per batch.

## Model and losses

- `DeoccNet(nf=64, mask_nf=32)`: mask U-Net (depth 6) predicts occlusion logits from the RGB input; the main gated
  U-Net (depth 8, attention at 32x32) takes RGB + sigmoid(mask). About 64 M parameters.
- `PatchDiscriminator(in_ch=6)` on cat(cond RGB, output RGB).
- `LossCfg(l1_mask_weight=5.0, w_mask=1.0, id_ramp_end=15, nce_start_epoch=15)`; everything else as GAN 1.0.
- Optional warm start: initialise `DeoccNet.gen` encoder/decoder from GAN 1.0's best EMA weights where shapes match
  (the first conv differs: 4 vs 1 input channels; skip it). Try only if the first 15 epochs plateau.

## Evaluation (honest inference path)

- Validation probes: the 12 val people x 8 cells = 96 CCTV queries using `restored_infer` (detected landmarks).
  Probes with `detected = false` are MISSES: they count as wrong at every rank. Call `evaluate()` on the detected
  probes, then recompute rank-k, MRR and per-cell rank-1 over all 96 with misses included. Report detection rate.
- Train probe: 12 train people x 8 cells (variant 0) through the same inference path (`restored_infer`).
- Mask metrics on the validation probes against `mask_infer` (the occlusion mask warped with the same detected M).
- Sample grid per eval: 4 val people x 8 cells, columns: CCTV input | GFPGAN | predicted mask | GAN 2.0 | target.

## Weak cells and hard identities (feedback during training)

Every `hard_id_refresh_evals` evals:
- cells whose val rank-1 is more than 10 points below the mean across cells get `weak_cell_boost` (1.5x sampling) for
  the next 10 epochs; reset afterwards
- the 10 train identities most often confused on the train probe (another identity ranked first) get
  `hard_id_weight` 2.0
Log both decisions to `anomalies.md` with the reason.

## Expected behaviour

- Mask IoU climbs fast (the masks are synthetic and sharp): above 0.8 within 10-20 epochs is normal.
- Clean cells reach high rank-1 early; both/degraded improves last. The per-cell heatmap is the most informative plot.
- Time: 152 iterations per epoch at batch 8. On a 6 GB GPU expect 2-4 min per epoch with AMP; 60 to 100 epochs
  with early stopping, so roughly 2-4 hours. Use batch 4 if 8 does not fit (balance then holds over every 2 batches).
