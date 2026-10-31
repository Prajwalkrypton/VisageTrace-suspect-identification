# Fusion and calibration

## Embedding cache (scripts/40_embed_cache.py) -> model/weights/cache/embeddings.npz

Run both trained branches once (best EMA generators) and cache everything fusion needs.

| Rows | Sketch side | CCTV side |
|---|---|---|
| train (76 people, 16 CCTV each) | e_s, q_s per person (aligned sketch) | e_c, q_c per CCTV row through the INFERENCE path (`cctv_to_canonical` on the CCTV input, not the H_total frame) so fusion trains on the same distribution it will see |
| val (12 people, 8 CCTV each) | same | same |
| gallery | ArcFace of aligned photos for train+val (88) | |

Store also: identity, cell, detected flag, per-row detection method. Misses keep e_c = None, and fusion treats the
CCTV input as missing. That mirrors the deployed system: with a sketch present it continues sketch_only and says so;
only a CCTV-only query with no face returns 422.

## Methods compared on validation (96 queries = 12 people x 8 cells, gallery 88)

| Id | Method | Tuned on train |
|---|---|---|
| F0a | sketch only | |
| F0b | CCTV only | |
| F1 | fixed alpha 0.5 | |
| F2 | quality-aware, a = sigmoid(w (Q_s - Q_c)) | w in {1, 2, 4, 8} |
| F3 | GateFusion (learned, modality dropout 0.15) | AdamW lr 1e-3, wd 1e-3, batch 64, up to 200 epochs, InfoNCE tau 0.05 vs 76 train gallery embeddings, early stop on val rank-1 (patience 20) |
| F4 | score-level, w_s * cos_s + (1 - w_s) * cos_c | w_s in {0.3, 0.4, 0.5, 0.6, 0.7} |

Selection rule (decided before looking): ship F3 only if its val rank-1 beats the best of F1/F2/F4 by at least 2 of
the 96 queries; otherwise ship the best parameter-free method. Ties go to the simpler method.

Fusion run directory `runs/<ts>_M4_fusion/` with epochs.csv for F3 and the standard plots, plus:
- `fusion_methods_rank1.png` (bar chart, all methods, with rank-3 as a second bar)
- `fusion_per_cell.png` (heatmap: methods x 8 cells)
- `fusion_cmc.png`, `fusion_roc.png` (all methods)
- `gate_by_cell.png`: mean gate value (weight on the sketch) per cell. Expect lower values for clean CCTV and higher for
  both/degraded: the learned "suppress / raise" behaviour, a key paper figure.
- `modality_missing.png`: rank-1 of F3 when one input is removed vs F0a/F0b (should match them)

## Calibration (scripts/42_calibrate.py)

On the validation fused similarities (96 x 88):
- `fit_temperature` (bounded 0.01..1.0) -> T, NLL; `expected_calibration_error` -> ECE; reliability diagram
  `reliability.png` (10 bins: mean confidence vs accuracy).
- Threshold = cosine at FAR 1% over validation genuine/impostor pairs; report TAR at that threshold and accuracy,
  balanced accuracy, precision, recall, F1.
- Save `model/export/calibration.json` (format in export_format.md) and write the validation report
  `model/reports/val_final/` (`summary.json` in the eval payload format with ALL systems: raw_sketch, gan1_sketch,
  raw_cctv, gfpgan_cctv, gan2_cctv, every fusion method; `REPORT.md`; multi-system CMC/ROC; per-cell heatmaps).
