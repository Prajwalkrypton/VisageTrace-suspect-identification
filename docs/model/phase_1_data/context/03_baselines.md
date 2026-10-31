# Baselines and recognizer check (scripts/13_baselines.py)

Before training anything, measure the systems that need no training. These are the A1/B1/B2 rows of the ablation
table and the floor every GAN must beat. Validation only (12 probes vs 88 gallery), plus the same on the
train probe set for reference. Never on test.

| System | Query embedding |
|---|---|
| raw_sketch | ArcFace of the aligned sketch (greyscale replicated to 3 channels) |
| raw_cctv | ArcFace of the CCTV input aligned with the inference path but WITHOUT GFPGAN (YuNet on CLAHE x2) |
| gfpgan_cctv | ArcFace of `restored_infer` (GFPGAN + inference alignment) |
| oracle_photo | ArcFace of the aligned ground-truth photo (sanity: must be rank-1 = 1.0) |

Gallery: ArcFace of aligned photos of all 88 train+val people (`embed_canonical`, flip TTA).

Outputs to `model/reports/baselines/`: `summary.json` (metrics_and_plots.md payload format, systems above),
CMC plot with all systems, ROC plot, per-cell rank-1 heatmaps for raw_cctv and gfpgan_cctv, detection-rate table per
cell, and `REPORT.md` with the table and 4 findings.

Interpretation rules:
- oracle_photo rank-1 below 1.0 means a pipeline bug (alignment or colour order). Fix before going on.
- If gfpgan_cctv is worse than raw_cctv on the degraded cells, apply anomaly B6 (blend weight) and re-run.
- raw_sketch is expected to be far below the photo systems; that gap motivates GAN 1.0.
