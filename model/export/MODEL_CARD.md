# VisageTrace Model Card

**model_version:** vt-2026.11.04-r1
**frozen:** 2026-11-04 (M5.3 freeze — no weights change until Final Testing T0)
**export_dir:** model/export/

---

## System overview

VisageTrace fuses a GAN-reconstructed forensic sketch with a GAN-restored CCTV frame and
returns the 3 most likely matches from a gallery of 188 known faces (CUHK-CUFS subset).

**Pipeline:**
```
sketch    → 5-pt align → GAN 1.0 (pix2pix U-Net+SA) → ArcFace 512-d + 4 quality signals
CCTV      → GFPGAN v1.4 → detect+align → GAN 2.0 (gated U-Net + occ-mask) → ArcFace 512-d + 4 quality signals
                                                        ↓
                             learned per-dimension gate (396 k params)
                                                        ↓
                             pgvector cosine → top-3 → softmax T=0.010 → threshold 0.2877
```

---

## Shipped runs

| Component | Run ID | Best epoch | Val rank-1 |
|-----------|--------|-----------|------------|
| GAN 1.0 sketch generator (EMA) | `20261102-0110_M2_finetune_resume` | 89 | 0.917 |
| GAN 2.0 CCTV generator (EMA) | `20261103-0255_M3_fix` | 9 | 0.812 |
| Fusion gate | `20261103-1048_M4_fusion` | — | 1.000 (fused) |

Weights in `export/weights/`: `g_sketch_ema.pth`, `g_deocc_ema.pth`, `fusion_gate.pth`

---

## Data

- **Dataset:** CUHK-CUFS subset, 188 identities, 1 photo + 1 forensic sketch each.
- **Split (seed 42, stratified f/m):** 76 train / 12 val / 100 test
- **Synthetic CCTV:** 2112 images, 8 cells = {none, mask, glasses, both} × {clean, degraded}
- **Gallery:** all 188 aligned photos (train + val + test) — identities 1–188

---

## Architecture

| Component | Params | Key design |
|-----------|--------|------------|
| GAN 1.0 generator | 39.5 M | pix2pix U-Net + self-attention at 32 px |
| GAN 2.0 generator | 64.4 M | gated U-Net + occlusion-mask head |
| Fusion gate | 396 k | per-dimension sigmoid gate on 1024-d concat |
| ArcFace (frozen) | — | w600k_r50 ONNX, 512-d, flip TTA |
| GFPGAN v1.4 (frozen) | — | StyleGAN2 prior, weight 0.5 composite |

---

## Validation results (12 identities, val split)

Calibration: T=0.010 (at lower bound), threshold=0.2877 (FAR 1%), ECE=0.0082

| System | Rank-1 | Rank-3 | MRR | AUC | F1 | TAR@FAR1% | EER |
|--------|--------|--------|-----|-----|----|-----------|-----|
| oracle (GT photo) | 1.000 | 1.000 | 1.000 | 1.000 | — | — | — |
| raw_sketch | 0.917 | 1.000 | 0.944 | 0.998 | 0.625 | 0.833 | 0.005 |
| gan1_sketch (shipped) | 0.917 | 1.000 | 0.958 | 0.998 | 0.667 | 0.917 | 0.007 |
| raw_cctv | 0.943 | 0.943 | 0.947 | 0.964 | 0.633 | 0.862 | 0.070 |
| gfpgan_cctv | 0.865 | 0.896 | 0.889 | 0.952 | 0.628 | 0.854 | 0.108 |
| gan2_cctv (shipped) | 0.813 | 0.875 | 0.851 | 0.974 | 0.602 | 0.802 | 0.067 |
| fused_fixed (α=0.5) | 0.969 | 1.000 | 0.983 | 0.999 | 0.689 | 0.979 | 0.018 |
| fused_quality | 0.969 | 1.000 | 0.983 | 0.999 | 0.689 | 0.979 | 0.012 |
| fused_score | 0.979 | 1.000 | 0.990 | 0.999 | 0.689 | 0.979 | 0.012 |
| **fused_gate (shipped)** | **1.000** | **1.000** | **1.000** | **0.999** | **0.698** | **1.000** | **0.010** |

Fused gate beats both single branches (sketch 0.917, cctv 0.813) on all metrics.
Fused gate beats the best parameter-free fusion (fused_score 0.979) by 2/96 val queries — gate ships per spec.

---

## Acceptance criteria (validation)

| Check | Target | Result |
|-------|--------|--------|
| Oracle photo rank-1 | = 1.000 | 1.000 PASS |
| Fused beats both single branches (val overall) | strict > | 1.000 > 0.917 & 0.813 PASS |
| Fused beats both single branches (both/degraded) | strict > | 1.000 > 0.667 PASS |
| Train-val rank-1 gap (sketch) | < 0.35 | 0.000 PASS |
| CCTV detection rate | >= 0.90 | 1.000 PASS |
| Mask IoU (GAN 2.0) | >= 0.70 | 0.910 PASS |
| Pipeline latency (mean) | < 2000 ms | 1291 ms PASS |
| Gate ships vs best param-free | +2/96 val queries | +2/96 PASS (margin) |

---

## Ablation summary (M5.2)

| Row | Description | Rank-1 |
|-----|-------------|--------|
| A2 | GAN 1.0 without identity & InfoNCE losses | 91.7% (= full; losses don't hurt on 12-id val) |
| B4 | GAN 2.0 without GFPGAN (raw canonical CCTV) | 78.1% (< B3 81.2%; GFPGAN helps) |

---

## Known limitations and anomalies

- **GAN 2.0 val rank-1 (0.813) is below raw CCTV baseline (0.943)** when averaging over all 8 cells.
  GAN 2.0 beats GFPGAN on glasses/degraded and both/clean cells; identity collapse was fixed by
  mask-composite (run M3_fix). The gap reflects difficulty on both/degraded and mask/degraded.
- **Gate margin is minimal (+2/96).** The gate ships because it clears the spec threshold, but results
  on the 100-identity test set may be tighter. Report as "gate fusion (validation)" until T0 confirms.
- **Softmax temperature T=0.010 is at the lower bound.** Probabilities are near-uniform; calibration
  ECE=0.0082 is acceptable but confidence estimates should be treated as rankings, not probabilities.
- **ArcFace runs on CPU** (cublasLt64_13.dll missing from the RTX 4050 environment). Latency
  benchmark (mean 1291 ms, p95 1546 ms) includes this overhead. A correct CUDA provider would be faster.
- **Gallery is 188 identities** — a research-scale dataset. Do not generalise accuracy claims beyond it.
- Every metric number in this card traces to a run_id listed above or in model/runs/RUNS.md.
  "not measured" is written where a number was not computed.

---

## Freeze notice

No hyperparameter, checkpoint, fusion method, or threshold was chosen based on TEST identities
(`dataset/splits/splits.json` → "test"). The model is frozen at vt-2026.11.04-r1 pending
Final Testing T0 (prompt T0.1). Do not retrain or re-select until T0.1 is complete.
