# CCTV Synthetic Dataset Report

Total images: **2112**  (train 1216 / val 96 / test 800)  Failures: 0

## Count table (split × cell)

| split | none/clean | none/degraded | mask/clean | mask/degraded | glasses/clean | glasses/degraded | both/clean | both/degraded | total |
|---|---|---|---|---|---|---|---|---|---|
| train | 152 | 152 | 152 | 152 | 152 | 152 | 152 | 152 | 1216 |
| val | 12 | 12 | 12 | 12 | 12 | 12 | 12 | 12 | 96 |
| test | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 800 |
| **total** | 264 | 264 | 264 | 264 | 264 | 264 | 264 | 264 | 2112 |

## Preview (8 identities, target + 8 cells)

![preview](cctv_preview.jpg)

## Occlusion pixel ratio by occluder type

![occ ratio histogram](cctv_occ_ratio_hist.png)

| occluder | mean occ_ratio |
|---|---|
| none | 0.0 |
| mask | 0.1094 |
| glasses | 0.0498 |
| both | 0.1545 |

## Degradation parameter distributions

![degrade params](cctv_degrade_params.png)

Histograms cover all degraded-quality cells. face_px is the target face width (px) in the downsampled frame before re-upscale. Blur is either Gaussian (sigma 1–3) or motion (length 5–15 px). Noise is the Gaussian noise sigma. JPEG quality ranges 20–50.
