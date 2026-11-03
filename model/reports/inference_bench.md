# Inference latency benchmark (M4.3)

Device: **cuda**  |  queries: 20 (validation identities, both inputs)  |  model: `vt-2026.11.03-r1`
Peak VRAM: **1.550 GB**

Note: ArcFace runs on the onnxruntime CPU provider on this machine (CUDAExecutionProvider needs cublasLt64_13.dll); GPU ArcFace would lower these numbers.

## Per-stage (ms)

| Stage | mean | p95 |
|---|---|---|
| sketch_input | 0.0 | 0.0 |
| sketch_aligned | 7.3 | 14.6 |
| sketch_photo | 54.2 | 99.9 |
| cctv_input | 0.0 | 0.0 |
| cctv_enhanced | 404.8 | 506.3 |
| cctv_occlusion_mask | 452.3 | 557.7 |
| cctv_restored | 453.6 | 559.2 |

## Per-branch and total (ms)

| Segment | mean | p95 |
|---|---|---|
| sketch_branch | 571.8 | 689.6 |
| cctv_branch | 713.0 | 830.0 |
| fusion | 6.6 | 8.3 |
| **total** | **1291.4** | **1545.7** |

## Target: total < 2000 ms per query

- mean total = **1291.4 ms**
- p95 total  = **1545.7 ms**
- **PASS** (p95 < 2000 ms)