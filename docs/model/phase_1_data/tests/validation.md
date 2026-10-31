# Model Phase 1: validation

| Prompt | Check | Pass condition |
|---|---|---|
| M1.1 | aligned photos and sketches | 188 + 188 PNGs, 256x256 |
| M1.1 | template file | `canonical_template.json` has points, arcface_112_matrix, facenet_box |
| M1.1 | eye-centre std after alignment | under 2 px (report value) |
| M1.1 | splits | disjoint, 76/12/100, sex ratio within 5 points, `splits.md` written |
| M1.1 | QC sheets | lowest-overlap overlay sheet inspected; problem pairs listed (or "none") |
| M1.2 | CCTV count | 2,112 images, `input/`, `occ_mask/`, `target/` each 2,112 files, no failures.csv |
| M1.2 | balance | every identity has all 8 cells (train: 2 each) |
| M1.2 | report | `model/reports/data/cctv_report.md` with preview and histograms |
| M1.3 | 20-row trial | 4 outputs opened; unwarped face aligns with aligned photo (eye error reported) |
| M1.3 | full cache | `manifest_canonical.csv` rows = 2,112; enhanced/restored/mask files exist |
| M1.3 | inference-path outputs | restored_infer and mask_infer exist for all 2,112 rows (or detected=false) |
| M1.3 | detection rate (train + val, inference path) | reported per cell; overall >= 90% expected on synthetic CCTV |
| M1.4 | oracle_photo | val rank-1 == 1.0 |
| M1.4 | baselines report | `model/reports/baselines/summary.json` + REPORT.md + plots; raw_sketch, raw_cctv, gfpgan_cctv numbers |
| M1.4 | recognizer note | GFPGAN effect on degraded cells stated (helps / hurts, numbers) |
| M1.5 | optional pseudo-sketch set | pairs.csv, sheet inspected, or "skipped: no CelebA on disk" |

Leakage guard (every prompt): grep the new scripts for "test" usage. Only preprocessing (M1.1 alignment, M1.2
generation, M1.3 cache) may touch test identities, exactly as CLAUDE.md rule 3 allows; no metric is computed on them.
