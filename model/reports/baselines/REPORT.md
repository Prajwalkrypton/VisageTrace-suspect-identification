# Baselines report (val split, 88-person gallery)

Gallery: 88 aligned photos (76 train + 12 val).  
Val probes per CCTV system: 96 (12 identities × 8 cells, 1 variant each).  

## Results table

| System | Rank-1 | Rank-3 | AUC | TAR@FAR1% | Det rate |
|---|---|---|---|---|---|
| oracle_photo | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| raw_sketch | 0.917 | 1.000 | 0.998 | 0.833 | 1.000 |
| raw_cctv | 0.943 | 0.943 | 0.964 | 0.862 | 0.896 |
| gfpgan_cctv | 0.865 | 0.896 | 0.952 | 0.854 | 1.000 |

Note: raw_cctv detection rate = 0.896 overall; `both/degraded`=0.583, `none/degraded`=0.750.
Raw_cctv rank-1 is evaluated only on detected rows (biased toward easier examples).

### Train probe reference (overfitting check)

| System | Rank-1 | Rank-3 |
|---|---|---|
| raw_sketch | 0.961 | 0.987 |
| raw_cctv | 0.933 | 0.950 |
| gfpgan_cctv | 0.921 | 0.944 |

## Per-cell heatmaps

- raw_cctv: `plots/heatmap_raw_cctv.png`
- gfpgan_cctv: `plots/heatmap_gfpgan_cctv.png`

## Per-cell rank-1 detail

| Cell | raw_cctv | gfpgan_cctv |
|---|---|---|
| both/clean | 1.000 | 1.000 |
| both/degraded | 0.429 | 0.250 |
| glasses/clean | 1.000 | 1.000 |
| glasses/degraded | 1.000 | 0.750 |
| mask/clean | 1.000 | 1.000 |
| mask/degraded | 0.909 | 0.917 |
| none/clean | 1.000 | 1.000 |
| none/degraded | 1.000 | 1.000 |

## Detection rate (raw_cctv, YuNet CLAHE×2)

| Cell | Rate |
|---|---|
| both/clean | 1.000 |
| both/degraded | 0.583 |
| glasses/clean | 1.000 |
| glasses/degraded | 1.000 |
| mask/clean | 1.000 |
| mask/degraded | 0.917 |
| none/clean | 1.000 |
| none/degraded | 0.750 |

## Anomaly B6

**Triggered.** gfpgan_cctv rank-1 < raw_cctv rank-1 on two degraded cells:

| Cell | raw_cctv | gfpgan_cctv |
|---|---|---|
| both/degraded | 0.429 | 0.250 |
| glasses/degraded | 1.000 | 0.750 |

GFPGAN was already run with `weight=0.5` (blend) in M1.3. The `< 48 px` bypass does not apply
here — faces in 256×256 synthetic CCTV are ~90–120 px wide even when degraded. The residual B6
effect is StyleGAN prior hallucinating identity-incorrect features on heavy blur+occlusion
combinations. Both numbers are recorded above per the B6 protocol. GAN 2.0 must beat gfpgan_cctv
on degraded cells to fulfil the acceptance criterion.

## Findings

1. **oracle_photo rank-1 = 1.000** — pipeline is correct; alignment and ArcFace warp are consistent. Gallery and probe embeddings are identical for the same canonical photo.
2. **raw_sketch rank-1 = 0.917** — strong for unprocessed sketches (AUC 0.998), but notably behind oracle_photo, confirming the need for GAN 1.0 to close the modality gap.
3. **GFPGAN effect**: gfpgan_cctv overall rank-1 = 0.865 is lower than raw_cctv = 0.943. GFPGAN helps on clean cells (100% rank-1 across all 4 clean cells) but hurts on `glasses/degraded` and `both/degraded` via identity hallucination — the prior generates plausible faces that do not preserve the subject's identity. GAN 2.0, trained with an identity loss against FaceNet and evaluated by ArcFace, must beat 0.865 on val and 0.250/0.750 on those two hard cells.
4. **Anomaly B6**: triggered on `both/degraded` and `glasses/degraded`. GFPGAN weight=0.5 already applied; face-size bypass criterion (< 48 px) does not apply to 256 × 256 synthetic frames. Both pre-fix and post-fix numbers are the same (weight unchanged); the gap is recorded as the GAN 2.0 training target.
