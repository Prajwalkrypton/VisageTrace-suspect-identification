# Project overview (read first)

Short version. The complete, authoritative specification is `docs/PROJECT_SPEC.md` (with the machine-readable
`docs/project_spec.yaml`); if this page and the spec ever differ, the spec wins.

## What we are building

VisageTrace takes up to two pieces of evidence about one unknown person:

1. a forensic sketch (greyscale, drawn by an artist), and/or
2. a CCTV frame (may be blurred, dark, masked, wearing sunglasses),

and returns the 3 most likely people from a database of known faces, with a calibrated confidence,
every intermediate image, and an explanation by facial region.

## Pipeline (final design, do not redesign)

| Step | Sketch branch (GAN 1.0) | CCTV branch (GAN 2.0) |
|---|---|---|
| 1 | Align to the canonical 256x256 frame (5-point similarity transform) | Detect face, GFPGAN v1.4 restoration (frozen, contains the StyleGAN2 prior) |
| 2 | pix2pix U-Net-256 + self-attention -> photo (trained) | Align restored face to canonical frame |
| 3 | ArcFace (frozen) -> e_s (512-d) + quality q_s | De-occlusion U-Net with gated convs + mask head (trained) -> clean face |
| 4 | | ArcFace (frozen) -> e_c (512-d) + quality q_c |
| Fusion | gated per-dimension fusion of e_s and e_c (trained, ~0.4M params), handles a missing input |
| Search | cosine top-k in Postgres + pgvector against the gallery of ground-truth photos |
| Output | top 3 subjects, cosine, softmax probability (temperature fitted on validation), threshold flag, region scores |

## Data

- CUHK student subset of CUFS: 188 people, one photo and one artist sketch each.
- Identity-disjoint split, seed 42: 76 train, 12 validation, 100 test.
- Synthetic CCTV per person, balanced 4 x 2 design: occlusion {none, mask, glasses, both} x quality {clean, degraded}.
  Train people: 2 per cell (16), val and test people: 1 per cell (8). 2,112 images.
- Optional sketch pretraining on CelebAMask-HQ pseudo-sketches if available locally.

## Hardware

Training runs only on the coordinator's laptop (CUDA GPU, 6 GB VRAM). Everyone else develops in mock mode.

## Success criteria

- Every training run produces losses, GAN diagnostics, rank-1/3/5, CMC, ROC/AUC, PR/AP, precision, recall, F1,
  accuracy at threshold, SSIM/PSNR/LPIPS, identity cosine and sample grids, as files and as dashboard charts.
- Fused query beats both single branches on validation Rank-1, overall and on the hardest cells.
- No train/val/test identity leakage. Test split touched once, in Final Testing T0.
- Dashboard: upload sketch and/or CCTV, watch the pipeline animate stage by stage, see the top 3 with photos.

## Source documents

- `docs/PROJECT_SPEC.md`: the authoritative specification (numbers, outputs, displays, acceptance).
- `docs/preface.md`: roles, timeline, expectations.
- The earlier design note VisageTrace_Final_Approach.md is background reading; PROJECT_SPEC.md section 15 lists where
  the spec supersedes it. Do not re-litigate design choices inside prompts.
