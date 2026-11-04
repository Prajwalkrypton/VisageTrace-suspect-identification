# M5.2 Ablations (validation split)

All rows evaluated on the 12 validation identities (96 queries for CCTV/fusion, 12 for sketch-only).
Rows marked *not run* were omitted due to time constraints or missing prerequisites.

| Row | Description | Rank-1 % | Rank-3 % | AUC | Note |
|-----|-------------|----------|----------|-----|------|
| oracle | GT photo → ArcFace | 100.0 | 100.0 | 100.0 |  |
| A1 | raw sketch → ArcFace (no GAN) | 91.7 | 100.0 | 99.8 |  |
| A2 | GAN 1.0 sketch w/o identity & InfoNCE losses | 91.7 | 100.0 | 99.8 |  |
| A3 | GAN 1.0 sketch full (w_id_max=5, w_nce=1) | 91.7 | 100.0 | 99.8 |  |
| A4 | GAN 1.0 with pretrain vs. fine-tune only | — | — | — | skipped |
| B1 | raw CCTV → YuNet align → ArcFace | 94.2 | 94.2 | 96.4 |  |
| B2 | GFPGAN only → ArcFace | 86.5 | 89.6 | 95.2 |  |
| B3 | GFPGAN + GAN 2.0 (full, shipped) | 81.2 | 87.5 | 97.4 |  |
| B4 | GAN 2.0 without GFPGAN (raw canonical CCTV as cond) | 78.1 | 83.3 | 97.5 |  |
| E1 | GAN 1.0 with ArcFace id-loss instead of FaceNet | — | — | — | not run (only-if-time, expect inflated — trained+eval with ArcFace; explains D-5) |
| C1 | sketch branch alone (F0a = GAN1 sketch) | 91.7 | 100.0 | 99.8 |  |
| C2 | CCTV branch alone (F0b = GAN2 CCTV) | 81.2 | 87.5 | 97.4 |  |
| C3 | fused fixed α=0.5 (F1) | 96.9 | 100.0 | 99.9 |  |
| C4 | fused quality-weighted (F2) | 96.9 | 100.0 | 99.9 |  |
| C5 | fused gate (F3, shipped) | 100.0 | 100.0 | 99.9 | shipped |
| C6 | fused score-level (F4) | 97.9 | 100.0 | 99.9 |  |

Source: `reports\val_final\summary.json`, `reports\baselines\summary.json`