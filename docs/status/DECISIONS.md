# Decisions

Anything that changes a contract, a split, a metric definition, or the architecture. Newest at the top.
Format: `D-<n> | date | who | decision | reason | affects`.

| id | date | who | decision | reason | affects |
|---|---|---|---|---|---|
| D-11 | 2026-11-02 | Pranav | GAN 1.0 early_stop_patience increased 8 → 16 evals | patience=8 fired at epoch 84, before LR decay at epoch 100; run never saw the decay phase | model: configs/gan_sketch.yaml, run 20261102-0029_M2_finetune/anomalies.md |
| D-10 | 2026-11-01 | Pranav | gfpgan wrapper reads det confidence from a flat det_faces array, not det_faces[0][4] | facexlib 0.3 with only_center_face=True stores det_faces as a 1-D [x1,y1,x2,y2,score] (shape (5,)); the wrapper's len(dets[0]) indexed a scalar and crashed. Handle both 1-D and 2-D layouts, API unchanged. | model: visagetrace/restore/gfpgan.py |
| D-9 | 2026-11-01 | Pranav | Canonical key preserves f1/m1 subset prefix; maps F2→f, M2→m | Spec regex (?i)([fm])\d? collapses f1-005 and f-005 to the same key — 44 collisions on the 188-person CUHK subset. Three-branch regex (F2→f, f1→f1, f→f) yields 188 unique keys with 0 orphans. | model: 03_dataset_intake.py, inventory.csv |
| D-8 | 2026-11-01 | Pranav | DeoccNet.forward() detaches sigmoid(mask_logits) before passing to gen | adv/L1/id/NCE gradients flowing back through the mask sigmoid suppressed the mask signal under AMP; clean separation fixes convergence (mask IoU 0.65→0.78 in toy test) | model |
| D-7 | 2026-11-01 | Pranav | recommended_batch_gan1 = 8 on RTX 4050 6 GB (measured by 00_check_env.py) | peak VRAM 1.73 GB at batch 8; headroom allows AMP overhead | model |
| D-6 | 2026-10-31 | Pranav | GAN 1.0 and GAN 2.0 are selected on validation Rank-1, not on GAN loss | adversarial loss does not track identity | model |
| D-5 | 2026-10-31 | Pranav | FaceNet for training losses, ArcFace for indexing and evaluation | a generator must not be graded by the network it optimises against | model |
| D-4 | 2026-10-31 | Pranav | No separate StyleGAN stage; GFPGAN v1.4 (StyleGAN2 prior) is the StyleGAN component | 188 faces cannot train StyleGAN; GFPGAN already embeds it | model, paper |
| D-3 | 2026-10-31 | Pranav | Synthetic CCTV: 4 occlusion x 2 quality cells, 2 per cell for train ids, 1 for val/test | balanced design removes clean/noisy bias | model |
| D-2 | 2026-10-31 | Pranav | Identity split 76 / 12 / 100, seed 42, stratified by sex prefix | standard 88/100 CUHK protocol with validation carved from train | everyone |
| D-1 | 2026-10-31 | Pranav | Embeddings are 512-d L2-normalised ArcFace vectors, cosine everywhere | recognizer output dimension | model, database, backend |

## D-F1 Fusion method: ship `gate` (F3 gate)
_Decided 2026-11-03 — run `20261103-1048_M4_fusion`_

Selection rule (fixed in advance): ship the learned gate F3 only if its validation rank-1 beats the best parameter-free method (F1/F2/F4) by >= 2 of the 96 validation queries; otherwise ship the best parameter-free method; ties go to the simpler one.

| Method | val rank-1 | rank-3 | AUC |
|---|---|---|---|
| F0a sketch | 0.9167 | 1.0000 | 0.9976 |
| F0b cctv | 0.8125 | 0.8750 | 0.9741 |
| F1 fixed | 0.9688 | 1.0000 | 0.9989 |
| F2 quality (w=1) | 0.9688 | 1.0000 | 0.9990 |
| F4 score (ws=0.6) | 0.9792 | 1.0000 | 0.9990 |
| F3 gate | 1.0000 | 1.0000 | 0.9994 |

- Best parameter-free: **F4 score (ws=0.6)** (rank-1 0.9792).
- F3 gate rank-1: 1.0000; margin needed: +0.0208 (2/96).
- F3 beats best-PF by +0.0208 -> ship_gate = **True**.
- Chosen: **F3 gate** -> `export/fusion.json` = `{'method': 'gate', 'alpha': 0.5, 'w': 1.0, 'w_sketch': 0.6}`.
- F2 grid (train rank-1): {1: 0.9967105263157895, 2: 0.9967105263157895, 4: 0.9958881578947368, 8: 0.9958881578947368} -> w=1.0.
- F4 grid (train rank-1): {'0.3': 0.9794407894736842, '0.4': 0.990953947368421, '0.5': 0.9967105263157895, '0.6': 0.9983552631578947, '0.7': 0.9983552631578947} -> w_sketch=0.6.
