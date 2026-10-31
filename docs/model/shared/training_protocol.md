# Training protocol (the rules every model phase follows)

This is the most important model document. Prompts reference sections by number.

## 1. Splits and what each split is for

| Split | People | Used for | Never used for |
|---|---|---|---|
| train | 76 | GAN updates, fusion training, quality statistics, InfoNCE bank | reporting final numbers |
| val | 12 | early stopping, checkpoint choice, fusion choice, temperature, threshold | gradient updates |
| test | 100 | Final Testing T0 only, once | anything before T0 |

- Identity-disjoint. Stratified by the sex prefix in the CUHK ID (`f`/`m`). Seed 42. File: `dataset/splits/splits.json`.
- Validation retrieval gallery = all 88 train+val photos (12 probes, 87 distractors), so validation Rank-1 is not trivial.
- Test retrieval gallery = 100 test photos (closed set), plus a second run with 88 train+val photos added as
  distractors (188 total).
- A fixed "train probe" set of 12 train identities is evaluated exactly like validation at every eval, to plot the
  train vs val gap (overfitting monitor).

## 2. What an epoch is

One full pass over the training items of the current stage, with fresh random augmentation each pass.

| Stage | Items per epoch | Batch | Iterations per epoch |
|---|---|---|---|
| GAN 1.0 pretrain (optional) | CelebA pseudo-sketch pairs (up to 21,700) | measured max (env report) | items / batch |
| GAN 1.0 fine-tune | 76 sketch-photo pairs | 4 | 19 |
| GAN 2.0 | 76 people x 16 CCTV = 1,216 pairs | 8 (one per cell) | 152 |
| Fusion gate | 76 x 16 = 1,216 (sketch, CCTV) pairs | 64 | 19 |

One iteration = one D update then one G update on the same batch (section 5).

## 3. Canonical frame

Every image a network sees is 256x256 in the canonical frame defined by `dataset/processed/canonical_template.json`
(5 landmark positions). ArcFace crops use the fixed 2x3 matrix stored in the same file; FaceNet uses the stored box.
Never resize or crop differently in one place than another.

## 4. Run directory (every training or evaluation run)

```
model/runs/<YYYYMMDD-HHMM>_<phase>_<name>/
├── config.yaml          full resolved config, written before step 1
├── steps.csv            every 10 steps: all losses, D outputs, grad norms, loss weights, out_std_batch
├── epochs.csv           every eval: train_* and val_* metrics, lr, vram
├── eval/epoch_XXXX.json retrieval (cmc, ranks), verification (roc, pr), scores, per-cell, mask metrics
├── samples/epoch_XXXX.png  fixed validation people: input | output | target (and mask for GAN 2.0)
├── plots/*.png, progress.gif   regenerated after every eval by plots.render_run()
├── checkpoints/last.pth, best_ema.pth
├── anomalies.md         written by AnomalyMonitor
├── summary.json         at the end (format below)
└── tb/                  TensorBoard events
```

`summary.json`:
```json
{"run_id": "...", "phase": "M2", "title": "GAN 1.0 fine-tune", "started_at": "...", "finished_at": "...",
 "best_epoch": 140, "best": {"val_rank1": 0.0, "val_rank3": 0.0, "val_auc": 0.0, "val_id_cos": 0.0},
 "final": {"...": 0.0}, "epochs_run": 175, "stopped_early": true, "best_checkpoint": "checkpoints/best_ema.pth",
 "anomalies": ["A2 at epoch 35 (fixed: diffaug p 0.8 -> 1.0)"], "gpu": "...", "wall_minutes": 0}
```

After the run, append one row to `model/runs/RUNS.md` (`append_registry`) and copy the key plots plus a short
`REPORT.md` into `model/reports/<phase>/` (committed).

## 5. Iteration order (reference: material/train_loop_reference.py)

1. G forward on the condition (AMP fp16).
2. D step: DiffAugment both real and fake pairs with the same policy, LSGAN loss, grad clip 10, step.
3. G step: DiffAugment the fake pair again, adversarial + weighted L1 + VGG + identity + InfoNCE (+ mask), clip, step.
4. `scaler.update()` once, EMA update of G.
5. Every 10 iterations log to steps.csv.

## 6. Losses and weights

| Term | GAN 1.0 | GAN 2.0 | Note |
|---|---|---|---|
| adversarial (LSGAN) | 1 | 1 | |
| L1 | 100 | 100, weight 5 inside the occlusion mask | |
| VGG perceptual | 10 | 10 | relu1_2..relu4_3 |
| identity (FaceNet, 1 - cos) | ramp 0 -> 5 over epochs 0-20 | ramp 0 -> 5 over 0-15 | FaceNet only in training |
| InfoNCE vs 76 train identities | 1 from epoch 20 | 1 from epoch 15 | tau 0.07, the retrieval feedback |
| mask BCE + Dice | 0 | 1 | GAN 2.0 mask head |

## 7. Evaluation during training

Every 5 epochs on the EMA generator:
- validation probes and the train probe set through the full branch, ArcFace embeddings (flip test-time augmentation)
- metrics: rank-1/3/5, MRR, CMC, ROC AUC, AP, EER, TAR@FAR, accuracy/precision/recall/F1 at the FAR=1% threshold,
  identity cosine to own ground truth, SSIM, PSNR, LPIPS, mask IoU/Dice/P/R/F1 (GAN 2.0), per-cell rank-1 (GAN 2.0)
- `AnomalyMonitor.check()` then `plots.render_run()`
- selection score = `val_rank1 + 0.001 * val_id_cos`; save `best_ema.pth` when it improves; always save `last.pth`
- early stopping patience: 8 evals (GAN 1.0), 6 evals (GAN 2.0)

With only 12 validation people, one person changes rank-1 by 8.3 points. Treat differences under 2 people as
noise. Prefer the checkpoint with higher val_id_cos when rank-1 ties.

## 8. Quality vector (input to fusion)

Four numbers in [0, 1] per branch, statistics (mean, std) computed on TRAIN only and saved to
`model/export/quality_stats.json`:

| Branch | q1 | q2 | q3 | q4 |
|---|---|---|---|---|
| sketch | detector confidence on the sketch (0.5 if alignment fell back) | sigmoid(z(ArcFace raw norm of generated photo)) | 1 - min(1, abs(edge_density - mean) / mean) | cos(ArcFace(G(s)), ArcFace(G(flip s))) |
| CCTV | detector confidence (RetinaFace inside GFPGAN, else YuNet) | sigmoid(z(ArcFace raw norm of restored face)) | 1 - predicted occlusion ratio (mask head) | sigmoid(z(log variance of Laplacian of the input face crop)) |

`quality_score` = mean of the four.

## 9. Overfitting controls (all on by default)

Identity-disjoint split; pretrained recognizers frozen; DiffAugment on D; dropout in the U-Net bottleneck; EMA weights;
early stopping on validation; train probe gap monitored; fusion gate small with dropout and weight decay, shipped only
if its validation rank-1 beats the best parameter-free method (F1, F2, F4) by at least 2 of the 96 validation
queries.

## 10. Reproducibility

Seed 42 for Python, NumPy, torch. `torch.backends.cudnn.benchmark = True` (speed over bitwise determinism).
Every number in a report must be traceable to a `run_id`.
