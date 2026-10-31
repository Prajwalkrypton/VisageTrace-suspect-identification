# GAN 1.0 specification (sketch -> photo)

## Files to write

| File | Content |
|---|---|
| `visagetrace/data/datasets.py` | `SketchPhotoDataset` (+ `DeoccDataset` later in Phase 3) |
| `visagetrace/train/train_sketch.py` | trainer: builds everything, calls `loop.train_one_epoch` / `loop.evaluate` |
| `scripts/20_train_sketch.py` | CLI: `--config configs/gan_sketch.yaml --stage pretrain|finetune --name <tag> [--max-epochs N] [--limit-ids N]` |
| `scripts/21_report_sketch.py` | builds `model/reports/gan_sketch/REPORT.md` from a run dir |

## SketchPhotoDataset

- Items: keys of the requested split from `pairs.csv`; loads aligned sketch (1 channel) and aligned photo (3 channels,
  RGB order inside tensors), both scaled to [-1, 1].
- Train augment (config `data.augment`), applied with ONE shared geometric transform to sketch and photo:
  horizontal flip p 0.5, affine rotation ±5° and scale ±4% (same matrix for both, border reflect).
  Sketch-only photometric: contrast factor in [0.8, 1.25], 1-px erode or dilate with p 0.3, Gaussian paper noise
  std 0.03. Photo gets no photometric augment (it is the target).
- Returns `{"cond", "target", "bank_idx", "identity"}`. `bank_idx` = index of the key in the sorted train key list.
- Pretrain variant reads `external/celeba_pseudo/pairs.csv`; no `bank_idx` (identity losses off).

## Trainer (train_sketch.py)

1. Load config, `seed_everything`, `RunDir(paths.RUNS, "M2", name, config)`, `MetricLogger`, `AnomalyMonitor`.
2. Models: `UNetAttn(1, 3, nf, depth, attn_res, dropout)` + `init_weights`; `PatchDiscriminator(in_ch=4)`. If
   `finetune.init_from` is set, load the EMA generator weights from that checkpoint.
3. Adam (betas 0.5, 0.999), linear LR decay to 0 from `lr_decay_start` (LambdaLR), `GradScaler`, `EMA(G, 0.999)`.
4. Losses: `VGGPerceptual()`, `FaceNetEmbedder(template.facenet_box)`, InfoNCE bank = FaceNet embeddings of the 76 train
   aligned photos, computed once, frozen.
5. Eval sets, built once: validation probes (12) and the train probe set (first 12 train keys sorted), gallery =
   ArcFace `embed_canonical` of the 88 train+val aligned photos (flip TTA). `lpips.LPIPS(net="alex")` for LPIPS.
6. Loop: `train_one_epoch(...)`; every `eval.every_epochs`: evaluate val and train probe with the EMA generator,
   log `val_*` and `train_rank1`, `train_id_cos`, `lr_g`, `lr_d`, vram; `save_eval`; `AnomalyMonitor.check` (print new
   anomalies and apply the playbook action if it is a config change, then continue); sample grid of 6 fixed val
   people (sketch | generated | target) to `samples/epoch_XXXX.png`; `render_run`; checkpoint `last.pth`;
   `best_ema.pth` on improvement of `val_rank1 + 0.001 * val_id_cos`; early stopping.
7. End: `summary.json`, `append_registry`, final `render_run`, copy key plots to `model/reports/gan_sketch/`.
8. Console: one tqdm bar per epoch with live `g_l1`, `d_total`, `it/s`; one line per eval with val rank-1/3, AUC,
   id_cos, SSIM, LPIPS, best so far.

## Expected behaviour (what healthy training looks like)

- `g_l1` falls steadily for 50+ epochs, then flattens. `d_real_mean` stays roughly 0.6-0.9 and `d_fake_mean` 0.1-0.4.
- Samples: blurry average faces by epoch 5-10, correct face shape and hair by about epoch 30, identity-specific detail
  after the identity loss ramps in (epoch 20+).
- `val_id_cos` rises after epoch 20. `val_rank1` is noisy (12 people); look at the trend over 3 evals.
- The train-probe rank-1 will reach 1.0 well before validation does. That is expected; watch the gap (A5).

## Time on a 6 GB laptop GPU (estimate; measure with the smoke run)

Fine-tune: 19 iterations per epoch at batch 4, roughly 20-40 s per epoch including the 5-epoch eval amortised:
200 epochs about 1.5 to 2 h, usually stopped earlier. Pretrain on 10k pairs at batch 8: about 15-25 min per epoch.
