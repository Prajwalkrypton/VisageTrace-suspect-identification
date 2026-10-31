# Anomaly playbook (fix it then and there)

`AnomalyMonitor` in `train_utils.py` detects A1 to A6 automatically after every eval and appends to
`<run>/anomalies.md`. The agent must read that file after every eval it sees and act on new lines.
Other items are checked by the agent when reviewing plots.

| Code | Symptom | Likely cause | Action (in this order) |
|---|---|---|---|
| A1 | NaN or inf in any loss | LR too high, AMP overflow, bad input | stop; resume from last good checkpoint with LR / 2; check inputs are in [-1, 1]; disable AMP for one epoch to confirm |
| A2 | D(real) - D(fake) > 0.85 for 2 evals | D wins, G gets no signal | DiffAugment p -> 1.0; D LR / 2; if still, add label smoothing 0.9 |
| A3 | D(real) ≈ D(fake) after epoch 10 | D is not learning or ignores the condition | check D input is cat(cond, img); fine if val metrics still rise |
| A4 | out_std_batch < 0.02 | mode collapse | resume from earlier checkpoint; lower w_adv to 0.5; confirm dropout is active in train mode |
| A5 | train_rank1 - val_rank1 > 0.35 | overfitting | rely on best EMA checkpoint; stronger augmentation; freeze first 3 encoder blocks; stop early |
| A6 | val_rank1 > 10 points below its best for 4 evals | past the optimum | let early stopping end the run; do not keep training "to see" |
| B1 | L1 flat for 20 epochs from the start | LR too low or data/target mismatch | view samples/; check sketch and photo align (overlay); check normalisation |
| B2 | outputs look like the input, not the target | identity mapping via skip connections | expected early; if it persists past 30 epochs, raise w_vgg to 20 |
| B3 | colour cast or checkerboard in samples | VGG weight or upsampling | we use upsample+conv already; lower w_vgg to 5 |
| B4 | identity cosine falls while L1 improves | blurry average faces | raise w_id_max to 8, start InfoNCE earlier |
| B5 | one CCTV cell > 10 points below mean val rank-1 | imbalance | sampler weak_cell_boost 1.5 for that cell for 10 epochs |
| B6 | GFPGAN changes identity on degraded cells (gfpgan_cctv rank-1 < raw_cctv) | prior hallucination | GFPGAN weight 0.5 (blend); bypass for faces < 48 px |
| B7 | CUDA OOM | batch too large | halve batch, keep LR; enable gradient checkpointing only as last resort |
| B8 | eval takes > 3 minutes | ArcFace on CPU | check onnxruntime CUDAExecutionProvider is active |
| B9 | val numbers jump by exactly 1/12 between evals | normal: 12 people | judge trends over 3 evals, not single values |

Every fix is logged: a line in `<run>/anomalies.md` with "Action taken", and in the gate block under
"Anomalies found and fixed".
