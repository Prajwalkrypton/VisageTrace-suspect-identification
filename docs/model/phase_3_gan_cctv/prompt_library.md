# Model Phase 3: GAN 2.0 CCTV de-occlusion (Pranav, Day 2-3)

---

## M3.1 Dataset, trainer, smoke test

Model: Opus. Expected: 30 min coding + 10 min GPU.

~~~
Follow CLAUDE.md. Read docs/model/phase_3_gan_cctv/context/01_gan2_spec.md, docs/model/shared/training_protocol.md,
and model/visagetrace/train/train_sketch.py (reuse its structure; factor shared trainer code into
visagetrace/train/common.py helpers instead of copy-pasting).
1. Write DeoccDataset, train_deocc.py, scripts/30_train_deocc.py per the spec, including the honest evaluation with
   misses, the 5-column sample grid, weak-cell boost and hard-identity weighting with logging.
2. Tests in model/tests/test_deocc.py: shapes; mask binary; joint flip; CellBalancedSampler gives 8 distinct cells per
   batch of 8; a forced miss lowers rank-1 by exactly 1/N.
3. Smoke run: --max-epochs 3 --limit-ids 16, eval every epoch. Confirm run dir, per_cell_rank1.png, mask_head.png.
4. Measure peak VRAM and seconds per epoch at batch 8; fall back to 4 if > 85% VRAM. Put the value in the config.
Gate: M3.1 rows.
~~~

---

## M3.2 Train GAN 2.0

Model: Sonnet to run and monitor; Opus only for code fixes. Expected: 2-4 h GPU.

~~~
Follow CLAUDE.md. Read docs/model/phase_2_gan_sketch/context/02_watching_training.md and
docs/model/shared/anomaly_playbook.md.
Run python scripts/30_train_deocc.py --config configs/gan_cctv.yaml --name main
Monitor every eval exactly as in M2.3 (read epochs.csv, anomalies.md, per_cell_rank1.png; act per playbook; config
changes via Ctrl+C, edit, --resume, logged). If val rank-1 plateaus in the first 15 epochs, stop and restart once with
the GAN 1.0 warm start described in the spec; keep whichever run has the better best val rank-1.
At the end print the per-cell table (gan2_cctv vs gfpgan_cctv vs raw_cctv), overall rank-1/3/5, AUC, F1, mask IoU/F1,
id_cos, SSIM, LPIPS, detection rate, train-probe rank-1.
Gate: M3.2 rows.
~~~

---

## M3.3 GAN 2.0 report

Model: Sonnet. Expected: 10 min.

~~~
Follow CLAUDE.md. Write scripts/31_report_deocc.py and produce model/reports/gan_cctv/REPORT.md: config table, time,
per-cell comparison table against the M1.4 baselines, all standard plots including per_cell_rank1.png and
mask_head.png, sample grids (first eval, middle, best), progress.gif, anomalies and actions, weak-cell and
hard-identity decisions over time, 5 findings. Open 3 images to confirm.
Gate: M3.3 row and findings.
~~~
