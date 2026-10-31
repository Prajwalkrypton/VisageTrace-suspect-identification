# Model Phase 2: GAN 1.0 sketch -> photo (Pranav, Day 2)

---

## M2.1 Dataset, trainer, smoke and overfit tests

Model: Opus. Expected: 40 min coding + 15 min GPU.

~~~
Follow CLAUDE.md. Read, in this order:
docs/model/shared/training_protocol.md (all), docs/model/phase_2_gan_sketch/context/01_gan1_spec.md,
docs/model/phase_2_gan_sketch/material/train_loop_reference.py, docs/model/shared/anomaly_playbook.md.
The loop, losses, metrics, plots and utilities are already in visagetrace (copied in M0.2). Reuse them; do not
re-implement them.

1. Write visagetrace/data/datasets.py::SketchPhotoDataset, visagetrace/train/train_sketch.py and
   scripts/20_train_sketch.py exactly as specified (including --resume, --max-epochs, --limit-ids, Ctrl+C handling,
   tqdm progress, one console line per eval).
2. Tests in model/tests/test_sketch_data.py: shapes and ranges; shared geometric augment keeps an identical
   sketch/photo pair identical; bank_idx matches the sorted train keys; no val/test key in the train dataset.
3. Smoke run: --stage finetune --max-epochs 4 --limit-ids 16 with eval.every_epochs overridden to 2. Verify the run
   directory has every item in training_protocol section 4 and that render_run produced the standard plots.
4. Overfit run: 8 train people, augmentation off, 60 epochs, eval every 10 on the same 8 (train probe). Expect
   train-probe id_cos > 0.6 and g_l1 down > 50%. If not, find the bug before going further.
5. Interrupt a smoke run with Ctrl+C after its first eval and confirm summary.json says stopped_by_user.
6. Report peak VRAM and seconds per epoch at the configured batch; set finetune.batch_size to the largest batch from
   model/reports/env/env_report.json that keeps peak VRAM under 85%.
Gate: M2.1 rows of tests/validation.md with the numbers.
~~~

---

## M2.2 Optional pretraining on pseudo-sketches

Model: Sonnet (the code exists; this is running and watching). Expected: 1-3 h GPU. Skip if M1.5 was skipped.

~~~
Follow CLAUDE.md. Read docs/model/phase_2_gan_sketch/context/02_watching_training.md.
Run: python scripts/20_train_sketch.py --config configs/gan_sketch.yaml --stage pretrain --name pretrain
with pretrain.enabled true. Identity losses are off in this stage (no labels). Evaluate every epoch on the CUHK
validation probes anyway (val_id_cos and SSIM tell us whether the prior transfers).
While it runs, every eval: read the new epochs.csv row and anomalies.md, act on anomalies per the playbook.
Stop when val_id_cos has not improved for 3 epochs or after pretrain.epochs.
Then set finetune.init_from in configs/gan_sketch.yaml to this run's checkpoints/best_ema.pth and record it in
docs/status/DECISIONS.md.
Gate: epochs run, best val_id_cos and SSIM, samples path, init_from path.
~~~

---

## M2.3 Fine-tune on CUHK (the main GAN 1.0 run)

Model: Sonnet to launch and monitor; switch to Opus only if an anomaly needs code changes. Expected: 1-2 h GPU.

~~~
Follow CLAUDE.md. Read docs/model/phase_2_gan_sketch/context/02_watching_training.md and
docs/model/shared/anomaly_playbook.md.
Run: python scripts/20_train_sketch.py --config configs/gan_sketch.yaml --stage finetune --name finetune
(from scratch use lr_g = lr_d = 2e-4; from a pretrain checkpoint keep 1e-4).
Monitor: after each eval line, read epochs.csv and anomalies.md. For A1-A6 or B1-B9 take the playbook action. If the
action is a config change, stop with Ctrl+C, change configs/gan_sketch.yaml, resume from last.pth, and log the change
in the run's anomalies.md and in DECISIONS.md. Never select a checkpoint by looking at test data.
When it finishes, print: best epoch, val rank-1/3/5, MRR, AUC, AP, F1, precision, recall, id_cos, SSIM, PSNR, LPIPS,
train-probe rank-1, and the raw_sketch baseline from model/reports/baselines/summary.json for comparison.
Gate: M2.3 rows of tests/validation.md.
~~~

---

## M2.4 GAN 1.0 report

Model: Sonnet. Expected: 10 min.

~~~
Follow CLAUDE.md. Read docs/model/shared/metrics_and_plots.md.
Write scripts/21_report_sketch.py and run it on the M2.3 run (and the M2.2 run if it exists). REPORT.md in
model/reports/gan_sketch/ must contain: config table (all hyperparameters), training time and GPU, best-epoch metrics
table vs the raw_sketch baseline, every standard plot embedded, sample grids at the first eval, middle and best
epoch, progress.gif, anomalies and the actions taken, and 5 findings grounded in numbers. Open 3 images to confirm
they render. Update model/runs/RUNS.md if the trainer did not.
Gate: M2.4 row, report path, the 5 findings.
~~~
