# Model Phase 2: validation

| Prompt | Check | Pass condition |
|---|---|---|
| M2.1 | unit tests | `pytest model/tests -q` passes (dataset shapes, augment keeps sketch/photo aligned, trainer imports) |
| M2.1 | augmentation alignment | test: identical image as sketch and photo stays identical after the shared geometric augment |
| M2.1 | smoke run | `--max-epochs 4 --limit-ids 16` with eval every 2 epochs finishes, run dir complete (section 4 of training_protocol) |
| M2.1 | overfit check | 8 train people, 60 epochs, no augmentation: train-probe id_cos > 0.6 and g_l1 drops > 50% |
| M2.1 | VRAM | peak VRAM at the chosen batch < 85% of total |
| M2.1 | Ctrl+C handling | interrupt a smoke run; summary.json written with stopped_by_user |
| M2.2 | pretrain (optional) | run finished or skipped; samples show face structure; EMA checkpoint path recorded |
| M2.3 | fine-tune run | finished by early stop or max epochs; best_ema.pth exists; anomalies.md reviewed, every line has an action |
| M2.3 | beats baseline | val rank-1 of gan1_sketch > raw_sketch baseline from M1.4 (report both) |
| M2.3 | gap | train_rank1 - val_rank1 at best epoch < 0.35 |
| M2.4 | report | `model/reports/gan_sketch/REPORT.md` with config table, best metrics, all standard plots, 3 sample grids (early/mid/best), 5 findings |
