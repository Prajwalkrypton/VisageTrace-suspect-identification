# Model Phase 3: validation

| Prompt | Check | Pass condition |
|---|---|---|
| M3.1 | unit tests | dataset shapes, mask in {0,1}, flip applied to cond/mask/target together, sampler balance per batch |
| M3.1 | smoke run | 3 epochs on 16 people, eval every epoch, run dir complete, per_cell_rank1.png and mask_head.png exist |
| M3.1 | misses counted | a test with one forced `detected=false` probe lowers rank-1 by exactly 1/N |
| M3.1 | VRAM | batch chosen so peak VRAM < 85% |
| M3.2 | training run | finished; best_ema.pth; anomalies reviewed and acted on |
| M3.2 | beats baseline | val rank-1 of gan2_cctv > gfpgan_cctv baseline from M1.4, overall and on at least 5 of 8 cells |
| M3.2 | mask head | val mask IoU and F1 reported; IoU > 0.7 expected |
| M3.2 | gap | train_rank1 - val_rank1 at best epoch < 0.35 |
| M3.3 | report | `model/reports/gan_cctv/REPORT.md`: config, metrics vs baselines per cell, all plots, sample grids, findings |
