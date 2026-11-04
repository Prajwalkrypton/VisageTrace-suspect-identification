| run_id | phase | best_epoch | val_rank1 | val_rank3 | val_auc | notes |
|---|---|---|---|---|---|---|
| 20261101-2231_M2_smoke | M2 | 1 | 0.000 | 0.000 | 0.513 | stage=finetune ids=16 |
| 20261101-2305_M2_smoke2 | M2 | 1 | 0.000 | 0.000 | 0.513 | stage=finetune ids=16 |
| 20261101-2338_M2_interrupt4 | M2 | -1 | 0.000 | 0.000 | 0.000 | stage=finetune ids=4 |
| 20261101-2333_M2_overfit | M2 | 9 | 0.000 | 0.000 | 0.523 | stage=finetune ids=8 |
| 20261102-0001_M2_overfit_g | M2 | 39 | 0.833 | 1.000 | 0.995 | stage=finetune ids=8 |
| 20261102-0014_M2_batch8_probe | M2 | 1 | 0.000 | 0.000 | 0.514 | stage=finetune ids=16 |
| 20261102-0029_M2_finetune | M2 | 44 | 0.917 | 1.000 | 0.997 | stage=finetune ids=76 |
| 20261102-0110_M2_finetune_resume | M2 | 89 | 0.917 | 1.000 | 0.998 | stage=finetune ids=76 **SHIPPED** g_sketch_ema (export/weights/g_sketch_ema.pth) |
| 20261102-1231_M3_smoke | M3 | 2 | 0.260 | 0.344 | 0.838 | stage=deocc items=256 mask_iou=0.139 |
| 20261103-0138_M3_main | M3 | 9 | 0.677 | 0.792 | 0.963 | stage=deocc items=1216 mask_iou=0.919 |
| 20261103-0212_M3_main_warm | M3 | 4 | 0.719 | 0.792 | 0.951 | stage=deocc items=1216 mask_iou=0.848 |
| 20261103-0255_M3_fix | M3 | 9 | 0.812 | 0.875 | 0.974 | stage=deocc items=1216 mask_iou=0.910 **SHIPPED** g_deocc_ema (export/weights/g_deocc_ema.pth) |
| 20261103-1048_M4_fusion | M4 | — | 1.000 | 1.000 | 0.9994 | stage=fusion gate=396k val_rank1=1.000 (beats F4 0.979 by +2/96) **SHIPPED** fusion_gate (export/weights/fusion_gate.pth) |
| 20261103-2121_M2_M5_gan1_id8 | M2 | 109 | 0.917 | 1.000 | 0.997 | stage=finetune ids=76 NOT_SHIPPED (M5.1 B1 trial w_id_max8/nce10; ties incumbent 0110 on rank-1, worse SSIM/LPIPS/F1/AUC). Shipped sketch gen stays 20261102-0110; pass --sketch-run if re-running 40_embed_cache |
| 20261104-0047_M2_M5_abl_a2 | M5 | 64 | 0.917 | 1.000 | 0.998 | stage=finetune ids=76 M5.2 A2 ablation (w_id_max=0 w_nce=0) NOT_SHIPPED |
| 20261104-0104_M3_M5_abl_b4 | M5 | 9 | 0.7813 | 0.8333 | 0.9748 | M5.2 B4 ablation (GAN2 no GFPGAN; killed at ep19, best ep9; rank1 lower than B3 0.812 confirming GFPGAN matters) |
