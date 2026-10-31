# Watching a run live

Terminal 1: the training command. Terminal 2:

```bash
cd model && python scripts/watch_run.py runs/<run_id>
tensorboard --logdir runs --port 6006        # optional, http://localhost:6006
```

Open `runs/<run_id>/plots/` in VS Code or the file explorer; images refresh every eval.

## The 6 plots to check at every eval, and what "good" looks like

| Plot | Good | Act if |
|---|---|---|
| `loss_generator.png` | g_l1 falling, g_id falling after its ramp | g_l1 flat from the start (B1) |
| `d_outputs.png` | two separated but not saturated lines | gap > 0.85 (A2), lines merged after epoch 10 (A3) |
| `rank_train_vs_val.png` | val rising, gap below 35 points | gap > 35 (A5), val falling for 4 evals (A6) |
| `identity_cosine.png` | val_id_cos rising after epoch 20 | falling while L1 improves (B4) |
| `image_quality.png` | SSIM up, LPIPS down | LPIPS rising (over-sharpening, check w_vgg) |
| `progress.gif` / latest sample | recognisable faces, consistent colours | checkerboard or colour cast (B3), identical faces (A4) |

## Stopping by hand

`Ctrl+C` is safe: the trainer catches KeyboardInterrupt, writes `summary.json` with `stopped_by_user: true`, renders the
plots and keeps `best_ema.pth`. Resume with `--resume runs/<run_id>/checkpoints/last.pth` if needed.
