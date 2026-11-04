"""
Write a realistic MOCK training run folder (numpy + OpenCV only, no torch) in the exact run-directory format,
so ingestion, the backend runs endpoints and the frontend Training page can be built before real training exists.

    python ingest/make_mock_run.py --out ../model/runs --phase M2 --name mock_gan1 --epochs 120
    python ingest/make_mock_run.py --out ../model/runs --phase M3 --name mock_gan2 --epochs 60 --mask

Every title and summary carries "MOCK". Delete these folders before Integration (I1.2 does it).
Target location: database/ingest/make_mock_run.py
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

CELLS = [f"{o}/{q}" for o in ("none", "mask", "glasses", "both") for q in ("clean", "degraded")]


def curve(x, start, end, tau, noise, rng):
    return end + (start - end) * np.exp(-x / tau) + rng.normal(0, noise, len(x))


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def placeholder_png(path, title, w=640, h=360):
    img = np.full((h, w, 3), 255, np.uint8)
    cv2.rectangle(img, (40, 30), (w - 20, h - 40), (220, 220, 220), 1)
    cv2.putText(img, f"MOCK: {title}", (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 80), 1, cv2.LINE_AA)
    xs = np.linspace(50, w - 30, 60)
    ys = h - 60 - (h - 140) * (1 - np.exp(-np.linspace(0, 4, 60)))
    cv2.polylines(img, [np.stack([xs, ys], 1).astype(np.int32)], False, (235, 130, 59), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="M2")
    ap.add_argument("--name", default="mock")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--iters", type=int, default=19, help="iterations per epoch")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--mask", action="store_true", help="GAN 2.0 style: mask metrics + per-cell")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    run = Path(a.out) / f"20261101-0900_{a.phase}_{a.name}"
    for sub in ("eval", "plots", "samples", "checkpoints"):
        (run / sub).mkdir(parents=True, exist_ok=True)

    steps = np.arange(10, a.epochs * a.iters + 1, 10)
    ep_of = steps / a.iters
    st = {
        "step": steps, "epoch": np.ceil(ep_of).astype(int),
        "g_l1": curve(ep_of, 0.45, 0.09, 30, 0.01, rng), "g_adv": curve(ep_of, 0.9, 0.55, 20, 0.05, rng),
        "g_vgg": curve(ep_of, 2.4, 1.1, 35, 0.06, rng), "g_id": np.where(ep_of > 2, curve(ep_of, 0.8, 0.35, 40, 0.02, rng), 0),
        "g_nce": np.where(ep_of > 20, curve(ep_of, 3.5, 1.2, 40, 0.08, rng), 0),
        "d_total": curve(ep_of, 0.25, 0.18, 30, 0.02, rng),
        "d_real_mean": np.clip(curve(ep_of, 0.55, 0.72, 25, 0.03, rng), 0, 1),
        "d_fake_mean": np.clip(curve(ep_of, 0.45, 0.30, 25, 0.03, rng), 0, 1),
        "grad_norm_g": np.abs(curve(ep_of, 8, 3, 30, 0.6, rng)), "grad_norm_d": np.abs(curve(ep_of, 4, 2, 30, 0.4, rng)),
    }
    st["g_total"] = st["g_adv"] + 100 * st["g_l1"] + 10 * st["g_vgg"] + 5 * st["g_id"] + st["g_nce"]
    if a.mask:
        st["g_mask"] = curve(ep_of, 1.2, 0.15, 10, 0.03, rng)
    write_csv(run / "steps.csv", [{k: (float(v[i]) if k not in ("step", "epoch") else int(v[i])) for k, v in st.items()}
                                  for i in range(len(steps))])

    eps = np.arange(a.eval_every, a.epochs + 1, a.eval_every)
    val_r1 = np.clip(curve(eps, 0.15, 0.72, 30, 0.04, rng), 0, 1)
    rows, best = [], (0, -1)
    for i, e in enumerate(eps):
        r1 = float(np.round(val_r1[i] * 12) / 12)
        row = {"epoch": int(e), "train_rank1": float(min(1.0, 0.2 + e / 40)), "val_rank1": r1,
               "val_rank3": min(1.0, r1 + 0.12), "val_rank5": min(1.0, r1 + 0.2), "val_mrr": r1 * 0.9 + 0.08,
               "val_id_cos": float(0.25 + 0.35 * (1 - np.exp(-e / 40))), "train_id_cos": float(0.3 + 0.5 * (1 - np.exp(-e / 25))),
               "val_ssim": float(0.45 + 0.2 * (1 - np.exp(-e / 30))), "val_psnr": float(15 + 4 * (1 - np.exp(-e / 30))),
               "val_lpips": float(0.45 - 0.15 * (1 - np.exp(-e / 30))), "val_auc": float(0.8 + 0.15 * (1 - np.exp(-e / 30))),
               "val_ap": float(0.3 + 0.4 * (1 - np.exp(-e / 30))), "val_f1": float(0.3 + 0.35 * (1 - np.exp(-e / 30))),
               "val_precision": float(0.35 + 0.35 * (1 - np.exp(-e / 30))), "val_recall": float(0.3 + 0.3 * (1 - np.exp(-e / 30))),
               "val_accuracy": float(0.97 + 0.02 * (1 - np.exp(-e / 30))), "lr_g": 2e-4 if e < a.epochs / 2 else 2e-4 * (a.epochs - e) / (a.epochs / 2),
               "vram_peak_gb": 3.4}
        if a.mask:
            row.update({"val_mask_iou": float(0.5 + 0.38 * (1 - np.exp(-e / 10))), "val_mask_dice": float(0.65 + 0.28 * (1 - np.exp(-e / 10))),
                        "val_mask_f1": float(0.65 + 0.28 * (1 - np.exp(-e / 10))), "val_mask_precision": 0.9, "val_mask_recall": 0.88})
        rows.append(row)
        if r1 > best[1]:
            best = (int(e), r1)
        payload = {"retrieval": {"rank1": r1, "cmc": [min(1.0, r1 + 0.05 * k) for k in range(20)]}}
        if a.mask:
            payload["per_cell_rank1"] = {c: float(np.clip(r1 + (0.15 if "clean" in c else -0.1) - (0.1 if "both" in c else 0), 0, 1)) for c in CELLS}
        (run / "eval" / f"epoch_{int(e):04d}.json").write_text(json.dumps(payload))
        placeholder_png(run / "samples" / f"epoch_{int(e):04d}.png", f"samples epoch {e}", 480, 320)
    write_csv(run / "epochs.csv", rows)

    for name in ("loss_generator", "loss_discriminator", "d_outputs", "rank_train_vs_val", "identity_cosine",
                 "image_quality", "verification", "roc_latest", "pr_latest", "cmc_latest", "score_hist_latest") + \
                (("mask_head", "per_cell_rank1") if a.mask else ()):
        placeholder_png(run / "plots" / f"{name}.png", name)
    (run / "config.yaml").write_text(f"mock: true\nphase: {a.phase}\nepochs: {a.epochs}\n")
    (run / "summary.json").write_text(json.dumps({
        "run_id": run.name, "phase": a.phase, "title": f"MOCK {a.name}", "best_epoch": best[0],
        "best": {"val_rank1": best[1], "val_rank3": min(1.0, best[1] + 0.12), "val_auc": 0.93}, "epochs_run": a.epochs,
        "stopped_early": False, "anomalies": []}, indent=2))
    (run / "anomalies.md").write_text("- epoch 35 [A2] MOCK example anomaly. Action: diffaug p 0.8 -> 1.0\n")
    print(f"wrote {run}")


if __name__ == "__main__":
    main()
