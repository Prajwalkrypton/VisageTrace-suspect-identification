"""
Plotting for VisageTrace. Every figure is a PNG at 150 dpi in <run>/plots/.

render_run(run_dir) regenerates every plot from the CSV / JSON files of a run, so it can be
called by the trainer after each eval AND by `scripts/watch_run.py` from a second terminal
while training is in progress.

Target location in repo: model/visagetrace/eval/plots.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#4b5563", "#ca8a04"]
plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.25, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _smooth(y, k):
    if k <= 1 or len(y) < k:
        return y
    return pd.Series(y).rolling(k, min_periods=1).mean().values


def plot_series(df, x, columns, title, path, ylabel="", smooth=1, logy=False, raw_alpha=0.25):
    cols = [c for c in columns if c in df.columns and df[c].notna().any()]
    if not cols:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, c in enumerate(cols):
        d = df[[x, c]].dropna()
        color = PALETTE[i % len(PALETTE)]
        if smooth > 1:
            ax.plot(d[x], d[c], color=color, alpha=raw_alpha, lw=0.8)
        ax.plot(d[x], _smooth(d[c].values, smooth), color=color, lw=1.6, label=c)
    ax.set_title(title); ax.set_xlabel(x); ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    ax.legend(fontsize=7, ncol=2)
    return _save(fig, path)


def plot_roc(roc_dict, path, title="ROC"):
    """roc_dict: {label: {"fpr": [...], "tpr": [...], "auc": float}}"""
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    for i, (name, r) in enumerate(roc_dict.items()):
        ax.plot(r["fpr"], r["tpr"], color=PALETTE[i % 8], lw=1.6, label=f"{name} (AUC {r['auc']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#9ca3af", lw=0.8)
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.set_xlabel("False accept rate"); ax.set_ylabel("True accept rate"); ax.set_title(title)
    ax.legend(fontsize=7, loc="lower right")
    return _save(fig, path)


def plot_pr(pr_dict, path, title="Precision-Recall"):
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    for i, (name, r) in enumerate(pr_dict.items()):
        ax.plot(r["recall"], r["precision"], color=PALETTE[i % 8], lw=1.6, label=f"{name} (AP {r['ap']:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title(title)
    ax.legend(fontsize=7)
    return _save(fig, path)


def plot_cmc(cmc_dict, path, title="CMC"):
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    for i, (name, cmc) in enumerate(cmc_dict.items()):
        r = np.arange(1, len(cmc) + 1)
        ax.plot(r, cmc, marker="o", ms=3, color=PALETTE[i % 8], lw=1.6, label=f"{name} (R1 {cmc[0]:.2f})")
    ax.set_xlabel("Rank"); ax.set_ylabel("Identification rate"); ax.set_ylim(0, 1.02)
    ax.set_title(title); ax.legend(fontsize=7)
    return _save(fig, path)


def plot_score_hist(genuine, impostor, threshold, path, title="Score distribution"):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    bins = np.linspace(min(np.min(impostor), np.min(genuine)), 1, 60)
    ax.hist(impostor, bins=bins, alpha=0.6, density=True, color=PALETTE[1], label="impostor")
    ax.hist(genuine, bins=bins, alpha=0.6, density=True, color=PALETTE[0], label="genuine")
    ax.axvline(threshold, color="black", ls="--", lw=1, label=f"threshold {threshold:.3f}")
    ax.set_xlabel("cosine similarity"); ax.set_title(title); ax.legend(fontsize=7)
    return _save(fig, path)


def plot_cell_heatmap(values, path, title="Rank-1 per CCTV condition"):
    """values: {"none/clean": 0.9, "mask/degraded": 0.4, ...}"""
    occs = ["none", "mask", "glasses", "both"]
    quals = ["clean", "degraded"]
    m = np.array([[values.get(f"{o}/{q}", np.nan) for q in quals] for o in occs])
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    im = ax.imshow(m, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(2), quals); ax.set_yticks(range(4), occs); ax.grid(False)
    for i in range(4):
        for j in range(2):
            if not np.isnan(m[i, j]):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center",
                        color="white" if m[i, j] < 0.6 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046); ax.set_title(title)
    return _save(fig, path)


def plot_embedding_2d(emb, ids, kinds, path, title="t-SNE of test embeddings", max_ids=20):
    """kinds: per-row label such as 'gallery', 'sketch', 'cctv', 'fused'."""
    from sklearn.manifold import TSNE
    ids, kinds = np.asarray(ids), np.asarray(kinds)
    keep_ids = np.unique(ids)[:max_ids]
    sel = np.isin(ids, keep_ids)
    xy = TSNE(n_components=2, perplexity=min(30, max(5, sel.sum() // 4)), init="pca",
              random_state=0).fit_transform(emb[sel])
    markers = {"gallery": "*", "sketch": "s", "cctv": "o", "fused": "^"}
    fig, ax = plt.subplots(figsize=(6, 5))
    cmap = plt.get_cmap("tab20")
    for i, pid in enumerate(keep_ids):
        for kind, mk in markers.items():
            s = (ids[sel] == pid) & (kinds[sel] == kind)
            if s.any():
                ax.scatter(xy[s, 0], xy[s, 1], marker=mk, s=60 if kind == "gallery" else 18,
                           color=cmap(i % 20), edgecolor="black" if kind == "gallery" else "none", lw=0.5)
    for kind, mk in markers.items():
        ax.scatter([], [], marker=mk, color="gray", label=kind)
    ax.legend(fontsize=7); ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    return _save(fig, path)


def sample_grid(rows, path, labels=None, tile=160):
    """rows: list of lists of HxWx3 uint8 RGB arrays (same count per row)."""
    from PIL import Image
    n_r, n_c = len(rows), len(rows[0])
    top = 22 if labels else 0
    canvas = Image.new("RGB", (n_c * tile, top + n_r * tile), "white")
    for i, r in enumerate(rows):
        for j, im in enumerate(r):
            canvas.paste(Image.fromarray(im).resize((tile, tile)), (j * tile, top + i * tile))
    if labels:
        from PIL import ImageDraw
        d = ImageDraw.Draw(canvas)
        for j, lab in enumerate(labels):
            d.text((j * tile + 4, 5), lab, fill="black")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    return path


def make_progress_gif(sample_dir, path, duration_ms=400):
    """Animate samples/epoch_XXXX.png into one GIF showing how outputs evolve."""
    from PIL import Image
    frames = [Image.open(p).convert("P", palette=Image.ADAPTIVE)
              for p in sorted(Path(sample_dir).glob("epoch_*.png"))]
    if len(frames) < 2:
        return None
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0)
    return path


# ---------------------------------------------------------------- whole run

GAN_PANELS = [
    ("loss_generator.png", "steps", ["g_total", "g_adv", "g_l1", "g_vgg", "g_id", "g_nce", "g_mask"], "Generator losses", True),
    ("loss_discriminator.png", "steps", ["d_total", "d_real", "d_fake"], "Discriminator losses", True),
    ("d_outputs.png", "steps", ["d_real_mean", "d_fake_mean"], "D(x) vs D(G(x)) mean output", True),
    ("grad_norms.png", "steps", ["grad_norm_g", "grad_norm_d"], "Gradient norms", True),
    ("lr.png", "epochs", ["lr_g", "lr_d"], "Learning rate", False),
    ("rank_train_vs_val.png", "epochs", ["train_rank1", "val_rank1", "val_rank3", "val_rank5"], "Identification accuracy (rank-k)", False),
    ("identity_cosine.png", "epochs", ["train_id_cos", "val_id_cos"], "Identity cosine (generated vs ground truth, ArcFace)", False),
    ("image_quality.png", "epochs", ["val_ssim", "val_lpips"], "Image quality (SSIM up, LPIPS down)", False),
    ("psnr.png", "epochs", ["val_psnr"], "PSNR (dB)", False),
    ("verification.png", "epochs", ["val_auc", "val_ap", "val_f1", "val_precision", "val_recall", "val_accuracy"], "Verification metrics", False),
    ("mask_head.png", "epochs", ["val_mask_iou", "val_mask_dice", "val_mask_f1", "val_mask_precision", "val_mask_recall"], "Occlusion mask head", False),
    ("vram.png", "epochs", ["vram_peak_gb"], "Peak VRAM (GB)", False),
]


def render_run(run_dir):
    run_dir = Path(run_dir)
    out = []
    frames = {}
    for kind in ("steps", "epochs"):
        p = run_dir / f"{kind}.csv"
        if p.exists() and p.stat().st_size > 0:
            frames[kind] = pd.read_csv(p)
    for fname, kind, cols, title, smooth in GAN_PANELS:
        df = frames.get(kind)
        if df is None:
            continue
        x = "step" if kind == "steps" else "epoch"
        r = plot_series(df, x, cols, title, run_dir / "plots" / fname, smooth=25 if smooth else 1)
        if r:
            out.append(r)
    evals = sorted((run_dir / "eval").glob("epoch_*.json"))
    if evals:
        last = json.loads(evals[-1].read_text())
        if "verification" in last:
            v = last["verification"]
            out.append(plot_roc({"val": {**v["roc"], "auc": v["auc"]}}, run_dir / "plots" / "roc_latest.png"))
            out.append(plot_pr({"val": {**v["pr"], "ap": v["ap"]}}, run_dir / "plots" / "pr_latest.png"))
        if "retrieval" in last:
            out.append(plot_cmc({"val": last["retrieval"]["cmc"]}, run_dir / "plots" / "cmc_latest.png"))
        if "per_cell_rank1" in last:
            out.append(plot_cell_heatmap(last["per_cell_rank1"], run_dir / "plots" / "per_cell_rank1.png"))
        if "scores" in last:
            s = last["scores"]
            out.append(plot_score_hist(np.array(s["genuine"]), np.array(s["impostor"]), s["threshold"],
                                       run_dir / "plots" / "score_hist_latest.png"))
    gif = make_progress_gif(run_dir / "samples", run_dir / "plots" / "progress.gif")
    if gif:
        out.append(gif)
    return [str(p) for p in out if p]
