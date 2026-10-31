"""
End-to-end CPU test of the reference trainer: synthetic 'faces', tiny networks, 6 epochs, eval every 2,
logging, anomaly checks, plots, sample grids, checkpoints. Proves the pieces fit before real data exists.

    python docs/model/phase_2_gan_sketch/tests/test_train_loop_reference.py

Expected: RESULT PASS in about 1-3 minutes on CPU. Also runnable on CUDA (uses it if available).
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

M = Path(__file__).resolve().parents[1] / "material"
sys.path.insert(0, str(M))
sys.path.insert(0, str(M.parents[1] / "phase_3_gan_cctv" / "material"))

import nets, plots, train_utils                                    # noqa: E402
from train_loop_reference import LossCfg, evaluate, train_one_epoch  # noqa: E402

torch.manual_seed(0); np.random.seed(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
S, N_ID = 64, 16


def face(i):
    """Deterministic smooth 'face' per identity: blobs at identity-specific positions."""
    g = torch.Generator().manual_seed(i)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, S), torch.linspace(-1, 1, S), indexing="ij")
    img = torch.zeros(3, S, S)
    for _ in range(4):
        cx, cy = (torch.rand(2, generator=g) - 0.5) * 1.2
        r = 0.15 + 0.2 * torch.rand(1, generator=g)
        col = torch.rand(3, 1, 1, generator=g) * 2 - 1
        img += col * torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2))
    return img.clamp(-1, 1)


targets = torch.stack([face(i) for i in range(N_ID)])
sketches = targets.mean(0, keepdim=True)
sketches = targets.mean(1, keepdim=True)
sketches = (sketches - F.avg_pool2d(sketches, 5, 1, 2)).sign()        # crude edge-like condition
ids = [f"id-{i:02d}" for i in range(N_ID)]
proj = torch.randn(3 * 16 * 16, 512)


def embed_fn(imgs_bgr):
    x = torch.tensor(np.stack(imgs_bgr)[:, :, :, ::-1].copy()).permute(0, 3, 1, 2).float() / 127.5 - 1
    x = F.adaptive_avg_pool2d(x, 16).flatten(1)
    e = x @ proj
    n = e.norm(dim=1)
    return (e / n[:, None]).numpy(), n.numpy()


class Emb(torch.nn.Module):            # differentiable stand-in for FaceNetEmbedder
    def forward(self, x):
        return F.normalize(F.adaptive_avg_pool2d(x, 16).flatten(1) @ proj.to(x.device), dim=1)


train_ids = list(range(12))
loader = [{"cond": sketches[b], "target": targets[b], "bank_idx": torch.tensor(b)}
          for b in [train_ids[i:i + 4] for i in range(0, 12, 4)]]
embedder = Emb().to(dev)
bank = embedder(targets[train_ids].to(dev)).detach()
probes = [{"cond": sketches[i], "target": targets[i], "identity": ids[i]} for i in range(N_ID)]
g_emb, _ = embed_fn([np.ascontiguousarray(((t.permute(1, 2, 0).numpy() + 1) * 127.5).astype(np.uint8)[:, :, ::-1]) for t in targets])

G = nets.UNetAttn(in_ch=1, out_ch=3, nf=16, depth=6, size=S, attn_res=16).to(dev); nets.init_weights(G)
D = nets.PatchDiscriminator(in_ch=4, nf=16).to(dev)
opt_g = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
opt_d = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda")
ema = train_utils.EMA(G, 0.9)
cfg = LossCfg(w_vgg=0.0, id_ramp_end=2, nce_start_epoch=2, diffaug_p=1.0)

tmp = Path(tempfile.mkdtemp())
run = train_utils.RunDir(tmp / "runs", "M2", "reftest", {"cfg": cfg.__dict__})
log = train_utils.MetricLogger(run.root, use_tensorboard=False)
mon = train_utils.AnomalyMonitor(run.root)
stopper = train_utils.EarlyStopping(patience=5)
step, best = 0, None
for epoch in range(1, 41):
    step = train_one_epoch(epoch, G, D, loader, opt_g, opt_d, scaler, ema, cfg, log, step, dev,
                           embedder=embedder, bank=bank, log_every=1)
    if epoch % 5 == 0:
        flat, payload, gens = evaluate(ema.shadow, probes, embed_fn, g_emb, ids, dev)
        tr_flat, _, _ = evaluate(ema.shadow, probes[:12], embed_fn, g_emb, ids, dev)
        row = {f"val_{k}": v for k, v in flat.items()}
        row.update({"train_rank1": tr_flat["rank1"], "train_id_cos": tr_flat["id_cos"], "lr_g": opt_g.param_groups[0]["lr"]})
        row.update(train_utils.vram_stats())
        log.log_epoch(epoch, **row)
        log.save_eval(epoch, payload)
        mon.check(epoch, row)
        tiles = [[np.ascontiguousarray(((probes[i]["cond"].repeat(3, 1, 1).permute(1, 2, 0).numpy() + 1) * 127.5).astype(np.uint8)),
                  gens[i][:, :, ::-1], np.ascontiguousarray(((probes[i]["target"].permute(1, 2, 0).numpy() + 1) * 127.5).astype(np.uint8))]
                 for i in range(12, 16)]
        plots.sample_grid(tiles, run.path("samples", f"epoch_{epoch:04d}.png"), labels=["sketch", "generated", "target"], tile=96)
        is_best, stop = stopper.step(flat["rank1"] + 1e-3 * flat["id_cos"])
        if is_best:
            train_utils.save_checkpoint(run.path("checkpoints", "best_ema.pth"), G=ema.shadow, epoch=epoch)
            best = (epoch, flat)
        if stop:
            break
made = plots.render_run(run.root)

import pandas as pd  # noqa: E402
st = pd.read_csv(run.root / "steps.csv"); ep = pd.read_csv(run.root / "epochs.csv")
first, last = st["g_l1"].head(10).mean(), st["g_l1"].tail(10).mean()
checks = {
    "l1_drops": last < 0.7 * first,
    "id_loss_active_after_ramp": st.loc[st["epoch"] > 2, "w_id"].max() > 0,
    "nce_active": st.loc[st["epoch"] >= 2, "w_nce"].max() > 0,
    "epochs_csv_has_rank_and_auc": {"val_rank1", "val_auc", "val_f1", "train_rank1"} <= set(ep.columns),
    "val_rank1_improves": ep["val_rank1"].iloc[-1] >= ep["val_rank1"].iloc[0],
    "plots_written": {"loss_generator.png", "d_outputs.png", "rank_train_vs_val.png", "roc_latest.png", "progress.gif"}
                     <= {Path(p).name for p in made},
    "best_checkpoint": run.path("checkpoints", "best_ema.pth").exists(),
}
# ---- GAN 2.0 path: DeoccNet with mask head, weighted L1, per-cell metrics
torch.manual_seed(1)
occ = torch.zeros(N_ID, 1, S, S); occ[:, :, S // 2:, S // 4:3 * S // 4] = 1          # "mask" over the lower face
noisy = (targets * (1 - occ) + occ * 0.2 + 0.1 * torch.randn_like(targets)).clamp(-1, 1)
G2 = nets.DeoccNet(nf=16, mask_nf=8, depth=6, mask_depth=4, size=S, attn_res=16).to(dev); nets.init_weights(G2)
D2 = nets.PatchDiscriminator(in_ch=6, nf=16).to(dev)
o2g = torch.optim.Adam(G2.parameters(), 2e-4, betas=(0.5, 0.999)); o2d = torch.optim.Adam(D2.parameters(), 2e-4, betas=(0.5, 0.999))
ema2 = train_utils.EMA(G2, 0.9)
cfg2 = LossCfg(w_vgg=0.0, l1_mask_weight=5.0, w_mask=1.0, id_ramp_end=2, nce_start_epoch=2, diffaug_p=1.0)
run2 = train_utils.RunDir(tmp / "runs", "M3", "reftest", {"cfg": cfg2.__dict__})
log2 = train_utils.MetricLogger(run2.root, use_tensorboard=False)
loader2 = [{"cond": noisy[b], "target": targets[b], "occ_mask": occ[b], "bank_idx": torch.tensor(b)}
           for b in [train_ids[i:i + 4] for i in range(0, 12, 4)]]
probes2 = [{"cond": noisy[i], "target": targets[i], "identity": ids[i], "occ_mask": occ[i]} for i in range(N_ID)]
cells2 = ["mask/degraded" if i % 2 else "mask/clean" for i in range(N_ID)]
st2 = 0
for epoch in range(1, 21):
    st2 = train_one_epoch(epoch, G2, D2, loader2, o2g, o2d, scaler, ema2, cfg2, log2, st2, dev,
                          embedder=embedder, bank=bank, log_every=1)
    if epoch % 5 == 0:
        f2, p2, _ = evaluate(ema2.shadow, probes2, embed_fn, g_emb, ids, dev, cells=cells2)
        log2.log_epoch(epoch, **{f"val_{k}": v for k, v in f2.items()})
        log2.save_eval(epoch, p2)
made2 = {Path(p).name for p in plots.render_run(run2.root)}
ep2 = pd.read_csv(run2.root / "epochs.csv")
checks["gan2_mask_metrics_logged"] = {"val_mask_iou", "val_mask_f1", "val_mask_precision", "val_mask_recall"} <= set(ep2.columns)
checks["gan2_mask_iou_learns"] = ep2["val_mask_iou"].iloc[-1] > 0.5
checks["gan2_per_cell_and_mask_plots"] = {"per_cell_rank1.png", "mask_head.png"} <= made2
print(f"GAN2 mask IoU {ep2['val_mask_iou'].iloc[0]:.2f} -> {ep2['val_mask_iou'].iloc[-1]:.2f}, val rank1 {ep2['val_rank1'].iloc[-1]:.2f}")

for k, v in checks.items():
    print(("PASS " if v else "FAIL ") + k)
print(f"g_l1 {first:.3f} -> {last:.3f}; val rank1 {ep['val_rank1'].iloc[0]:.2f} -> {ep['val_rank1'].iloc[-1]:.2f}; "
      f"best epoch {best[0] if best else None}; run dir {run.root}")
print("RESULT:", "PASS" if all(checks.values()) else "FAIL")
sys.exit(0 if all(checks.values()) else 1)
