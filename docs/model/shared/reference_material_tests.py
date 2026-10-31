"""
Reference tests for every code file under docs/model/*/material/.
Run from the repo root:   python docs/model/shared/reference_material_tests.py --yunet model/weights/pretrained/face_detection_yunet_2023mar.onnx
Prints PASS/FAIL per check and exits non-zero on any failure. CPU is enough (about 2 minutes).
Needs: torch, torchvision, numpy, opencv-python, scikit-learn, scikit-image, matplotlib, pandas, pyyaml, pillow.
"""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import torch

D = Path(__file__).resolve().parents[1]
for sub in ["phase_2_gan_sketch/material", "phase_3_gan_cctv/material", "phase_4_fusion_export/material", "phase_1_data/material"]:
    sys.path.insert(0, str(D / sub))
ap = argparse.ArgumentParser()
ap.add_argument("--yunet", default="model/weights/pretrained/face_detection_yunet_2023mar.onnx")
ARGS = ap.parse_args()

import nets, diffaug, losses, metrics, train_utils, plots, fusion, calibrate, align

torch.manual_seed(0)
results = {}

def check(name, cond, info=""):
    results[name] = bool(cond)
    print(("PASS " if cond else "FAIL ") + name, info)

# nets
g = nets.UNetAttn(in_ch=1, out_ch=3)
x = torch.randn(2, 1, 256, 256)
y = g(x)
check("unet_shape", y.shape == (2, 3, 256, 256), f"params={nets.count_params(g)/1e6:.1f}M attn_idx={g.attn_index}")
check("unet_attn_present", g.attn is not None)
d = nets.PatchDiscriminator(in_ch=4)
out = d(x, y)
check("patchgan_shape", out.shape == (2, 1, 30, 30), str(tuple(out.shape)) + f" params={nets.count_params(d)/1e6:.1f}M")
dn = nets.DeoccNet()
o, ml = dn(torch.randn(2, 3, 256, 256))
check("deocc_shapes", o.shape == (2, 3, 256, 256) and ml.shape == (2, 1, 256, 256), f"params={nets.count_params(dn)/1e6:.1f}M")
(o.mean() + ml.mean()).backward()
check("deocc_backward", all(p.grad is not None for p in dn.parameters() if p.requires_grad))

# diffaug consistency
img = torch.rand(4, 3, 64, 64) * 2 - 1
cond = img[:, :1].clone()
c2, i2 = diffaug.diff_augment_pair(cond, img, policy="translation,cutout")
check("diffaug_geom_consistent", torch.allclose(c2, i2[:, :1]))
c3, i3 = diffaug.diff_augment_pair(cond, img)
check("diffaug_shapes", c3.shape == cond.shape and i3.shape == img.shape)

# losses
vgg = losses.VGGPerceptual(weights=None)
lv = vgg(torch.rand(1, 3, 64, 64) * 2 - 1, torch.rand(1, 3, 64, 64) * 2 - 1)
check("vgg_runs", torch.isfinite(lv))
bank = torch.nn.functional.normalize(torch.randn(10, 512), dim=1)
emb = torch.nn.functional.normalize(bank[[1, 2]] + 0.01 * torch.randn(2, 512), dim=1)
check("infonce_low_for_match", losses.info_nce_bank(emb, torch.tensor([1, 2]), bank) < 0.5)
check("ramp", losses.ramp(10, 0, 20, 5) == 2.5 and losses.ramp(30, 0, 20, 5) == 5)
lg = torch.randn(2, 1, 32, 32); tg = (torch.rand(2, 1, 32, 32) > 0.5).float()
check("bce_dice", torch.isfinite(losses.bce_dice_loss(lg, tg)))
w = torch.ones(1, 1, 8, 8); p_ = torch.zeros(1, 3, 8, 8); t_ = torch.ones(1, 3, 8, 8)
check("weighted_l1", abs(losses.weighted_l1(p_, t_, w).item() - 1.0) < 1e-6)

# metrics
rng = np.random.default_rng(0)
G = metrics.l2norm(rng.normal(size=(50, 512)))
gids = np.arange(50)
Q = metrics.l2norm(G[:20] + 0.6 * rng.normal(size=(20, 512)) / np.sqrt(512) * 10)
r = metrics.retrieval_metrics(Q, gids[:20], G, gids)
sims = Q @ G.T
manual_r1 = float((sims.argmax(1) == np.arange(20)).mean())
check("rank1_matches_manual", abs(r["rank1"] - manual_r1) < 1e-9, f"rank1={r['rank1']:.2f} rank3={r['rank3']:.2f} mrr={r['mrr']:.2f}")
check("cmc_monotonic", all(np.diff(r["cmc"]) >= 0) and len(r["cmc"]) == 20)
s, l = metrics.verification_pairs(Q, gids[:20], G, gids)
v = metrics.verification_metrics(s, l)
check("verification_keys", all(k in v for k in ["auc", "ap", "eer", "f1", "precision", "recall", "accuracy", "tar@far0.01"]),
      f"auc={v['auc']:.3f} f1={v['f1']:.3f} thr={v['threshold']:.3f}")
check("far_threshold", (s[l == 0] >= v["threshold"]).mean() <= 0.0101)
pm = np.zeros((4, 4)); pm[:2] = 1; tm = np.zeros((4, 4)); tm[1:3] = 1
sm = metrics.seg_metrics(pm, tm)
check("seg_metrics", abs(sm["iou"] - 4 / 12) < 1e-9 and abs(sm["dice"] - 0.5) < 1e-9)
a = torch.rand(2, 3, 64, 64) * 2 - 1
check("ssim_identity", torch.allclose(metrics.ssim(a, a), torch.ones(2), atol=1e-4))
check("psnr_finite", torch.isfinite(metrics.psnr(a, a * 0.9)).all())
check("by_group", metrics.by_group([1, 0, 1, 1], ["a", "a", "b", "b"]) == {"a": 0.5, "b": 1.0})

# train utils + plots on a synthetic run
tmp = Path(tempfile.mkdtemp())
run = train_utils.RunDir(tmp, "M2", "smoke", {"lr": 2e-4})
log = train_utils.MetricLogger(run.root, use_tensorboard=False)
mon = train_utils.AnomalyMonitor(run.root)
for step in range(1, 201):
    log.log_step(step, g_total=3 / np.sqrt(step), g_adv=0.5, g_l1=1 / np.sqrt(step), d_total=0.3,
                 d_real_mean=0.7, d_fake_mean=0.3, grad_norm_g=1.0, grad_norm_d=0.5)
for ep in range(1, 9):
    val_r1 = min(0.2 + ep * 0.04, 0.5)
    m = dict(lr_g=2e-4, train_rank1=min(0.3 + ep * 0.1, 1.0), val_rank1=val_r1, val_rank3=val_r1 + 0.1,
             val_id_cos=0.3 + ep * 0.03, val_ssim=0.5, val_psnr=18, val_auc=0.9, val_f1=0.6, d_real_mean=0.7, d_fake_mean=0.3)
    log.log_epoch(ep, **m)
    mon.check(ep, m)
    log.save_eval(ep, {"retrieval": r, "verification": v, "per_cell_rank1": {"none/clean": 0.9, "mask/degraded": 0.4},
                       "scores": {"genuine": s[l == 1].tolist(), "impostor": s[l == 0][:500].tolist(), "threshold": v["threshold"]}})
    tiles = [[(np.random.rand(64, 64, 3) * 255).astype(np.uint8) for _ in range(3)] for _ in range(2)]
    plots.sample_grid(tiles, run.path("samples", f"epoch_{ep:04d}.png"), labels=["input", "output", "target"])
made = plots.render_run(run.root)
names = {Path(p).name for p in made}
need = {"loss_generator.png", "loss_discriminator.png", "d_outputs.png", "rank_train_vs_val.png", "roc_latest.png",
        "pr_latest.png", "cmc_latest.png", "per_cell_rank1.png", "score_hist_latest.png", "progress.gif", "verification.png"}
check("render_run_outputs", need <= names, f"{len(made)} files, missing={need - names}")
check("anomaly_overfit_flagged", "A5" in (run.root / "anomalies.md").read_text())
train_utils.append_registry(tmp / "RUNS.md", {"run_id": run.run_id, "phase": "M2", "best_epoch": 7, "val_rank1": 0.76, "val_rank3": 0.86})
check("registry", "M2" in (tmp / "RUNS.md").read_text())
ema = train_utils.EMA(g, 0.9); ema.update(g)
check("ema", True)
es = train_utils.EarlyStopping(patience=2)
seq = [es.step(v_) for v_ in [0.1, 0.2, 0.19, 0.18]]
check("early_stop", seq[-1] == (False, True))
plots.plot_embedding_2d(np.vstack([G[:10], Q[:10]]), list(range(10)) * 2, ["gallery"] * 10 + ["sketch"] * 10, tmp / "tsne.png")
check("tsne_plot", (tmp / "tsne.png").exists())

# fusion + calibration
gf = fusion.GateFusion()
es_ = torch.nn.functional.normalize(torch.randn(4, 512), dim=1); ec_ = torch.nn.functional.normalize(torch.randn(4, 512), dim=1)
qs, qc = torch.rand(4, 4), torch.rand(4, 4)
gf.eval()
fz, gate = gf(es_, ec_, qs, qc, s_present=torch.tensor([1, 1, 0, 1]).bool(), c_present=torch.tensor([1, 0, 1, 1]).bool())
check("gate_missing_cctv_uses_sketch", torch.allclose(fz[1], es_[1], atol=1e-5))
check("gate_missing_sketch_uses_cctv", torch.allclose(fz[2], ec_[2], atol=1e-5))
check("gate_params", sum(p.numel() for p in gf.parameters()) < 600_000, str(sum(p.numel() for p in gf.parameters())))
gf.train(); fz2, _ = gf(es_, ec_, qs, qc); fusion.gate_info_nce(fz2, torch.tensor([0, 1, 2, 3]), es_).backward()
check("gate_trains", gf.mlp[0].weight.grad is not None)
check("rocchio_unit", abs(np.linalg.norm(fusion.rocchio(G[0], [G[1]], [G[2]])) - 1) < 1e-5)
fq, aq = fusion.fuse_quality(G[0], G[1], [1, 1, 1, 1], [0, 0, 0, 0])
check("quality_prefers_better", aq > 0.9)
noisy = metrics.l2norm(G[:20] + 2.5 * rng.normal(size=(20, 512)) / np.sqrt(512) * 10) @ G.T
T, nll = calibrate.fit_temperature(noisy, np.arange(20))
ece = calibrate.expected_calibration_error(noisy, np.arange(20), T)
T0, _ = calibrate.fit_temperature(sims, np.arange(20))
check("temperature_bounded", 0.01 <= T0 <= 1.0, f"perfect-val T={T0:.4f}")
check("temperature_fit", 0.01 <= T <= 1.0, f"T={T:.4f} nll={nll:.3f} ece={ece:.3f}")

# alignment on stand-in faces
import cv2
from skimage import data as skdata
photos_dir = tmp / "photos"; photos_dir.mkdir()
astro = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR)
for i, (dx, dy, sc_) in enumerate([(0, 0, 1.0), (6, -4, 1.05), (-5, 3, 0.95), (3, 5, 1.1), (-4, -6, 0.9), (0, 2, 1.0), (2, -2, 1.02), (-3, 0, 0.98)]):
    cx, cy = 222 + dx, 112 + dy; w_, h_ = int(120 * sc_), int(150 * sc_)
    cv2.imwrite(str(photos_dir / f"f-{i + 1:03d}-01.jpg"), cv2.resize(astro[cy - h_ // 2:cy + h_ // 2, cx - w_ // 2:cx + w_ // 2], (200, 250)))
det = align.YuNet(ARGS.yunet)
pts_all, imgs = [], []
for pth in sorted(photos_dir.glob("*.jpg")):
    sq, _ = align.to_square(cv2.imread(str(pth)))
    pts, sc = det.points(sq)
    pts_all.append(pts); imgs.append(sq)
tpl = align.canonical_template(pts_all)
Ms = [align.similarity(p, tpl) for p in pts_all]
resid = np.mean([np.abs(align.transform_points(p, M) - tpl).mean() for p, M in zip(pts_all, Ms)])
check("align_residual_px", resid < 3.0, f"{resid:.2f}px")
data = align.save_template(tmp / "tpl.json", tpl)
A = np.array(data["arcface_112_matrix"], np.float32)
err = np.abs(align.transform_points(tpl, A) - align.ARCFACE_112).mean()
check("arcface_matrix", err < 3.0, f"mean err {err:.2f}px in 112 crop")
x0, y0, x1, y1 = data["facenet_box"]
check("facenet_box", 0 <= x0 < x1 <= 256 and 0 <= y0 < y1 <= 256, str(data["facenet_box"]))
aligned = align.warp(imgs[0], Ms[0])
check("warp_shape", aligned.shape == (256, 256, 3))

# make_cctv H_total inverse maps CCTV target back onto the canonical photo
import csv
cctv_out = tmp / "cctv"
subprocess.run([sys.executable, str(D / "phase_1_data/material/make_cctv.py"), "--photos", str(photos_dir), "--out", str(cctv_out),
                "--workers", "2", "--models-dir", str(Path(ARGS.yunet).parent)], check=True, capture_output=True)
man = cctv_out / "cctv_manifest.csv"
rows_ = list(csv.DictReader(open(man)))
check("cctv_balanced", len({(r["identity"], r["cell"]) for r in rows_}) == 8 * 8, f"{len(rows_)} images")
row = next(csv.DictReader(open(man)))
H = np.array(json.loads(row["params"])["H_total"])
tgt = cv2.imread(str(man.parent / row["target"]))
src = cv2.imread(row["source"])
src_sq, _ = align.to_square(src)
back = cv2.warpPerspective(tgt, np.linalg.inv(H), (256, 256))
diff = np.abs(back[64:192, 64:192].astype(float) - src_sq[64:192, 64:192].astype(float)).mean()
check("cctv_H_total_inverse", diff < 12, f"mean abs diff {diff:.1f}")

import collections
from samplers import CellBalancedSampler
cells_ = [f"{o}/{q}" for i in range(76) for o in ["none", "mask", "glasses", "both"] for q in ["clean", "degraded"] for k in range(2)]
ids_ = [i for i in range(76) for _ in range(16)]
smp = CellBalancedSampler(cells_, ids_, 8)
check("sampler_all_cells_each_batch", all(len(set(cells_[i] for i in b)) == 8 for b in smp))
smp.set_cell_weights({"both/degraded": 1.5})
cc_ = collections.Counter(cells_[i] for b in smp for i in b)
check("sampler_boost", cc_["both/degraded"] > 1.3 * cc_["none/clean"])

# short GAN optimisation sanity: L1 must drop on 2 fixed pairs
torch.manual_seed(0)
G2 = nets.UNetAttn(in_ch=1, out_ch=3, nf=16, depth=6, size=64, attn_res=16); nets.init_weights(G2)
D2 = nets.PatchDiscriminator(in_ch=4, nf=16)
og = torch.optim.Adam(G2.parameters(), 2e-4, betas=(0.5, 0.999)); od = torch.optim.Adam(D2.parameters(), 2e-4, betas=(0.5, 0.999))
yy, xx = torch.meshgrid(torch.linspace(-1, 1, 64), torch.linspace(-1, 1, 64), indexing='ij')
sk = torch.stack([torch.sign(xx * yy), torch.sign(xx + yy)]).unsqueeze(1).float()
ph = torch.stack([torch.stack([xx, yy, xx * yy]), torch.stack([yy, -xx, xx ** 2 - yy ** 2])]).float()
l1s = []
for it in range(200):
    fake = G2(sk)
    cr, ir = diffaug.diff_augment_pair(sk, ph); cf, if_ = diffaug.diff_augment_pair(sk, fake.detach())
    ld = losses.lsgan_d_loss(D2(cr, ir), D2(cf, if_)); od.zero_grad(); ld.backward(); od.step()
    cf, if_ = diffaug.diff_augment_pair(sk, fake)
    l1 = torch.nn.functional.l1_loss(fake, ph)
    lg_ = losses.lsgan_g_loss(D2(cf, if_)) + 100 * l1; og.zero_grad(); lg_.backward(); og.step()
    l1s.append(l1.item())
check("gan_l1_decreases", np.mean(l1s[-10:]) < 0.6 * np.mean(l1s[:10]), f"{np.mean(l1s[:10]):.3f} -> {np.mean(l1s[-10:]):.3f}")

print(f"\n{sum(results.values())}/{len(results)} passed")
sys.exit(0 if all(results.values()) else 1)
