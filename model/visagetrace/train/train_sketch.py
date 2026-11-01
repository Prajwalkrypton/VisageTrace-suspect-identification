"""
GAN 1.0 trainer: sketch -> photo.

Builds SketchPhotoDataset, UNetAttn, PatchDiscriminator, losses, eval probes, gallery, then
loops train_one_epoch / evaluate (from loop.py) with tqdm, checkpointing and early stopping.

Entry point: train_sketch(cfg, stage, name, ...) called by scripts/20_train_sketch.py.
"""

import csv
import json
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from visagetrace import paths
from visagetrace.data.datasets import SketchPhotoDataset
from visagetrace.eval.plots import render_run, sample_grid
from visagetrace.losses.core import VGGPerceptual
from visagetrace.nets.patchgan import PatchDiscriminator
from visagetrace.nets.unet_attn import UNetAttn, count_params, init_weights
from visagetrace.recog.arcface import ArcFaceONNX
from visagetrace.recog.facenet import FaceNetEmbedder
from visagetrace.train.common import (
    AnomalyMonitor,
    EMA,
    EarlyStopping,
    MetricLogger,
    RunDir,
    append_registry,
    seed_everything,
    vram_stats,
)
from visagetrace.train.loop import LossCfg, evaluate, to_uint8_bgr, train_one_epoch


# ---------------------------------------------------------------- helpers

class _TqdmEpoch:
    """Wraps a DataLoader with tqdm; patches MetricLogger.log_step to update postfix live."""

    def __init__(self, loader: DataLoader, logger: MetricLogger, epoch: int, total: int):
        from tqdm import tqdm
        self._loader = loader
        self._logger = logger
        self._bar = tqdm(loader, desc=f"Ep {epoch:03d}/{total}", leave=True,
                         dynamic_ncols=True, unit="it")
        self._orig_log = logger.log_step

        def _patched(step: int, **values):
            self._orig_log(step, **values)
            self._bar.set_postfix(
                g_l1=f"{values.get('g_l1', 0.0):.4f}",
                d=f"{values.get('d_total', 0.0):.4f}",
                refresh=False,
            )

        logger.log_step = _patched

    def __iter__(self):
        return iter(self._bar)

    def __len__(self) -> int:
        return len(self._loader)

    def close(self):
        self._bar.close()
        self._logger.log_step = self._orig_log  # restore so next epoch patches cleanly


def _load_pairs_df(pairs_csv: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with open(pairs_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            rows[row["key"]] = row
    return rows


def _build_gallery(arcface: ArcFaceONNX, keys: list[str], pairs_df: dict) -> tuple:
    """ArcFace flip-TTA embeddings of the listed keys' aligned photos."""
    imgs_bgr = [cv2.imread(str(pairs_df[k]["photo_aligned"])) for k in keys]
    emb, _ = arcface.embed_canonical(imgs_bgr, flip_tta=True)
    return emb, keys   # (N, 512) float32, list[str]


def _build_facenet_bank(
    facenet: FaceNetEmbedder, train_keys: list[str], pairs_df: dict, device: torch.device
) -> torch.Tensor:
    """FaceNet embeddings of all train photos, in sorted key order (frozen bank)."""
    tensors = []
    for k in sorted(train_keys):
        img_bgr = cv2.imread(str(pairs_df[k]["photo_aligned"]))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 127.5 - 1.0
        tensors.append(t)
    batch = torch.stack(tensors).to(device)
    with torch.no_grad():
        bank = facenet(batch)
    return bank.detach()


def _build_probes(ds: SketchPhotoDataset) -> list[dict]:
    return [ds[i] for i in range(len(ds))]


def _save_ckpt(path: Path, epoch: int, step: int, G, D, ema, opt_g, opt_d, scaler, sched_g, sched_d):
    torch.save({
        "epoch": epoch, "step": step,
        "G": G.state_dict(), "D": D.state_dict(), "G_ema": ema.shadow.state_dict(),
        "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
        "scaler": scaler.state_dict(),
        "sched_g": sched_g.state_dict(), "sched_d": sched_d.state_dict(),
    }, path)


def _save_sample_grid(
    g_ema: torch.nn.Module, probes: list[dict], device: torch.device, path: Path
):
    """6-probe grid: sketch | generated | target, saved as RGB PNG."""
    g_ema.eval()
    with torch.no_grad():
        conds = torch.stack([p["cond"] for p in probes]).to(device)
        fakes = g_ema(conds)
        if isinstance(fakes, tuple):
            fakes = fakes[0]
        fakes_bgr = to_uint8_bgr(fakes.float())
    rows = []
    for i, p in enumerate(probes):
        sk = ((p["cond"] + 1.0) * 127.5).clamp(0, 255).byte().squeeze(0).cpu().numpy()
        sk_rgb = np.stack([sk, sk, sk], axis=-1)
        fake_rgb = fakes_bgr[i][:, :, ::-1].copy()
        gt_bgr = to_uint8_bgr(p["target"].unsqueeze(0).float())[0]
        gt_rgb = gt_bgr[:, :, ::-1].copy()
        rows.append([sk_rgb, fake_rgb, gt_rgb])
    sample_grid(rows, path, labels=["sketch", "generated", "target"])


def _copy_key_plots(run_root: Path):
    """Mirror selected plots into reports/gan_sketch/ for quick inspection."""
    dst = paths.REPORTS / "gan_sketch"
    dst.mkdir(parents=True, exist_ok=True)
    for fname in (
        "loss_generator.png", "rank_train_vs_val.png", "identity_cosine.png",
        "roc_latest.png", "cmc_latest.png", "score_hist_latest.png", "progress.gif",
    ):
        src = run_root / "plots" / fname
        if src.exists():
            shutil.copy2(src, dst / fname)


# ---------------------------------------------------------------- main entry point

def train_sketch(
    cfg: dict[str, Any],
    stage: str = "finetune",
    name: str = "run",
    max_epochs: int | None = None,
    limit_ids: int | None = None,
    resume_ckpt: str | None = None,
    eval_on_g: bool = False,
) -> str:
    """
    Train GAN 1.0.  Returns the path to the run directory.

    cfg           parsed gan_sketch.yaml (or overridden copy thereof)
    stage         "pretrain" | "finetune"
    name          tag appended to the run directory timestamp
    max_epochs    override cfg[stage]["max_epochs"]
    limit_ids     use only the first N sorted train identities (for smoke / overfit runs)
    resume_ckpt   path to last.pth to resume from
    """
    sc = cfg[stage]
    lc = cfg["loss"]
    mc = cfg["model"]
    ec = cfg["eval"]

    n_epochs = max_epochs if max_epochs is not None else sc["max_epochs"]
    batch_size = sc["batch_size"]
    lr = sc["lr"]
    lr_decay_start = sc["lr_decay_start"]

    # ---- seed + run bookkeeping
    seed_everything(cfg.get("seed", 42))
    run_dir = RunDir(paths.RUNS, "M2", name, cfg)
    logger = MetricLogger(run_dir.root)
    anomaly = AnomalyMonitor(run_dir.root)

    # ---- device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- dataset + splits
    splits_file = paths.SPLITS / "splits.json"
    pairs_file = paths.PROCESSED / "pairs.csv"

    with open(splits_file) as fh:
        splits = json.load(fh)
    train_keys_all = sorted(splits["train"])
    val_keys = sorted(splits["val"])

    train_keys_used = train_keys_all[:limit_ids] if limit_ids is not None else train_keys_all
    train_probe_n = min(12, len(train_keys_used))

    train_ds = SketchPhotoDataset(pairs_file, splits_file, split="train",
                                   augment=cfg["data"].get("augment", True),
                                   limit_ids=limit_ids)
    num_workers = cfg["data"].get("num_workers", 0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=(device.type == "cuda"),
                              drop_last=True)

    # ---- probe sets (no augment; built once)
    val_ds = SketchPhotoDataset(pairs_file, splits_file, split="val", augment=False)
    val_probes = _build_probes(val_ds)

    train_probe_ds = SketchPhotoDataset(pairs_file, splits_file, split="train",
                                        augment=False, limit_ids=train_probe_n)
    train_probes = _build_probes(train_probe_ds)

    # ---- sentinels: safe defaults in case KeyboardInterrupt fires during setup
    params_G = 0
    params_D = 0
    stopped_by_user = False
    epoch_times: list[float] = []
    epoch = -1   # updated when loop executes
    best: dict[str, Any] = {"epoch": -1, "val_rank1": 0.0, "val_rank3": 0.0,
                             "val_id_cos": 0.0, "val_auc": 0.0, "score": 0.0}

    try:
        # ---- ArcFace + gallery
        template = json.loads((paths.PROCESSED / "canonical_template.json").read_text())
        arcface = ArcFaceONNX(paths.ARCFACE, arcface_matrix=template["arcface_112_matrix"])
        pairs_df = _load_pairs_df(pairs_file)

        gallery_keys = train_keys_all + val_keys
        gallery_emb, gallery_ids = _build_gallery(arcface, gallery_keys, pairs_df)
        embed_fn = lambda imgs: arcface.embed_canonical(imgs, flip_tta=True)

        # ---- models
        G = UNetAttn(1, 3, mc["nf"], mc["depth"], mc["attn_res"],
                     dropout=mc["dropout"], gated=mc.get("gated", False)).to(device)
        init_weights(G)
        D = PatchDiscriminator(in_ch=4, nf=mc.get("d_nf", 64)).to(device)
        init_weights(D)

        if stage == "finetune" and sc.get("init_from"):
            ckpt = torch.load(sc["init_from"], map_location="cpu", weights_only=False)
            G.load_state_dict(ckpt["G_ema"])
            print(f"[train_sketch] loaded pretrain EMA from {sc['init_from']}")

        ema = EMA(G, decay=0.999)

        # ---- optimisers + LR schedule (linear decay to 0 from lr_decay_start)
        opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
        opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))

        def _lr_lambda(epoch: int) -> float:
            if epoch < lr_decay_start:
                return 1.0
            denom = max(1, n_epochs - lr_decay_start)
            return max(0.0, 1.0 - (epoch - lr_decay_start) / denom)

        sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, _lr_lambda)
        sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, _lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        # ---- frozen loss networks
        vgg = VGGPerceptual().to(device).eval()
        facenet = FaceNetEmbedder(template["facenet_box"], device=str(device))
        bank = _build_facenet_bank(facenet, train_keys_all, pairs_df, device)

        import lpips as lpips_lib
        lpips_fn = lpips_lib.LPIPS(net="alex").eval().to(device)
        for p in lpips_fn.parameters():
            p.requires_grad_(False)

        # ---- loss config dataclass
        loss_cfg = LossCfg(
            w_adv=lc["w_adv"], w_l1=lc["w_l1"], l1_mask_weight=lc.get("l1_mask_weight", 1.0),
            w_vgg=lc["w_vgg"], w_id_max=lc["w_id_max"],
            id_ramp_start=lc["id_ramp_start"], id_ramp_end=lc["id_ramp_end"],
            w_nce=lc["w_nce"], nce_tau=lc["nce_tau"], nce_start_epoch=lc["nce_start_epoch"],
            w_mask=lc.get("w_mask", 0.0),
            diffaug_policy=lc["diffaug_policy"], diffaug_p=lc["diffaug_p"],
            grad_clip=lc["grad_clip"],
        )

        # ---- resume
        start_epoch = 0
        global_step = 0
        if resume_ckpt:
            state = torch.load(resume_ckpt, map_location=device, weights_only=False)
            G.load_state_dict(state["G"])
            D.load_state_dict(state["D"])
            ema.shadow.load_state_dict(state["G_ema"])
            opt_g.load_state_dict(state["opt_g"])
            opt_d.load_state_dict(state["opt_d"])
            scaler.load_state_dict(state["scaler"])
            sched_g.load_state_dict(state["sched_g"])
            sched_d.load_state_dict(state["sched_d"])
            start_epoch = state["epoch"] + 1
            global_step = state["step"]
            print(f"[train_sketch] resumed from epoch {state['epoch']} (step {global_step})")

        # ---- early stopping + best tracker
        early_stop = EarlyStopping(patience=ec["early_stop_patience"], mode="max")
        fixed_probes = val_probes[:6]

        params_G = count_params(G)
        params_D = count_params(D)
        print(
            f"[{run_dir.run_id}]  G={params_G / 1e6:.1f}M  D={params_D / 1e6:.1f}M  "
            f"stage={stage}  epochs={n_epochs}  batch={batch_size}  "
            f"train_ids={len(train_keys_used)}  device={device}"
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        epoch = start_epoch - 1   # safe default if loop body never executes

        for epoch in range(start_epoch, n_epochs):
            # Allow clean remote stops: create run_dir/STOP to trigger graceful exit.
            stop_file = run_dir.root / "STOP"
            if stop_file.exists():
                stop_file.unlink()
                stopped_by_user = True
                print(f"\n[train_sketch] STOP file found at epoch {epoch}, stopping cleanly.")
                break

            t0 = time.time()

            tqdm_epoch = _TqdmEpoch(train_loader, logger, epoch, n_epochs)
            try:
                global_step = train_one_epoch(
                    epoch, G, D, tqdm_epoch, opt_g, opt_d, scaler, ema, loss_cfg,
                    logger, global_step, device,
                    vgg=vgg, embedder=facenet, bank=bank,
                    log_every=sc.get("log_every", 10),
                )
            finally:
                tqdm_epoch.close()

            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "Detected call of")
                sched_g.step()
                sched_d.step()
            epoch_times.append(time.time() - t0)

            do_eval = ((epoch + 1) % ec["every_epochs"] == 0) or (epoch == n_epochs - 1)
            if not do_eval:
                continue

            # ---- evaluation
            eval_model = G if eval_on_g else ema.shadow
            eval_model.eval()
            val_flat, val_payload, _ = evaluate(
                eval_model, val_probes, embed_fn, gallery_emb, gallery_ids,
                device, batch_size=ec.get("embed_batch", 16), lpips_fn=lpips_fn,
            )
            tr_flat, _, _ = evaluate(
                eval_model, train_probes, embed_fn, gallery_emb, gallery_ids,
                device, batch_size=ec.get("embed_batch", 16), lpips_fn=None,
            )

            vs = vram_stats()
            logger.log_epoch(
                epoch,
                val_rank1=val_flat["rank1"], val_rank3=val_flat.get("rank3"),
                val_rank5=val_flat.get("rank5"), val_mrr=val_flat.get("mrr"),
                val_id_cos=val_flat["id_cos"], val_ssim=val_flat["ssim"],
                val_psnr=val_flat.get("psnr"), val_lpips=val_flat.get("lpips"),
                val_auc=val_flat["auc"], val_ap=val_flat.get("ap"),
                val_f1=val_flat.get("f1"), val_precision=val_flat.get("precision"),
                val_recall=val_flat.get("recall"), val_accuracy=val_flat.get("accuracy"),
                train_rank1=tr_flat["rank1"], train_id_cos=tr_flat["id_cos"],
                lr_g=opt_g.param_groups[0]["lr"],
                lr_d=opt_d.param_groups[0]["lr"],
                vram_peak_gb=vs["vram_peak_gb"],
            )
            logger.save_eval(epoch, val_payload)

            # anomaly check (prints newly triggered anomalies)
            anom = anomaly.check(epoch, {**val_flat, "train_rank1": tr_flat["rank1"]})
            for code, msg, _ in anom:
                print(f"  [ANOMALY {code}] {msg}")

            # sample grid: sketch | generated | target for 6 fixed val probes
            _save_sample_grid(eval_model, fixed_probes, device,
                              run_dir.path("samples", f"epoch_{epoch:04d}.png"))

            render_run(run_dir.root)

            # checkpoints
            _save_ckpt(run_dir.path("checkpoints", "last.pth"),
                       epoch, global_step, G, D, ema, opt_g, opt_d, scaler, sched_g, sched_d)

            score = val_flat["rank1"] + 0.001 * val_flat["id_cos"]
            is_best, should_stop = early_stop.step(score)
            if is_best:
                best.update(epoch=epoch, val_rank1=val_flat["rank1"],
                            val_rank3=val_flat.get("rank3", 0.0),
                            val_id_cos=val_flat["id_cos"], val_auc=val_flat["auc"],
                            score=score)
                _save_ckpt(run_dir.path("checkpoints", "best_ema.pth"),
                           epoch, global_step, G, D, ema, opt_g, opt_d, scaler, sched_g, sched_d)

            # one-line eval console summary
            lpips_str = f"{val_flat['lpips']:.3f}" if val_flat.get("lpips") is not None else "n/a"
            print(
                f"[eval epoch {epoch:03d}] "
                f"rank1={val_flat['rank1']:.3f}  rank3={val_flat.get('rank3', 0):.3f}  "
                f"AUC={val_flat['auc']:.3f}  id_cos={val_flat['id_cos']:.3f}  "
                f"SSIM={val_flat['ssim']:.3f}  LPIPS={lpips_str}  "
                f"best={best['val_rank1']:.3f}"
            )

            if should_stop:
                print(f"[train_sketch] early stop at epoch {epoch} "
                      f"(patience={ec['early_stop_patience']} evals)")
                break

    except KeyboardInterrupt:
        stopped_by_user = True
        print("\n[train_sketch] interrupted by user.")

    # ---- finalise
    vram_peak = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
    avg_sec = float(np.mean(epoch_times)) if epoch_times else 0.0

    summary = {
        "run_id": run_dir.run_id,
        "stage": stage,
        "best_epoch": best["epoch"],
        "val_rank1": best["val_rank1"],
        "val_rank3": best["val_rank3"],
        "val_id_cos": best["val_id_cos"],
        "val_auc": best["val_auc"],
        "selection_score": best["score"],
        "total_epochs": epoch + 1,
        "stopped_by_user": stopped_by_user,
        "vram_peak_gb": round(vram_peak, 3),
        "params_G": params_G,
        "params_D": params_D,
        "seconds_per_epoch": round(avg_sec, 2),
    }
    (run_dir.root / "summary.json").write_text(json.dumps(summary, indent=2))

    append_registry(paths.RUNS / "RUNS.md", {
        "run_id": run_dir.run_id, "phase": "M2",
        "best_epoch": best["epoch"], "val_rank1": best["val_rank1"],
        "val_rank3": best.get("val_rank3", 0.0),
        "val_auc": best.get("val_auc", 0.0),
        "notes": f"stage={stage} ids={len(train_keys_used)}",
    })

    render_run(run_dir.root)
    _copy_key_plots(run_dir.root)

    print(f"[train_sketch] done -> {run_dir.root}")
    return str(run_dir.root)
