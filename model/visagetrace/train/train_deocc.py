"""
GAN 2.0 trainer: GFPGAN-restored CCTV -> clean face + occlusion mask.

Same structure as train_sketch.py (shared helpers live in train/common.py and train/loop.py).
Differences specific to GAN 2.0:
  - DeoccNet (mask U-Net + gated U-Net), PatchDiscriminator(in_ch=6)
  - CellBalancedSampler keeps every batch of 8 balanced across the 8 CCTV cells
  - honest evaluation: 12 val people x 8 cells through the detected-landmark inference path;
    probes with detected=False are counted as wrong at every rank
  - 5-column sample grid: CCTV input | GFPGAN | predicted mask | GAN 2.0 | target
  - weak-cell boost and hard-identity weighting as a training feedback loop, logged to anomalies.md

Entry point: train_deocc(cfg, name, ...) called by scripts/30_train_deocc.py.
"""

import json
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from visagetrace import paths
from visagetrace.data.datasets import DeoccDataset
from visagetrace.data.samplers import CellBalancedSampler
from visagetrace.eval.plots import render_run, sample_grid
from visagetrace.losses.core import VGGPerceptual
from visagetrace.nets.deocc import DeoccNet
from visagetrace.nets.patchgan import PatchDiscriminator
from visagetrace.nets.unet_attn import count_params, init_weights
from visagetrace.recog.arcface import ArcFaceONNX
from visagetrace.recog.facenet import FaceNetEmbedder
from visagetrace.train.common import (
    AnomalyMonitor,
    EMA,
    EarlyStopping,
    MetricLogger,
    RunDir,
    TqdmEpoch,
    append_registry,
    build_facenet_bank,
    build_gallery,
    load_pairs_df,
    save_gan_ckpt,
    seed_everything,
    vram_stats,
)
from visagetrace.train.loop import LossCfg, evaluate, to_uint8_bgr, train_one_epoch

CELLS = ["none/clean", "none/degraded", "mask/clean", "mask/degraded",
         "glasses/clean", "glasses/degraded", "both/clean", "both/degraded"]


# ---------------------------------------------------------------- honest retrieval with misses

def honest_rank_metrics(true_ranks, detected, gallery_size: int, cells=None) -> dict:
    """
    Recompute identification metrics over ALL probes, counting undetected probes as misses.

    true_ranks   1-based rank of the true identity for every probe (value ignored where miss)
    detected     bool per probe; a miss (False) is wrong at every rank
    gallery_size number of gallery identities (miss rank = gallery_size + 1)
    cells        optional cell label per probe -> adds per_cell_rank1

    Returns rank1/rank3/rank5/mrr/cmc (+ per_cell_rank1).
    """
    miss_rank = gallery_size + 1
    r = np.array([float(tr) if d else float(miss_rank) for tr, d in zip(true_ranks, detected)],
                 dtype=float)
    out = {
        "rank1": float((r <= 1).mean()),
        "rank3": float((r <= 3).mean()),
        "rank5": float((r <= 5).mean()),
        "mrr": float(np.where(r <= gallery_size, 1.0 / r, 0.0).mean()),
    }
    max_rank = min(20, gallery_size)
    out["cmc"] = [float((r <= k).mean()) for k in range(1, max_rank + 1)]
    out["true_rank_per_query"] = r.astype(int).tolist()
    if cells is not None:
        ca = np.array(cells)
        out["per_cell_rank1"] = {c: float((r[ca == c] == 1).mean()) for c in np.unique(ca)}
    return out


def evaluate_deocc(G, all_probes, embed_fn, gallery_emb, gallery_ids, device,
                   batch_size=16, lpips_fn=None, threshold=None):
    """
    Honest GAN 2.0 evaluation over all probes.

    Detected probes go through loop.evaluate() (image quality, verification, mask metrics).
    Undetected probes are injected as misses before the identification numbers are recomputed.
    Returns (flat metrics dict, payload dict for eval/epoch_XXXX.json).
    """
    detected = [p for p in all_probes if p.get("detected", True)]
    all_cells = [p["cell"] for p in all_probes]
    gallery_size = len(gallery_ids)

    if detected:
        det_cells = [p["cell"] for p in detected]
        flat, payload, _ = evaluate(
            G, detected, embed_fn, gallery_emb, gallery_ids, device,
            batch_size=batch_size, cells=det_cells, lpips_fn=lpips_fn, threshold=threshold,
        )
        det_true_ranks = payload["retrieval"]["true_rank_per_query"]
    else:
        flat = {"id_cos": 0.0, "ssim": 0.0, "psnr": 0.0, "lpips": None,
                "auc": 0.0, "ap": 0.0, "eer": 0.0, "f1": 0.0, "precision": 0.0,
                "recall": 0.0, "accuracy": 0.0, "emb_norm": 0.0}
        payload = {"retrieval": {}, "verification": {}, "scores": {}}
        det_true_ranks = []

    # splice detected ranks back onto the full probe list (detected preserves order)
    rank_iter = iter(det_true_ranks)
    full_true_ranks, full_detected = [], []
    for p in all_probes:
        is_det = bool(p.get("detected", True)) and len(det_true_ranks) > 0
        full_detected.append(is_det)
        full_true_ranks.append(next(rank_iter) if is_det else gallery_size + 1)

    honest = honest_rank_metrics(full_true_ranks, full_detected, gallery_size, cells=all_cells)

    cells_arr = np.array(all_cells)
    per_cell_det = {c: float(np.mean([full_detected[i] for i in range(len(all_probes)) if cells_arr[i] == c]))
                    for c in np.unique(cells_arr)}
    det_rate = float(len(detected) / max(len(all_probes), 1))

    flat = dict(flat)
    flat.update(rank1=honest["rank1"], rank3=honest["rank3"], rank5=honest["rank5"],
                mrr=honest["mrr"], detection_rate=det_rate)
    payload["retrieval"] = {**payload.get("retrieval", {}),
                            "rank1": honest["rank1"], "rank3": honest["rank3"],
                            "rank5": honest["rank5"], "mrr": honest["mrr"],
                            "cmc": honest["cmc"], "true_rank_per_query": honest["true_rank_per_query"]}
    payload["per_cell_rank1"] = honest["per_cell_rank1"]
    payload["per_cell_detection"] = per_cell_det
    payload["detection_rate"] = det_rate
    payload["_probe_ids"] = [p["identity"] for p in all_probes]
    return flat, payload


# ---------------------------------------------------------------- helpers

def _build_probes(ds: DeoccDataset) -> list[dict]:
    return [ds[i] for i in range(len(ds))]


def _warm_start_gen(deocc: DeoccNet, gan1_ckpt: str) -> int:
    """Copy GAN 1.0 EMA weights into DeoccNet.gen where shapes match (skip the 4-vs-1 input conv)."""
    src = torch.load(gan1_ckpt, map_location="cpu", weights_only=False)["G_ema"]
    dst = deocc.gen.state_dict()
    copied = 0
    for k, v in src.items():
        if k in dst and dst[k].shape == v.shape:
            dst[k] = v
            copied += 1
    deocc.gen.load_state_dict(dst)
    return copied


def _save_deocc_sample_grid(g_ema, probes, device, path):
    """5-column grid per probe: CCTV input | GFPGAN | predicted mask | GAN 2.0 | target."""
    g_ema.eval()
    with torch.no_grad():
        cond = torch.stack([p["cond"] for p in probes]).to(device)
        fake, mlog = g_ema(cond)
        fake_bgr = to_uint8_bgr(fake.float())
        masks = torch.sigmoid(mlog.float()).cpu().numpy()   # (N,1,H,W)
    rows = []
    for i, p in enumerate(probes):
        # CCTV input (raw, possibly not 256) resized to canonical size
        inp = cv2.imread(p.get("input_path", "")) if p.get("input_path") else None
        if inp is None:
            inp_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
        else:
            inp_rgb = cv2.cvtColor(cv2.resize(inp, (256, 256)), cv2.COLOR_BGR2RGB)
        gfpgan_rgb = to_uint8_bgr(p["cond"].unsqueeze(0).float())[0][:, :, ::-1].copy()
        m = (masks[i, 0] * 255).astype(np.uint8)
        mask_rgb = np.stack([m, m, m], axis=-1)
        gan_rgb = fake_bgr[i][:, :, ::-1].copy()
        tgt_rgb = to_uint8_bgr(p["target"].unsqueeze(0).float())[0][:, :, ::-1].copy()
        rows.append([inp_rgb, gfpgan_rgb, mask_rgb, gan_rgb, tgt_rgb])
    sample_grid(rows, path, labels=["CCTV input", "GFPGAN", "pred mask", "GAN 2.0", "target"])


def _copy_key_plots(run_root: Path):
    dst = paths.REPORTS / "gan_cctv"
    dst.mkdir(parents=True, exist_ok=True)
    for fname in ("loss_generator.png", "rank_train_vs_val.png", "identity_cosine.png",
                  "mask_head.png", "per_cell_rank1.png", "roc_latest.png", "cmc_latest.png",
                  "score_hist_latest.png", "progress.gif"):
        src = run_root / "plots" / fname
        if src.exists():
            shutil.copy2(src, dst / fname)


# ---------------------------------------------------------------- main entry point

def train_deocc(
    cfg: dict[str, Any],
    name: str = "run",
    max_epochs: int | None = None,
    eval_every: int | None = None,
    limit_ids: int | None = None,
    resume_ckpt: str | None = None,
    eval_on_g: bool = False,
) -> str:
    """Train GAN 2.0. Returns the run directory path."""
    sc = cfg["train"]
    lc = cfg["loss"]
    mc = cfg["model"]
    ec = cfg["eval"]
    da = cfg["diffaug"]

    n_epochs = max_epochs if max_epochs is not None else sc["epochs"]
    batch_size = sc["batch_size"]
    lr = sc["lr_g"]
    lr_decay_start = sc["lr_decay_start"]
    every = eval_every if eval_every is not None else ec["every_epochs"]

    seed_everything(cfg.get("seed", 42))
    run_dir = RunDir(paths.RUNS, "M3", name, cfg)
    logger = MetricLogger(run_dir.root)
    anomaly = AnomalyMonitor(run_dir.root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- data paths
    manifest = paths.CCTV_CANON / "manifest_canonical.csv"
    aligned_dir = paths.PROCESSED / "aligned" / "photos"
    splits_file = paths.SPLITS / "splits.json"
    pairs_file = paths.PROCESSED / "pairs.csv"

    with open(splits_file) as fh:
        splits = json.load(fh)
    train_keys_all = sorted(splits["train"])
    val_keys = sorted(splits["val"])
    train_probe_n = min(ec.get("train_probe_ids", 12), len(train_keys_all) if limit_ids is None else limit_ids)

    # ---- training dataset + cell-balanced sampler
    train_ds = DeoccDataset(manifest, paths.CCTV_CANON, splits_file, aligned_dir,
                            split="train", use_infer=False,
                            augment=(da is not None and cfg.get("data", {}).get("hflip", 0.5) > 0),
                            variant=None, limit_ids=limit_ids)
    sampler = CellBalancedSampler(train_ds.cells, train_ds.identities, batch_size, seed=cfg.get("seed", 42))
    train_loader = DataLoader(train_ds, batch_sampler=sampler,
                              num_workers=cfg.get("data", {}).get("num_workers", 0),
                              pin_memory=(device.type == "cuda"))

    # ---- probe sets (honest inference path)
    val_probe_ds = DeoccDataset(manifest, paths.CCTV_CANON, splits_file, aligned_dir,
                                split="val", use_infer=True, augment=False, variant=0,
                                cctv_dir=paths.CCTV)
    val_probes = _build_probes(val_probe_ds)
    train_probe_ds = DeoccDataset(manifest, paths.CCTV_CANON, splits_file, aligned_dir,
                                  split="train", use_infer=True, augment=False, variant=0,
                                  limit_ids=train_probe_n)
    train_probes = _build_probes(train_probe_ds)

    # 4 val people x 8 cells for the sample grid
    sample_n = ec.get("sample_ids", 4)
    sample_people = sorted(set(p["identity"] for p in val_probes))[:sample_n]
    fixed_probes = [p for p in val_probes if p["identity"] in sample_people]

    # ---- sentinels (safe if interrupted during setup)
    params_G = params_D = 0
    stopped_by_user = False
    epoch_times: list[float] = []
    epoch = -1
    weak_reset_epoch = -1
    best: dict[str, Any] = {"epoch": -1, "val_rank1": 0.0, "val_rank3": 0.0,
                            "val_id_cos": 0.0, "val_auc": 0.0, "val_mask_iou": 0.0, "score": 0.0}

    try:
        # ---- ArcFace + gallery (train+val photos)
        template = json.loads((paths.PROCESSED / "canonical_template.json").read_text())
        arcface = ArcFaceONNX(paths.ARCFACE, arcface_matrix=template["arcface_112_matrix"])
        pairs_df = load_pairs_df(pairs_file)
        gallery_emb, gallery_ids = build_gallery(arcface, train_keys_all + val_keys, pairs_df)
        embed_fn = lambda imgs: arcface.embed_canonical(imgs, flip_tta=True)

        # ---- models
        G = DeoccNet(nf=mc["nf"], mask_nf=mc["mask_nf"]).to(device)
        init_weights(G)
        D = PatchDiscriminator(in_ch=6, nf=mc.get("d_nf", 64)).to(device)
        init_weights(D)

        if sc.get("init_from"):
            copied = _warm_start_gen(G, sc["init_from"])
            print(f"[train_deocc] warm-started gen from {sc['init_from']} ({copied} tensors)")

        ema = EMA(G, decay=sc.get("ema_decay", 0.999))

        opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=tuple(sc.get("betas", (0.5, 0.999))))
        opt_d = torch.optim.Adam(D.parameters(), lr=sc.get("lr_d", lr), betas=tuple(sc.get("betas", (0.5, 0.999))))

        def _lr_lambda(ep: int) -> float:
            if ep < lr_decay_start:
                return 1.0
            denom = max(1, n_epochs - lr_decay_start)
            return max(0.0, 1.0 - (ep - lr_decay_start) / denom)

        sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, _lr_lambda)
        sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, _lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and sc.get("amp", True)))

        # ---- frozen loss networks
        vgg = VGGPerceptual().to(device).eval()
        facenet = FaceNetEmbedder(template["facenet_box"], device=str(device))
        bank = build_facenet_bank(facenet, train_keys_all, pairs_df, device)

        import lpips as lpips_lib
        lpips_fn = lpips_lib.LPIPS(net="alex").eval().to(device)
        for p in lpips_fn.parameters():
            p.requires_grad_(False)

        loss_cfg = LossCfg(
            w_adv=lc["w_adv"], w_l1=lc["w_l1"], l1_mask_weight=lc.get("l1_mask_weight", 5.0),
            w_vgg=lc["w_vgg"], w_id_max=lc["w_id_max"],
            id_ramp_start=lc["id_ramp_start"], id_ramp_end=lc["id_ramp_end"],
            w_nce=lc["w_nce"], nce_tau=lc["nce_tau"], nce_start_epoch=lc["nce_start_epoch"],
            w_mask=lc.get("w_mask", 1.0),
            diffaug_policy=da["policy"], diffaug_p=da["p"], grad_clip=sc.get("grad_clip", 10.0),
        )

        # ---- resume
        start_epoch, global_step = 0, 0
        if resume_ckpt:
            state = torch.load(resume_ckpt, map_location=device, weights_only=False)
            G.load_state_dict(state["G"]); D.load_state_dict(state["D"])
            ema.shadow.load_state_dict(state["G_ema"])
            opt_g.load_state_dict(state["opt_g"]); opt_d.load_state_dict(state["opt_d"])
            scaler.load_state_dict(state["scaler"])
            sched_g.load_state_dict(state["sched_g"]); sched_d.load_state_dict(state["sched_d"])
            start_epoch = state["epoch"] + 1
            global_step = state["step"]
            print(f"[train_deocc] resumed from epoch {state['epoch']} (step {global_step})")

        early_stop = EarlyStopping(patience=ec["early_stop_patience"], mode="max")
        params_G, params_D = count_params(G), count_params(D)
        print(f"[{run_dir.run_id}]  G={params_G / 1e6:.1f}M  D={params_D / 1e6:.1f}M  "
              f"stage=deocc  epochs={n_epochs}  batch={batch_size}  iters/epoch={len(sampler)}  "
              f"train_items={len(train_ds)}  device={device}")

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        eval_count = 0
        epoch = start_epoch - 1
        for epoch in range(start_epoch, n_epochs):
            stop_file = run_dir.root / "STOP"
            if stop_file.exists():
                stop_file.unlink()
                stopped_by_user = True
                print(f"\n[train_deocc] STOP file found at epoch {epoch}, stopping cleanly.")
                break

            # reset a weak-cell boost once its 10-epoch window has elapsed
            if 0 <= weak_reset_epoch <= epoch:
                sampler.set_cell_weights({c: 1.0 for c in CELLS})
                weak_reset_epoch = -1

            t0 = time.time()
            tqdm_epoch = TqdmEpoch(train_loader, logger, epoch, n_epochs)
            try:
                global_step = train_one_epoch(
                    epoch, G, D, tqdm_epoch, opt_g, opt_d, scaler, ema, loss_cfg,
                    logger, global_step, device, vgg=vgg, embedder=facenet, bank=bank,
                    log_every=sc.get("log_every", 10),
                )
            finally:
                tqdm_epoch.close()

            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "Detected call of")
                sched_g.step(); sched_d.step()
            epoch_times.append(time.time() - t0)

            do_eval = ((epoch + 1) % every == 0) or (epoch == n_epochs - 1)
            if not do_eval:
                continue

            eval_model = G if eval_on_g else ema.shadow
            eval_model.eval()
            val_flat, val_payload = evaluate_deocc(
                eval_model, val_probes, embed_fn, gallery_emb, gallery_ids, device,
                batch_size=ec.get("embed_batch", 16), lpips_fn=lpips_fn)
            tr_flat, tr_payload = evaluate_deocc(
                eval_model, train_probes, embed_fn, gallery_emb, gallery_ids, device,
                batch_size=ec.get("embed_batch", 16), lpips_fn=None)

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
                val_mask_iou=val_flat.get("mask_iou"), val_mask_dice=val_flat.get("mask_dice"),
                val_mask_f1=val_flat.get("mask_f1"), val_mask_precision=val_flat.get("mask_precision"),
                val_mask_recall=val_flat.get("mask_recall"),
                val_detection_rate=val_flat.get("detection_rate"),
                train_rank1=tr_flat["rank1"], train_id_cos=tr_flat["id_cos"],
                lr_g=opt_g.param_groups[0]["lr"], lr_d=opt_d.param_groups[0]["lr"],
                vram_peak_gb=vs["vram_peak_gb"],
            )
            logger.save_eval(epoch, val_payload)

            anom = anomaly.check(epoch, {**val_flat, "train_rank1": tr_flat["rank1"]})
            for code, msg, _ in anom:
                print(f"  [ANOMALY {code}] {msg}")

            _save_deocc_sample_grid(eval_model, fixed_probes, device,
                                    run_dir.path("samples", f"epoch_{epoch:04d}.png"))
            render_run(run_dir.root)

            save_gan_ckpt(run_dir.path("checkpoints", "last.pth"),
                          epoch, global_step, G, D, ema, opt_g, opt_d, scaler, sched_g, sched_d)

            # ---- training feedback: weak cells + hard identities
            eval_count += 1
            if eval_count % sc.get("hard_id_refresh_evals", 2) == 0:
                _apply_feedback(sampler, anomaly, epoch, val_payload, tr_payload, sc)
                weak_reset_epoch = epoch + 10

            score = val_flat["rank1"] + 0.001 * val_flat["id_cos"]
            is_best, should_stop = early_stop.step(score)
            if is_best:
                best.update(epoch=epoch, val_rank1=val_flat["rank1"],
                            val_rank3=val_flat.get("rank3", 0.0), val_id_cos=val_flat["id_cos"],
                            val_auc=val_flat["auc"], val_mask_iou=val_flat.get("mask_iou", 0.0), score=score)
                save_gan_ckpt(run_dir.path("checkpoints", "best_ema.pth"),
                              epoch, global_step, G, D, ema, opt_g, opt_d, scaler, sched_g, sched_d)

            lpips_str = f"{val_flat['lpips']:.3f}" if val_flat.get("lpips") is not None else "n/a"
            miou = val_flat.get("mask_iou")
            miou_str = f"{miou:.3f}" if miou is not None else "n/a"
            print(f"[eval epoch {epoch:03d}] rank1={val_flat['rank1']:.3f}  rank3={val_flat.get('rank3', 0):.3f}  "
                  f"AUC={val_flat['auc']:.3f}  id_cos={val_flat['id_cos']:.3f}  mask_IoU={miou_str}  "
                  f"det={val_flat.get('detection_rate', 1.0):.2f}  LPIPS={lpips_str}  best={best['val_rank1']:.3f}")

            if should_stop:
                print(f"[train_deocc] early stop at epoch {epoch} (patience={ec['early_stop_patience']} evals)")
                break

    except KeyboardInterrupt:
        stopped_by_user = True
        print("\n[train_deocc] interrupted by user.")

    # ---- finalise
    vram_peak = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
    avg_sec = float(np.mean(epoch_times)) if epoch_times else 0.0
    summary = {
        "run_id": run_dir.run_id, "stage": "deocc",
        "best_epoch": best["epoch"], "val_rank1": best["val_rank1"], "val_rank3": best["val_rank3"],
        "val_id_cos": best["val_id_cos"], "val_auc": best["val_auc"], "val_mask_iou": best["val_mask_iou"],
        "selection_score": best["score"], "total_epochs": epoch + 1,
        "stopped_by_user": stopped_by_user, "vram_peak_gb": round(vram_peak, 3),
        "params_G": params_G, "params_D": params_D, "seconds_per_epoch": round(avg_sec, 2),
    }
    (run_dir.root / "summary.json").write_text(json.dumps(summary, indent=2))

    append_registry(paths.RUNS / "RUNS.md", {
        "run_id": run_dir.run_id, "phase": "M3", "best_epoch": best["epoch"],
        "val_rank1": best["val_rank1"], "val_rank3": best.get("val_rank3", 0.0),
        "val_auc": best.get("val_auc", 0.0),
        "notes": f"stage=deocc items={len(train_ds)} mask_iou={best['val_mask_iou']:.3f}",
    })

    render_run(run_dir.root)
    _copy_key_plots(run_dir.root)
    print(f"[train_deocc] done -> {run_dir.root}")
    return str(run_dir.root)


def _apply_feedback(sampler, anomaly, epoch, val_payload, tr_payload, sc):
    """Weak-cell boost (val rank-1 > 10 pts below the mean) + hard-identity weighting, logged."""
    boost = sc.get("weak_cell_boost", 1.5)
    hard_w = sc.get("hard_id_weight", 2.0)
    lines = []

    per_cell = val_payload.get("per_cell_rank1", {})
    if per_cell:
        mean_r1 = float(np.mean(list(per_cell.values())))
        weak = [c for c, r in per_cell.items() if r < mean_r1 - 0.10]
        weights = {c: (boost if c in weak else 1.0) for c in per_cell}
        sampler.set_cell_weights(weights)
        if weak:
            lines.append(f"- epoch {epoch} [feedback] weak cells {weak} "
                         f"(val rank-1 < mean {mean_r1:.2f} - 0.10); boost x{boost} for 10 epochs.")
        else:
            lines.append(f"- epoch {epoch} [feedback] no weak cell (mean rank-1 {mean_r1:.2f}); cell weights reset.")

    # hard identities: train-probe identities whose true id is not ranked first
    tr_ret = tr_payload.get("retrieval", {})
    ranks = tr_ret.get("true_rank_per_query", [])
    probe_ids = tr_payload.get("_probe_ids")
    if ranks and probe_ids:
        confused = [pid for pid, r in zip(probe_ids, ranks) if r > 1]
        top = [pid for pid, _ in Counter(confused).most_common(10)]
        if top:
            sampler.set_hard_identities(top, weight=hard_w)
            lines.append(f"- epoch {epoch} [feedback] hard identities {top} weighted x{hard_w}.")

    if lines:
        with open(anomaly.path, "a") as fh:
            fh.write("\n".join(lines) + "\n")
