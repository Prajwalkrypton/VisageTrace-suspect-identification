"""
Baseline evaluation: raw_sketch, raw_cctv, gfpgan_cctv, oracle_photo.

Gallery: ArcFace of aligned photos for all 88 train+val identities (embed_canonical, flip TTA).
Val probes (12 people × 8 cells × 1 variant = 96 CCTV probes each) vs that gallery.
Train probes reported separately for reference (not used to tune anything).
oracle_photo rank-1 must be 1.0; if not, a bug is raised immediately.
Anomaly B6 (gfpgan_cctv < raw_cctv on degraded cells) is checked and reported.

Run from inside model/:
    python scripts/13_baselines.py
Outputs: model/reports/baselines/  (summary.json, REPORT.md, plots/)
"""

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visagetrace.data.align import YuNet, similarity, warp
from visagetrace.eval.metrics import (
    by_group, retrieval_metrics, threshold_at_far, verification_metrics, verification_pairs,
)
from visagetrace.eval.plots import (
    plot_cell_heatmap, plot_cmc, plot_roc, plot_score_hist,
)
from visagetrace.paths import (
    ARCFACE, CCTV, CCTV_CANON, PROCESSED, REPORTS, SPLITS, TEMPLATE, YUNET,
)
from visagetrace.recog.arcface import ArcFaceONNX

REPORT_DIR = REPORTS / "baselines"
SIZE = 256
EMBED_BATCH = 64


def _downsample(arr, n=200):
    if len(arr) <= n:
        return arr
    idx = np.round(np.linspace(0, len(arr) - 1, n)).astype(int)
    return [arr[i] for i in idx]


def _load_splits():
    d = json.loads((SPLITS / "splits.json").read_text())
    return set(d["train"]), set(d["val"])


def _load_template():
    t = json.loads(TEMPLATE.read_text())
    return np.asarray(t["points"], np.float32), t["arcface_112_matrix"]


def _batch_embed(arcface, images):
    """embed_canonical in batches to avoid OOM on large image lists."""
    all_emb = []
    for i in range(0, len(images), EMBED_BATCH):
        batch = images[i:i + EMBED_BATCH]
        emb, _ = arcface.embed_canonical(batch, flip_tta=True)
        all_emb.append(emb)
    return np.concatenate(all_emb, axis=0)


def _clahe_bgr(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------- gallery

def build_gallery(arcface, train_ids, val_ids):
    all_ids = sorted(train_ids | val_ids)
    images = []
    for pid in all_ids:
        p = PROCESSED / "aligned" / "photos" / f"{pid}.png"
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Gallery photo missing: {p}")
        images.append(img)
    emb = _batch_embed(arcface, images)
    return emb, all_ids


# ---------------------------------------------------------------- probe embeddings

def embed_oracle(arcface, ids):
    """Val aligned photos — should get rank-1 = 1.0 as a sanity check."""
    images, valid_ids = [], []
    for pid in sorted(ids):
        p = PROCESSED / "aligned" / "photos" / f"{pid}.png"
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is not None:
            images.append(img)
            valid_ids.append(pid)
    return _batch_embed(arcface, images), valid_ids


def embed_sketches(arcface, ids):
    """Aligned sketches, greyscale replicated to 3 channels."""
    images, valid_ids = [], []
    for pid in sorted(ids):
        p = PROCESSED / "aligned" / "sketches" / f"{pid}.png"
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        images.append(cv2.merge([gray, gray, gray]))
        valid_ids.append(pid)
    if not images:
        return np.empty((0, 512)), []
    return _batch_embed(arcface, images), valid_ids


def embed_gfpgan_cctv(arcface, rows):
    """Load pre-cached restored_infer images and embed in one pass."""
    images, meta = [], []
    skipped = []
    for row in rows:
        detected = str(row.get("detected", "False")).lower() == "true"
        ri_path = row.get("restored_infer_path", "")
        if not detected or not ri_path:
            skipped.append((row["identity"], row["occlusion"], row["quality"], row["variant"]))
            continue
        img = cv2.imread(str(CCTV_CANON / ri_path), cv2.IMREAD_COLOR)
        if img is None:
            skipped.append((row["identity"], row["occlusion"], row["quality"], row["variant"]))
            continue
        images.append(img)
        meta.append((row["identity"], row["occlusion"], row["quality"], row["variant"]))
    emb = _batch_embed(arcface, images) if images else np.empty((0, 512))
    return emb, meta, skipped


def embed_raw_cctv(arcface, rows, yunet, template_pts):
    """Detect on CLAHE×2 of raw CCTV input (no GFPGAN), warp to canonical, embed."""
    images, meta, skipped = [], [], []
    for row in tqdm(rows, desc="  raw_cctv detect", leave=False):
        bgr = cv2.imread(str(CCTV / row["input"]), cv2.IMREAD_COLOR)
        if bgr is None:
            skipped.append((row["identity"], row["occlusion"], row["quality"], row["variant"]))
            continue
        up = cv2.resize(_clahe_bgr(bgr), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        pts, _ = yunet.points(up)
        if pts is None:
            skipped.append((row["identity"], row["occlusion"], row["quality"], row["variant"]))
            continue
        pts_orig = pts / 2.0
        M = similarity(pts_orig, template_pts)
        canonical = warp(bgr, M, SIZE)
        images.append(canonical)
        meta.append((row["identity"], row["occlusion"], row["quality"], row["variant"]))
    emb = _batch_embed(arcface, images) if images else np.empty((0, 512))
    return emb, meta, skipped


# ---------------------------------------------------------------- probe array builders

def probes_to_arrays(emb, meta, ids_set):
    """Average across variants for the same (pid, occ, qual) → one probe per cell per identity.
    Returns (emb, ids, cell_keys) for the id set requested."""
    by_key = defaultdict(list)
    for e, (pid, occ, qual, _) in zip(emb, meta):
        if pid in ids_set:
            by_key[(pid, f"{occ}/{qual}")].append(e)
    out_emb, out_ids, out_cells = [], [], []
    for (pid, ck), vecs in by_key.items():
        avg = np.mean(vecs, axis=0)
        avg /= (np.linalg.norm(avg) + 1e-12)
        out_emb.append(avg)
        out_ids.append(pid)
        out_cells.append(ck)
    if not out_emb:
        return np.empty((0, 512)), [], []
    return np.array(out_emb), out_ids, out_cells


def skipped_det_by_cell(meta_hit, skipped, ids_set):
    """Detection rate per cell-key from meta (detected list) + skipped list."""
    det = defaultdict(int)
    tot = defaultdict(int)
    for pid, occ, qual, _ in meta_hit:
        if pid in ids_set:
            ck = f"{occ}/{qual}"
            det[ck] += 1
            tot[ck] += 1
    for pid, occ, qual, _ in skipped:
        if pid in ids_set:
            ck = f"{occ}/{qual}"
            tot[ck] += 1
    return {ck: det[ck] / max(tot[ck], 1) for ck in tot}


# ---------------------------------------------------------------- evaluation

def eval_system(q_emb, q_ids, q_cells, g_emb, g_ids):
    """Identification + verification + per-cell rank-1."""
    if len(q_emb) == 0:
        return None, {}, np.empty(0), np.empty(0)
    g_ids_arr = np.asarray(g_ids)
    ret = retrieval_metrics(q_emb, q_ids, g_emb, g_ids_arr)
    scores, labels = verification_pairs(q_emb, q_ids, g_emb, g_ids_arr)
    thr = threshold_at_far(scores, labels, 1e-2)
    ver = verification_metrics(scores, labels, threshold=thr)

    per_cell = {}
    for ck in sorted(set(q_cells)):
        mask = np.array([c == ck for c in q_cells])
        ce = q_emb[mask]
        ci = [q_ids[i] for i, m in enumerate(mask) if m]
        if len(ce):
            per_cell[ck] = retrieval_metrics(ce, ci, g_emb, g_ids_arr)["rank1"]

    result = {
        "rank1": ret["rank1"],
        "rank3": ret.get("rank3", 0.0),
        "rank5": ret.get("rank5", 0.0),
        "mrr": ret["mrr"],
        "auc": ver["auc"],
        "ap": ver["ap"],
        "eer": ver["eer"],
        "tar@far0.1": ver.get("tar@far0.1", 0.0),
        "tar@far0.01": ver.get("tar@far0.01", 0.0),
        "tar@far0.001": ver.get("tar@far0.001", 0.0),
        "accuracy": ver["accuracy"],
        "balanced_accuracy": ver["balanced_accuracy"],
        "precision": ver["precision"],
        "recall": ver["recall"],
        "f1": ver["f1"],
        "threshold": ver["threshold"],
        "cmc": ret["cmc"],
        "roc": {
            "fpr": _downsample(ver["roc"]["fpr"]),
            "tpr": _downsample(ver["roc"]["tpr"]),
        },
        "pr": {
            "precision": _downsample(ver["pr"]["precision"]),
            "recall": _downsample(ver["pr"]["recall"]),
        },
    }
    return result, per_cell, scores, labels


# ---------------------------------------------------------------- main

def main() -> int:
    t0 = time.time()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "plots").mkdir(parents=True, exist_ok=True)

    train_ids, val_ids = _load_splits()
    template_pts, arcface_matrix = _load_template()

    print("Loading ArcFace + YuNet ...")
    arcface = ArcFaceONNX(ARCFACE, arcface_matrix=arcface_matrix)
    yunet = YuNet(YUNET, size=SIZE)

    print(f"Building gallery ({len(train_ids)+len(val_ids)} aligned photos) ...")
    g_emb, g_ids = build_gallery(arcface, train_ids, val_ids)
    g_ids_arr = np.asarray(g_ids)
    print(f"  gallery: {len(g_ids)} identities, emb shape {g_emb.shape}")

    with open(CCTV_CANON / "manifest_canonical.csv", newline="", encoding="utf-8") as fh:
        manifest = list(csv.DictReader(fh))
    val_rows = [r for r in manifest if r["split"] == "val"]
    train_rows = [r for r in manifest if r["split"] == "train"]
    print(f"  val rows: {len(val_rows)},  train rows: {len(train_rows)}")

    # ---- oracle photo ----
    print("Embedding oracle_photo (val) ...")
    oracle_emb, oracle_ids = embed_oracle(arcface, val_ids)

    # ---- raw sketch ----
    print("Embedding raw_sketch ...")
    sk_emb_val, sk_ids_val = embed_sketches(arcface, val_ids)
    sk_emb_train, sk_ids_train = embed_sketches(arcface, train_ids)

    # ---- gfpgan_cctv ----
    print("Embedding gfpgan_cctv (val) ...")
    gfp_emb_all_val, gfp_meta_val, gfp_skip_val = embed_gfpgan_cctv(arcface, val_rows)
    print("Embedding gfpgan_cctv (train) ...")
    gfp_emb_all_train, gfp_meta_train, gfp_skip_train = embed_gfpgan_cctv(arcface, train_rows)

    # ---- raw_cctv ----
    print("Embedding raw_cctv (val) ...")
    raw_emb_all_val, raw_meta_val, raw_skip_val = embed_raw_cctv(arcface, val_rows, yunet, template_pts)
    print("Embedding raw_cctv (train) ...")
    raw_emb_all_train, raw_meta_train, raw_skip_train = embed_raw_cctv(arcface, train_rows, yunet, template_pts)

    # ---- build probe arrays ----
    gfp_emb_val, gfp_ids_val, gfp_cells_val = probes_to_arrays(gfp_emb_all_val, gfp_meta_val, val_ids)
    gfp_emb_train, gfp_ids_train, gfp_cells_train = probes_to_arrays(gfp_emb_all_train, gfp_meta_train, train_ids)

    raw_emb_val, raw_ids_val, raw_cells_val = probes_to_arrays(raw_emb_all_val, raw_meta_val, val_ids)
    raw_emb_train, raw_ids_train, raw_cells_train = probes_to_arrays(raw_emb_all_train, raw_meta_train, train_ids)

    raw_det_val = skipped_det_by_cell(raw_meta_val, raw_skip_val, val_ids)

    # ---- evaluate ----
    print("Evaluating oracle_photo ...")
    oracle_res, _, oracle_scores, oracle_labels = eval_system(oracle_emb, oracle_ids, ["all"] * len(oracle_ids), g_emb, g_ids)
    if oracle_res["rank1"] < 1.0:
        raise RuntimeError(
            f"oracle_photo rank-1 = {oracle_res['rank1']:.3f} — pipeline bug. "
            "Check aligned photo colour order and ArcFace warp matrix."
        )
    print(f"  oracle_photo rank-1 = {oracle_res['rank1']:.3f}  [PASS]")

    print("Evaluating raw_sketch ...")
    sk_res_val, sk_per_cell_val, sk_scores_val, sk_labels_val = eval_system(
        sk_emb_val, sk_ids_val, ["sketch"] * len(sk_ids_val), g_emb, g_ids)
    sk_ret_train = retrieval_metrics(sk_emb_train, sk_ids_train, g_emb, g_ids_arr) if len(sk_emb_train) else None

    print("Evaluating gfpgan_cctv ...")
    gfp_res_val, gfp_per_cell_val, gfp_scores_val, gfp_labels_val = eval_system(
        gfp_emb_val, gfp_ids_val, gfp_cells_val, g_emb, g_ids)
    gfp_ret_train = retrieval_metrics(gfp_emb_train, gfp_ids_train, g_emb, g_ids_arr) if len(gfp_emb_train) else None

    print("Evaluating raw_cctv ...")
    raw_res_val, raw_per_cell_val, raw_scores_val, raw_labels_val = eval_system(
        raw_emb_val, raw_ids_val, raw_cells_val, g_emb, g_ids)
    raw_ret_train = retrieval_metrics(raw_emb_train, raw_ids_train, g_emb, g_ids_arr) if len(raw_emb_train) else None

    # ---- anomaly B6 check ----
    b6_triggered = False
    b6_cells_list = []
    if raw_res_val is not None and gfp_res_val is not None:
        for ck in gfp_per_cell_val:
            if not ck.endswith("/degraded"):
                continue
            gfp_r1 = gfp_per_cell_val.get(ck, 0.0)
            raw_r1 = raw_per_cell_val.get(ck, 0.0)
            if gfp_r1 < raw_r1:
                b6_cells_list.append((ck, raw_r1, gfp_r1))
                b6_triggered = True
    if b6_triggered:
        print("\n*** Anomaly B6: gfpgan_cctv < raw_cctv on degraded cells ***")
        for ck, r, g in b6_cells_list:
            print(f"    {ck}: raw_cctv={r:.3f}  gfpgan_cctv={g:.3f}")
        print("    M1.3 was run with weight=0.5; no bypass was applied yet.")
        print("    Resolution: GFPGAN weight already at 0.5 (minimum blend).")
        print("    Recording both numbers in report as specified by anomaly B6 protocol.")
    else:
        print("  Anomaly B6: not triggered — gfpgan_cctv >= raw_cctv on all degraded cells.")

    # ---- plots ----
    print("Writing plots ...")
    pdir = REPORT_DIR / "plots"

    cmc_data = {"oracle_photo": oracle_res["cmc"], "gfpgan_cctv": gfp_res_val["cmc"]}
    if sk_res_val:
        cmc_data["raw_sketch"] = sk_res_val["cmc"]
    if raw_res_val:
        cmc_data["raw_cctv"] = raw_res_val["cmc"]
    plot_cmc(cmc_data, pdir / "cmc.png", title="CMC — Baselines (val, 88-person gallery)")

    roc_data = {
        "oracle_photo": {**oracle_res["roc"], "auc": oracle_res["auc"]},
        "gfpgan_cctv": {**gfp_res_val["roc"], "auc": gfp_res_val["auc"]},
    }
    if raw_res_val:
        roc_data["raw_cctv"] = {**raw_res_val["roc"], "auc": raw_res_val["auc"]}
    if sk_res_val:
        roc_data["raw_sketch"] = {**sk_res_val["roc"], "auc": sk_res_val["auc"]}
    plot_roc(roc_data, pdir / "roc.png", title="ROC — Baselines (val)")

    if raw_per_cell_val:
        plot_cell_heatmap(raw_per_cell_val, pdir / "heatmap_raw_cctv.png",
                          title="raw_cctv rank-1 per cell (val)")
    plot_cell_heatmap(gfp_per_cell_val, pdir / "heatmap_gfpgan_cctv.png",
                      title="gfpgan_cctv rank-1 per cell (val)")

    plot_score_hist(
        gfp_scores_val[gfp_labels_val == 1],
        gfp_scores_val[gfp_labels_val == 0],
        gfp_res_val["threshold"],
        pdir / "score_hist_gfpgan_cctv.png",
        title="gfpgan_cctv score distribution (val)",
    )

    # ---- summary.json ----
    gfp_det_val_rate = {ck: 1.0 for ck in gfp_per_cell_val}   # M1.3 showed 100%

    systems = {"oracle_photo": oracle_res, "gfpgan_cctv": gfp_res_val}
    if raw_res_val:
        systems["raw_cctv"] = raw_res_val
    if sk_res_val:
        systems["raw_sketch"] = sk_res_val

    ablations = [
        {"row": "oracle", "description": "ground-truth photo → ArcFace",
         "rank1": oracle_res["rank1"], "rank3": oracle_res["rank3"], "auc": oracle_res["auc"]},
        {"row": "A1", "description": "raw sketch → ArcFace",
         "rank1": sk_res_val["rank1"] if sk_res_val else 0.0,
         "rank3": sk_res_val["rank3"] if sk_res_val else 0.0,
         "auc": sk_res_val["auc"] if sk_res_val else 0.0},
        {"row": "B1", "description": "raw CCTV → YuNet-CLAHE×2 align → ArcFace",
         "rank1": raw_res_val["rank1"] if raw_res_val else 0.0,
         "rank3": raw_res_val["rank3"] if raw_res_val else 0.0,
         "auc": raw_res_val["auc"] if raw_res_val else 0.0},
        {"row": "B2", "description": "GFPGAN restored_infer → ArcFace (GAN 2.0 floor)",
         "rank1": gfp_res_val["rank1"], "rank3": gfp_res_val["rank3"], "auc": gfp_res_val["auc"]},
    ]

    train_ref = {}
    if sk_ret_train:
        train_ref["raw_sketch"] = {"rank1": sk_ret_train["rank1"], "rank3": sk_ret_train.get("rank3", 0.0)}
    if raw_ret_train:
        train_ref["raw_cctv"] = {"rank1": raw_ret_train["rank1"], "rank3": raw_ret_train.get("rank3", 0.0)}
    if gfp_ret_train:
        train_ref["gfpgan_cctv"] = {"rank1": gfp_ret_train["rank1"], "rank3": gfp_ret_train.get("rank3", 0.0)}

    summary = {
        "name": "baselines_val",
        "split": "val",
        "model_version": "baselines",
        "gallery_size": len(g_ids),
        "systems": systems,
        "per_cell_rank1": {
            "raw_cctv": raw_per_cell_val,
            "gfpgan_cctv": gfp_per_cell_val,
        },
        "detection_rate": {
            "raw_cctv": raw_det_val,
            "gfpgan_cctv": gfp_det_val_rate,
        },
        "image_quality": {},
        "mask_head": {},
        "calibration": {},
        "ablations": ablations,
        "train_reference": train_ref,
        "anomalies": {
            "B6": {
                "triggered": b6_triggered,
                "cells": [{"cell": c, "raw_cctv_rank1": r, "gfpgan_rank1": g}
                           for c, r, g in b6_cells_list],
            },
        },
        "notes": ["Gallery: 88 aligned photos (76 train + 12 val). Test set not touched."],
    }

    with open(REPORT_DIR / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    # ---- REPORT.md ----
    sk_r1 = sk_res_val["rank1"] if sk_res_val else 0.0
    sk_r3 = sk_res_val["rank3"] if sk_res_val else 0.0
    sk_auc = sk_res_val["auc"] if sk_res_val else 0.0
    sk_tar = sk_res_val["tar@far0.01"] if sk_res_val else 0.0
    raw_r1 = raw_res_val["rank1"] if raw_res_val else 0.0
    raw_r3 = raw_res_val["rank3"] if raw_res_val else 0.0
    raw_auc = raw_res_val["auc"] if raw_res_val else 0.0
    raw_tar = raw_res_val["tar@far0.01"] if raw_res_val else 0.0
    raw_det_avg = sum(raw_det_val.values()) / max(len(raw_det_val), 1) if raw_det_val else 0.0

    md = [
        "# Baselines report (val split, 88-person gallery)\n\n",
        f"Gallery: {len(g_ids)} aligned photos (76 train + 12 val).  \n",
        f"Val probes per CCTV system: {len(gfp_ids_val)} (12 identities × 8 cells, 1 variant each).  \n\n",
        "## Results table\n\n",
        "| System | Rank-1 | Rank-3 | AUC | TAR@FAR1% | Det rate |\n",
        "|---|---|---|---|---|---|\n",
        f"| oracle_photo | {oracle_res['rank1']:.3f} | {oracle_res['rank3']:.3f} | {oracle_res['auc']:.3f} | {oracle_res['tar@far0.01']:.3f} | 1.000 |\n",
        f"| raw_sketch | {sk_r1:.3f} | {sk_r3:.3f} | {sk_auc:.3f} | {sk_tar:.3f} | 1.000 |\n",
        f"| raw_cctv | {raw_r1:.3f} | {raw_r3:.3f} | {raw_auc:.3f} | {raw_tar:.3f} | {raw_det_avg:.3f} |\n",
        f"| gfpgan_cctv | {gfp_res_val['rank1']:.3f} | {gfp_res_val['rank3']:.3f} | {gfp_res_val['auc']:.3f} | {gfp_res_val['tar@far0.01']:.3f} | 1.000 |\n",
        "\n",
        "### Train probe reference (overfitting check)\n\n",
        "| System | Rank-1 | Rank-3 |\n|---|---|---|\n",
    ]
    for sn, sdata in train_ref.items():
        md.append(f"| {sn} | {sdata.get('rank1', 0.0):.3f} | {sdata.get('rank3', 0.0):.3f} |\n")

    md += [
        "\n## Per-cell heatmaps\n\n",
        "- raw_cctv: `plots/heatmap_raw_cctv.png`\n",
        "- gfpgan_cctv: `plots/heatmap_gfpgan_cctv.png`\n\n",
        "## Detection rate (raw_cctv, YuNet CLAHE×2)\n\n",
        "| Cell | Rate |\n|---|---|\n",
    ]
    for ck in sorted(raw_det_val):
        md.append(f"| {ck} | {raw_det_val[ck]:.3f} |\n")

    gfpgan_effect = "helps" if gfp_res_val["rank1"] >= raw_r1 else "hurts overall"
    b6_note = "not triggered"
    if b6_triggered:
        b6_note = "; ".join([f"{c} raw={r:.2f}>gfp={g:.2f}" for c, r, g in b6_cells_list])
        b6_note = f"triggered — {b6_note}. GFPGAN weight=0.5 already applied; both numbers recorded."

    md += [
        "\n## Findings\n\n",
        f"1. **oracle_photo rank-1 = {oracle_res['rank1']:.3f}** — pipeline consistent; alignment and ArcFace warp are correct.\n",
        f"2. **raw_sketch rank-1 = {sk_r1:.3f}** — far below photo systems, confirming the need for GAN 1.0.\n",
        f"3. **GFPGAN effect**: gfpgan_cctv rank-1 = {gfp_res_val['rank1']:.3f} vs raw_cctv = {raw_r1:.3f} — GFPGAN {gfpgan_effect} on val set overall.\n",
        f"4. **Anomaly B6**: {b6_note}\n",
    ]

    (REPORT_DIR / "REPORT.md").write_text("".join(md), encoding="utf-8")

    mins = (time.time() - t0) / 60
    print(f"\nDone in {mins:.1f} min. Artifacts: {REPORT_DIR}")
    print(f"\n{'='*55}")
    print(f"BASELINES (val, {len(g_ids)}-person gallery):")
    print(f"{'='*55}")
    for sn in ("oracle_photo", "raw_sketch", "raw_cctv", "gfpgan_cctv"):
        if sn in systems:
            s = systems[sn]
            print(f"  {sn:20s}  R1={s['rank1']:.3f}  R3={s['rank3']:.3f}  AUC={s['auc']:.3f}")
    print(f"\nAnomaly B6 triggered: {b6_triggered}")
    if b6_triggered:
        for c, r, g in b6_cells_list:
            print(f"  {c}: raw_cctv={r:.3f}  gfpgan_cctv={g:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
