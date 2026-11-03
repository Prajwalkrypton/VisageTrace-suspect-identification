"""
scripts/40_embed_cache.py  --  Embedding + quality-vector cache for fusion (Phase 4).

Runs both trained branches once (best EMA generators selected from runs/RUNS.md) and caches
everything fusion needs into weights/cache/embeddings.npz:

  - sketch branch: for every train+val person, e_s = ArcFace(G_sketch(aligned sketch)) and a
    4-D quality vector q_s.
  - CCTV branch: for every train+val CCTV row, through the INFERENCE path (restored_infer image
    produced from detected landmarks), e_c = ArcFace(G_deocc(restored CCTV)) and a 4-D quality
    vector q_c.  Undetected rows are stored as misses (e_c = NaN) so fusion treats them as a
    missing modality.
  - gallery: ArcFace of the 88 aligned train+val photos.

Quality-vector statistics (mean/std of the squashed signals) are computed on TRAIN rows only and
written to export/quality_stats.json (training_protocol.md section 8).

Run from model/:
    python scripts/40_embed_cache.py
    python scripts/40_embed_cache.py --sketch-run <id> --cctv-run <id>
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from visagetrace import paths
from visagetrace.nets.unet_attn import UNetAttn
from visagetrace.nets.deocc import DeoccNet
from visagetrace.recog.arcface import ArcFaceONNX
from visagetrace.train.common import build_gallery, load_pairs_df
from visagetrace.train.loop import to_uint8_bgr

CELL_LABEL = {1: "none/clean", 2: "none/degraded", 3: "mask/clean", 4: "mask/degraded",
              5: "glasses/clean", 6: "glasses/degraded", 7: "both/clean", 8: "both/degraded"}


# ------------------------------------------------------------------ run selection

def _parse_runs_md(runs_md: Path) -> list[dict]:
    rows = []
    for line in runs_md.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or "run_id" in line or "---" in line:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 7:
            continue
        try:
            rows.append({"run_id": cells[0], "phase": cells[1], "best_epoch": int(cells[2]),
                         "val_rank1": float(cells[3]), "notes": cells[6]})
        except ValueError:
            continue
    return rows


def _pick_best(rows: list[dict], notes_must_contain: list[str]) -> dict:
    cand = [r for r in rows if all(tok in r["notes"] for tok in notes_must_contain)]
    if not cand:
        raise SystemExit(f"no run in RUNS.md matching {notes_must_contain}")
    # tie-break on val_rank1 (12 val people => 1/12 granularity): prefer the more-trained run.
    return max(cand, key=lambda r: (r["val_rank1"], r["best_epoch"]))


# ------------------------------------------------------------------ generators

def _load_sketch_gen(run_dir: Path, device) -> UNetAttn:
    cfg = json_or_yaml(run_dir / "config.yaml")
    mc = cfg["model"]
    g = UNetAttn(1, 3, mc["nf"], mc["depth"], mc["attn_res"],
                 dropout=mc.get("dropout", 0.0), gated=mc.get("gated", False)).to(device)
    ckpt = torch.load(run_dir / "checkpoints" / "best_ema.pth", map_location=device, weights_only=False)
    g.load_state_dict(ckpt["G_ema"])
    g.eval()
    return g


def _load_deocc_gen(run_dir: Path, device) -> DeoccNet:
    cfg = json_or_yaml(run_dir / "config.yaml")
    mc = cfg["model"]
    g = DeoccNet(nf=mc["nf"], mask_nf=mc["mask_nf"]).to(device)
    ckpt = torch.load(run_dir / "checkpoints" / "best_ema.pth", map_location=device, weights_only=False)
    g.load_state_dict(ckpt["G_ema"])
    g.eval()
    return g


def json_or_yaml(p: Path) -> dict:
    import yaml
    return yaml.safe_load(p.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ quality helpers

def _edge_density(gray: np.ndarray) -> float:
    """Fraction of Canny edge pixels — a sketch 'busyness' signal."""
    edges = cv2.Canny(gray, 60, 160)
    return float((edges > 0).mean())


def _log_lap_var(bgr: np.ndarray) -> float:
    """log variance of the Laplacian — sharpness / blur signal (higher = sharper)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    v = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return float(np.log(v + 1e-6))


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _z(x: float, mean: float, std: float) -> float:
    return (x - mean) / (std + 1e-6)


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description="Cache fusion embeddings + quality vectors.")
    ap.add_argument("--sketch-run", default=None, help="GAN 1.0 run id (default: best from RUNS.md)")
    ap.add_argument("--cctv-run", default=None, help="GAN 2.0 run id (default: best from RUNS.md)")
    ap.add_argument("--out", default="weights/cache/embeddings.npz")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs_rows = _parse_runs_md(paths.RUNS / "RUNS.md")

    sketch_run = args.sketch_run or _pick_best(runs_rows, ["stage=finetune", "ids=76"])["run_id"]
    cctv_run = args.cctv_run or _pick_best(runs_rows, ["stage=deocc", "items=1216"])["run_id"]
    print(f"[cache] sketch (GAN 1.0): {sketch_run}")
    print(f"[cache] cctv   (GAN 2.0): {cctv_run}")

    g_sketch = _load_sketch_gen(paths.RUNS / sketch_run, device)
    g_deocc = _load_deocc_gen(paths.RUNS / cctv_run, device)

    template = json.loads(paths.TEMPLATE.read_text())
    arcface = ArcFaceONNX(paths.ARCFACE, arcface_matrix=template["arcface_112_matrix"])

    splits = json.loads((paths.SPLITS / "splits.json").read_text())
    train_keys = sorted(splits["train"])
    val_keys = sorted(splits["val"])
    pairs_df = load_pairs_df(paths.PROCESSED / "pairs.csv")

    # ---- gallery: 88 train+val aligned photos
    gallery_keys = train_keys + val_keys
    gallery_emb, _ = build_gallery(arcface, gallery_keys, pairs_df)
    print(f"[cache] gallery: {len(gallery_keys)} photos ({gallery_emb.shape})")

    # ================================================================ sketch branch
    sk_id, sk_split, sk_emb = [], [], []
    sk_raw = {"norm": [], "edge": [], "flip": [], "det": []}
    for split_name, keys in (("train", train_keys), ("val", val_keys)):
        for k in keys:
            row = pairs_df[k]
            gray = cv2.imread(str(row["sketch_aligned"]), cv2.IMREAD_GRAYSCALE)
            t = torch.from_numpy(gray).float().div(127.5).sub(1.0)[None, None].to(device)
            with torch.no_grad():
                gen = g_sketch(t)                      # (1,3,256,256) RGB [-1,1]
                gen_flip = g_sketch(torch.flip(t, dims=[3]))
            bgr = to_uint8_bgr(gen)[0]
            bgr_flip = to_uint8_bgr(gen_flip)[0]
            emb, norm = arcface.embed_canonical([bgr], flip_tta=True)
            emb_s, _ = arcface.embed_canonical([bgr], flip_tta=False)
            emb_f, _ = arcface.embed_canonical([bgr_flip], flip_tta=False)
            flip_cos = float((emb_s[0] * emb_f[0]).sum())

            det = float(row.get("sketch_det_score") or 0.5)
            if not row.get("sketch_det_score"):
                det = 0.5
            sk_id.append(k); sk_split.append(split_name); sk_emb.append(emb[0])
            sk_raw["norm"].append(float(norm[0])); sk_raw["edge"].append(_edge_density(gray))
            sk_raw["flip"].append(flip_cos); sk_raw["det"].append(det)
    print(f"[cache] sketch: {len(sk_id)} people embedded")

    # ================================================================ cctv branch (inference path)
    cc_id, cc_split, cc_cell, cc_method, cc_detected, cc_emb = [], [], [], [], [], []
    cc_raw = {"norm": [], "occ": [], "lap": [], "det": []}
    n_miss = 0
    with open(paths.CCTV_CANON / "manifest_canonical.csv", newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] in ("train", "val")]
    rows.sort(key=lambda r: (r["split"], r["identity"], int(r["cell"]), int(r["variant"])))
    for r in rows:
        split_name = r["split"]
        identity = r["identity"]
        cell = CELL_LABEL[int(r["cell"])]
        detected = str(r.get("detected", "")).strip().lower() == "true"
        rel = r.get("restored_infer_path", "")
        cond_path = paths.CCTV_CANON / Path(rel.replace("\\", "/")) if rel else None
        miss = (not detected) or cond_path is None or not cond_path.exists()

        cc_id.append(identity); cc_split.append(split_name); cc_cell.append(cell)
        cc_method.append(r.get("method", "")); cc_detected.append(not miss)

        if miss:
            n_miss += 1
            cc_emb.append(np.full(512, np.nan, dtype=np.float32))
            for key in cc_raw:
                cc_raw[key].append(np.nan)
            continue

        bgr_in = cv2.imread(str(cond_path))
        rgb = cv2.cvtColor(bgr_in, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(127.5).sub(1.0)[None].to(device)
        with torch.no_grad():
            out, mask_logits = g_deocc(t)            # out = composite RGB [-1,1]
            occ_pred = float(torch.sigmoid(mask_logits).mean().item())
        bgr_out = to_uint8_bgr(out)[0]
        emb, norm = arcface.embed_canonical([bgr_out], flip_tta=True)

        cc_emb.append(emb[0])
        cc_raw["norm"].append(float(norm[0]))
        cc_raw["occ"].append(occ_pred)
        cc_raw["lap"].append(_log_lap_var(bgr_in))
        cc_raw["det"].append(float(r.get("det_conf") or 0.5))
    print(f"[cache] cctv: {len(cc_id)} rows embedded ({n_miss} misses)")

    # ================================================================ TRAIN-only statistics
    sk_split_a = np.array(sk_split)
    cc_split_a = np.array(cc_split)
    sk_tr = sk_split_a == "train"
    cc_tr = (cc_split_a == "train") & np.array(cc_detected)

    def _mean_std(vals, mask):
        v = np.asarray(vals, dtype=np.float64)[mask]
        v = v[~np.isnan(v)]
        return float(v.mean()), float(v.std() + 1e-6)

    s_norm_m, s_norm_s = _mean_std(sk_raw["norm"], sk_tr)
    s_edge_m, s_edge_s = _mean_std(sk_raw["edge"], sk_tr)
    c_norm_m, c_norm_s = _mean_std(cc_raw["norm"], cc_tr)
    c_lap_m, c_lap_s = _mean_std(cc_raw["lap"], cc_tr)

    stats = {
        "sketch": {"norm_mean": s_norm_m, "norm_std": s_norm_s,
                   "edge_mean": s_edge_m, "edge_std": s_edge_s},
        "cctv": {"norm_mean": c_norm_m, "norm_std": c_norm_s,
                 "lap_mean": c_lap_m, "lap_std": c_lap_s},
        "sketch_run": sketch_run, "cctv_run": cctv_run,
        "note": ("q_sketch = [det_conf, sigmoid(z(arcface_norm)), 1-min(1,|edge-mean|/mean), "
                 "clip(flip_cos)]; q_cctv = [det_conf, sigmoid(z(arcface_norm)), 1-occ_pred, "
                 "sigmoid(z(log_lap_var))]; z-stats on TRAIN rows only."),
    }
    paths.EXPORT.mkdir(parents=True, exist_ok=True)
    (paths.EXPORT / "quality_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[cache] quality_stats.json -> {paths.EXPORT / 'quality_stats.json'}")

    # ================================================================ squash quality vectors
    def _q_sketch(i):
        edge = sk_raw["edge"][i]
        return np.array([
            float(np.clip(sk_raw["det"][i], 0, 1)),
            _sigmoid(_z(sk_raw["norm"][i], s_norm_m, s_norm_s)),
            float(1.0 - min(1.0, abs(edge - s_edge_m) / (s_edge_m + 1e-6))),
            float(np.clip(sk_raw["flip"][i], 0, 1)),
        ], dtype=np.float32)

    def _q_cctv(i):
        if not cc_detected[i]:
            return np.full(4, np.nan, dtype=np.float32)
        return np.array([
            float(np.clip(cc_raw["det"][i], 0, 1)),
            _sigmoid(_z(cc_raw["norm"][i], c_norm_m, c_norm_s)),
            float(np.clip(1.0 - cc_raw["occ"][i], 0, 1)),
            _sigmoid(_z(cc_raw["lap"][i], c_lap_m, c_lap_s)),
        ], dtype=np.float32)

    sk_q = np.stack([_q_sketch(i) for i in range(len(sk_id))]).astype(np.float32)
    cc_q = np.stack([_q_cctv(i) for i in range(len(cc_id))]).astype(np.float32)

    # ================================================================ save cache
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        gallery_emb=gallery_emb.astype(np.float32), gallery_ids=np.array(gallery_keys),
        sk_emb=np.stack(sk_emb).astype(np.float32), sk_q=sk_q,
        sk_id=np.array(sk_id), sk_split=np.array(sk_split),
        cc_emb=np.stack(cc_emb).astype(np.float32), cc_q=cc_q,
        cc_id=np.array(cc_id), cc_split=np.array(cc_split), cc_cell=np.array(cc_cell),
        cc_method=np.array(cc_method), cc_detected=np.array(cc_detected),
        sketch_run=sketch_run, cctv_run=cctv_run,
    )
    print(f"[cache] DONE -> {out_path}")
    print(f"[cache]   gallery {gallery_emb.shape[0]}  sketch {len(sk_id)}  "
          f"cctv {len(cc_id)} (train {int((cc_split_a=='train').sum())}, "
          f"val {int((cc_split_a=='val').sum())})")


if __name__ == "__main__":
    main()
