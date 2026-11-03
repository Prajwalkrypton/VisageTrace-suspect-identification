"""
scripts/43_export.py  --  Build model/export/ (Phase 4, M4.3).

Writes the export directory exactly as docs/master_phase_0/material/contracts/export_format.md
specifies, so database/seed/seed_from_export.py and RealPipeline.from_export_dir() can both
consume it:

  export/
    manifest.json
    weights/{g_sketch_ema.pth, g_deocc_ema.pth, fusion_gate.pth}
    fusion.json  calibration.json  quality_stats.json
    gallery/{subjects.csv, embeddings.npy}   (all 188 aligned photos)

The sketch/CCTV runs are the ones recorded in export/quality_stats.json (written by
scripts/40_embed_cache.py), so the exported generators match the cached fusion embeddings.
Validation: reloads RealPipeline from the export dir, re-embeds 5 gallery photos and checks
cosine with the exported rows > 0.999.

Run from model/:
    python scripts/43_export.py
"""

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from visagetrace import paths
from visagetrace.recog.arcface import ArcFaceONNX
from visagetrace.train.common import load_pairs_df

IST = timezone(timedelta(hours=5, minutes=30))


def _run_model_cfg(run_id: str) -> dict:
    cfg = yaml.safe_load((paths.RUNS / run_id / "config.yaml").read_text(encoding="utf-8"))
    return cfg["model"]


def _export_generator(run_id: str, keys: list[str], out_path: Path) -> dict:
    """Save {G_ema, model_cfg} from a run's best EMA checkpoint. Returns the model cfg."""
    mc = _run_model_cfg(run_id)
    ckpt = torch.load(paths.RUNS / run_id / "checkpoints" / "best_ema.pth",
                      map_location="cpu", weights_only=False)
    cfg = {k: mc[k] for k in keys if k in mc}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"G_ema": ckpt["G_ema"], "model_cfg": cfg}, out_path)
    return cfg


def _next_revision(export_dir: Path, date_str: str) -> int:
    """r<N>: 1 unless an existing manifest already used today's date with a real version."""
    mf = export_dir / "manifest.json"
    if mf.exists():
        try:
            prev = json.loads(mf.read_text(encoding="utf-8"))
            v = str(prev.get("model_version", ""))
            if v.startswith(f"vt-{date_str}-r"):
                return int(v.rsplit("-r", 1)[1]) + 1
        except (ValueError, KeyError):
            pass
    return 1


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the model export directory (M4.3).")
    ap.add_argument("--export-dir", default=str(paths.EXPORT))
    args = ap.parse_args()
    export_dir = Path(args.export_dir)

    # ---- which runs produced the shipped fusion embeddings
    qstats = json.loads((export_dir / "quality_stats.json").read_text(encoding="utf-8"))
    sketch_run = qstats["sketch_run"]
    cctv_run = qstats["cctv_run"]
    fusion_json = json.loads((export_dir / "fusion.json").read_text(encoding="utf-8"))
    print(f"[export] sketch run {sketch_run}  |  cctv run {cctv_run}  |  fusion {fusion_json['method']}")

    # ---- weights
    sk_cfg = _export_generator(sketch_run, ["nf", "depth", "attn_res", "gated", "dropout"],
                               export_dir / "weights" / "g_sketch_ema.pth")
    dc_cfg = _export_generator(cctv_run, ["nf", "mask_nf"],
                               export_dir / "weights" / "g_deocc_ema.pth")
    if fusion_json.get("method") == "gate":
        src_gate = export_dir / "fusion_gate.pth"
        if not src_gate.exists():
            src_gate = paths.RUNS / "20261103-1048_M4_fusion" / "checkpoints" / "fusion_gate.pth"
        shutil.copyfile(src_gate, export_dir / "weights" / "fusion_gate.pth")
        print(f"[export] gate weights -> weights/fusion_gate.pth (from {src_gate.name})")
    print(f"[export] generators saved (sketch cfg {sk_cfg}, deocc cfg {dc_cfg})")

    # ---- calibration.json in the contract shape {temperature, threshold, far, ece, t_at_bound}
    cal_src = json.loads((export_dir / "calibration.json").read_text(encoding="utf-8"))
    T = float(cal_src["temperature"])
    cal_out = {
        "temperature": T,
        "threshold": float(cal_src["threshold"]),
        "far": float(cal_src.get("far", 0.01)),
        "ece": float(cal_src["ece"]),
        "t_at_bound": bool(T <= 0.0101 or T >= 0.9999),
    }
    (export_dir / "calibration.json").write_text(json.dumps(cal_out, indent=2), encoding="utf-8")
    print(f"[export] calibration.json (contract shape): {cal_out}")

    # ---- gallery: ALL 188 aligned photos
    template = json.loads(paths.TEMPLATE.read_text(encoding="utf-8"))
    arcface = ArcFaceONNX(paths.ARCFACE, arcface_matrix=template["arcface_112_matrix"])
    pairs_df = load_pairs_df(paths.PROCESSED / "pairs.csv")
    splits = json.loads((paths.SPLITS / "splits.json").read_text(encoding="utf-8"))
    split_of = {}
    for sp in ("train", "val", "test"):
        for k in splits[sp]:
            split_of[k] = sp

    keys = sorted(pairs_df.keys())
    assert len(keys) == 188, f"expected 188 photos, found {len(keys)}"

    import cv2
    imgs = [cv2.imread(str(pairs_df[k]["photo_aligned"])) for k in keys]
    emb, _ = arcface.embed_canonical(imgs, flip_tta=True)
    emb = (emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float32)

    gallery_dir = export_dir / "gallery"
    gallery_dir.mkdir(parents=True, exist_ok=True)
    np.save(gallery_dir / "embeddings.npy", emb)
    with open(gallery_dir / "subjects.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["subject_code", "display_name", "split", "photo_file", "sex"])
        for i, k in enumerate(keys, start=1):
            sex = str(pairs_df[k].get("sex", "")).strip().lower()
            sex = "female" if sex.startswith("f") else "male"
            w.writerow([k, f"Subject {i}", split_of.get(k, "unknown"), f"{k}.png", sex])
    print(f"[export] gallery: {len(keys)} photos  embeddings {emb.shape} -> gallery/")

    # ---- manifest.json
    date_str = datetime.now(IST).strftime("%Y.%m.%d")
    rev = _next_revision(export_dir, date_str)
    model_version = f"vt-{date_str}-r{rev}"

    fusion_summary = json.loads(
        (paths.RUNS / "20261103-1048_M4_fusion" / "summary.json").read_text(encoding="utf-8"))
    gate_res = fusion_summary["results"]["F3 gate"]
    manifest = {
        "model_version": model_version,
        "mode": "real",
        "created_at": datetime.now(IST).isoformat(),
        "recognizer": "arcface_w600k_r50",
        "embed_dim": 512,
        "canonical_template": "../dataset/processed/canonical_template.json",
        "pretrained_dir": "weights/pretrained",
        "gfpgan_weight": 0.5,
        "nets": {"sketch": sk_cfg, "deocc": dc_cfg},
        "runs": {"gan_sketch": sketch_run, "gan_cctv": cctv_run, "fusion": fusion_summary["run_id"]},
        "val_metrics": {
            "fused_rank1": float(gate_res["rank1"]),
            "fused_rank3": float(gate_res["rank3"]),
            "fused_auc": float(gate_res["auc"]),
        },
        "gallery_count": len(keys),
        "photo_root_hint": "../dataset/processed/aligned/photos",
    }
    (export_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[export] manifest.json  model_version={model_version}  val_metrics={manifest['val_metrics']}")

    # ---- validation: reload RealPipeline and re-embed 5 gallery photos
    from visagetrace.inference import RealPipeline
    pipe = RealPipeline.from_export_dir(export_dir=export_dir, device="cuda")
    rng = np.random.default_rng(42)
    probe_idx = sorted(rng.choice(len(keys), size=5, replace=False).tolist())
    worst = 1.0
    for i in probe_idx:
        photo = cv2.imread(str(pairs_df[keys[i]]["photo_aligned"]))
        e, _ = pipe.embed_gallery_photo(photo)
        cos = float(np.dot(e, emb[i]))
        worst = min(worst, cos)
        print(f"[export]   reload cosine[{keys[i]}] = {cos:.6f}")
    assert worst > 0.999, f"reload mismatch: worst cosine {worst:.6f} <= 0.999"
    print(f"[export] VALIDATION PASS  worst reload cosine {worst:.6f} > 0.999")
    print(f"[export] DONE -> {export_dir}  ({model_version})")


if __name__ == "__main__":
    main()
