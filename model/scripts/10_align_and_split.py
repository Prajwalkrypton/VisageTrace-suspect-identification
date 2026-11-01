"""
Align raw photos and sketches to the canonical 256x256 frame; create identity splits.

Steps (from docs/model/phase_1_data/context/01_alignment_and_splits.md):
  1. Detect landmarks on every squared raw photo (YuNet); fallback = median landmarks.
  2. Compute and save canonical template.
  3. Warp each photo to template space.
  4. Warp each sketch with its photo's transform; retry low-overlap pairs with sketch-own YuNet.
  5. QC overlay sheet and histogram -> dataset/processed/qc/ and model/reports/data/.
  6. Write dataset/processed/pairs.csv.
  7. Stratified split 76/12/100 (seed 42) -> dataset/splits/.

Run from inside model/:
    python scripts/10_align_and_split.py [--dry-run]
"""

import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")
matplotlib.rcParams.update({"font.size": 9, "figure.dpi": 120})

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visagetrace.data.align import (
    YuNet,
    canonical_template,
    edge_overlap,
    save_template,
    similarity,
    to_square,
    warp,
)
from visagetrace.paths import DATASET, PROCESSED, RAW, REPORTS, SPLITS, TEMPLATE, YUNET

SEED = 42
ALIGNED_PHOTOS  = PROCESSED / "aligned" / "photos"
ALIGNED_SKETCHES = PROCESSED / "aligned" / "sketches"
QC_DIR = PROCESSED / "qc"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _read_bgr(p: Path) -> np.ndarray:
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot read {p}")
    return img


def _key_sex(key: str) -> str:
    return "female" if key.startswith("f") else "male"


def _overlay_sheet(pairs: list[dict[str, Any]], title: str, out_path: Path) -> None:
    """Draw 4-column grid: photo | sketch | aligned_photo | edge overlay."""
    n = len(pairs)
    fig, axes = plt.subplots(n, 4, figsize=(12, 3 * n + 0.5))
    if n == 1:
        axes = axes[None, :]
    col_titles = ["Photo (sq)", "Sketch (sq)", "Aligned photo", "Sketch edges on photo"]
    for ci, ct in enumerate(col_titles):
        axes[0][ci].set_title(ct, fontsize=7)
    for row, p in enumerate(pairs):
        photo_aligned = cv2.imread(str(p["photo_aligned_path"]), cv2.IMREAD_COLOR)
        sketch_aligned_gray = cv2.imread(str(p["sketch_aligned_path"]), cv2.IMREAD_GRAYSCALE)
        edges = cv2.Canny(sketch_aligned_gray, 30, 90)
        overlay = photo_aligned.copy()
        overlay[edges > 0] = [0, 0, 220]  # BGR red

        axes[row][0].imshow(cv2.cvtColor(p["photo_sq"], cv2.COLOR_BGR2RGB))
        axes[row][0].set_ylabel(f"{p['key']}\noverlap={p['overlap']:.3f}", fontsize=6)
        axes[row][1].imshow(cv2.cvtColor(p["sketch_sq"], cv2.COLOR_BGR2RGB))
        axes[row][2].imshow(cv2.cvtColor(photo_aligned, cv2.COLOR_BGR2RGB))
        axes[row][3].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        for ci in range(4):
            axes[row][ci].axis("off")

    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _overlap_histogram(overlaps: list[float], p5: float, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(overlaps, bins=40, color="steelblue", alpha=0.8)
    ax.axvline(p5, color="red", linestyle="--", label=f"p5 = {p5:.3f}")
    ax.set_xlabel("Edge-overlap IoU")
    ax.set_ylabel("Pair count")
    ax.set_title("Sketch-photo edge overlap distribution after alignment")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# step 7: splits
# ---------------------------------------------------------------------------

def _make_splits(keys: list[str]) -> dict[str, list[str]]:
    females = sorted(k for k in keys if _key_sex(k) == "female")
    males   = sorted(k for k in keys if _key_sex(k) == "male")
    rng = random.Random(SEED)
    rng.shuffle(females)
    rng.shuffle(males)

    n = len(keys)               # 188
    n_test  = round(len(females) * 100 / n), round(len(males) * 100 / n)
    n_val   = round(len(females) * 12  / n), round(len(males) * 12  / n)

    # Exact counts: ensure total = 76/12/100
    nf_test, nm_test = n_test
    nf_val,  nm_val  = n_val
    # Clamp so totals are exact
    if nf_test + nm_test != 100:
        nm_test = 100 - nf_test
    if nf_val + nm_val != 12:
        nm_val = 12 - nf_val

    f_test, f_rem = females[:nf_test], females[nf_test:]
    f_val,  f_train = f_rem[:nf_val], f_rem[nf_val:]
    m_test, m_rem = males[:nm_test], males[nm_test:]
    m_val,  m_train = m_rem[:nm_val], m_rem[nm_val:]

    return {
        "train": sorted(f_train + m_train),
        "val":   sorted(f_val   + m_val),
        "test":  sorted(f_test  + m_test),
    }


def _splits_md(splits: dict[str, list[str]]) -> str:
    lines = ["# Identity splits\n\n",
             "Seed 42. Stratified by sex (f/m prefix). Sizes: 76 train / 12 val / 100 test.\n\n",
             "| Split | n | female | male | f% |\n",
             "|---|---|---|---|---|\n"]
    for name in ("train", "val", "test"):
        ks = splits[name]
        nf = sum(1 for k in ks if _key_sex(k) == "female")
        nm = len(ks) - nf
        lines.append(f"| {name} | {len(ks)} | {nf} | {nm} | {100*nf/len(ks):.1f} |\n")
    lines.append("\n## Keys\n\n")
    for name in ("train", "val", "test"):
        lines.append(f"### {name}\n")
        lines.append(", ".join(splits[name]) + "\n\n")
    return "".join(lines)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(dry_run: bool = False) -> int:
    for d in (PROCESSED, ALIGNED_PHOTOS, ALIGNED_SKETCHES, QC_DIR, SPLITS):
        d.mkdir(parents=True, exist_ok=True)
    (REPORTS / "data").mkdir(parents=True, exist_ok=True)

    photos  = sorted((RAW / "photos").glob("*.jpg"))
    sketches = sorted((RAW / "sketches").glob("*.jpg"))
    sketch_map = {p.stem: p for p in sketches}
    print(f"Raw: {len(photos)} photos, {len(sketches)} sketches")

    yunet = YuNet(YUNET, size=256)

    # -----------------------------------------------------------------------
    # step 1 — detect landmarks on squared photos
    # -----------------------------------------------------------------------
    photo_info: dict[str, dict] = {}
    good_pts: list[np.ndarray] = []
    fallback_photos: list[str] = []

    for ph in photos:
        key = ph.stem
        img = _read_bgr(ph)
        sq, _ = to_square(img, 256)
        pts, score = yunet.points(sq)
        if pts is not None:
            good_pts.append(pts)
            photo_info[key] = {"sq": sq, "pts": pts, "score": score, "method": "yunet", "raw": ph}
        else:
            photo_info[key] = {"sq": sq, "pts": None, "score": 0.5, "method": "fallback", "raw": ph}
            fallback_photos.append(key)

    median_pts = canonical_template(good_pts)
    for key in fallback_photos:
        photo_info[key]["pts"] = median_pts

    print(f"Step 1: {len(good_pts)} detected, {len(fallback_photos)} fallback photos: {fallback_photos or 'none'}")

    if dry_run:
        print("(dry-run) stopping after step 1.")
        return 0

    # -----------------------------------------------------------------------
    # step 2 — canonical template
    # -----------------------------------------------------------------------
    all_pts = [photo_info[k]["pts"] for k in sorted(photo_info)]
    template = canonical_template(all_pts)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    save_template(TEMPLATE, template)
    print(f"Step 2: template saved → {TEMPLATE}")

    # -----------------------------------------------------------------------
    # step 3 — align photos
    # -----------------------------------------------------------------------
    for key, info in photo_info.items():
        M = similarity(info["pts"], template)
        info["M"] = M
        aligned = warp(info["sq"], M)
        cv2.imwrite(str(ALIGNED_PHOTOS / f"{key}.png"), aligned)

    print(f"Step 3: {len(photo_info)} aligned photos written")

    # -----------------------------------------------------------------------
    # step 4 — align sketches with photo transform; retry low-overlap pairs
    # -----------------------------------------------------------------------
    sketch_info: dict[str, dict] = {}
    for ph in photos:
        key = ph.stem
        sk_path = sketch_map.get(key)
        if sk_path is None:
            print(f"  WARNING: no sketch for {key}")
            continue
        sk_img = _read_bgr(sk_path)
        sk_sq, _ = to_square(sk_img, 256)
        M_photo = photo_info[key]["M"]
        sk_aligned = warp(sk_sq, M_photo)

        photo_aligned_bgr = cv2.imread(str(ALIGNED_PHOTOS / f"{key}.png"), cv2.IMREAD_COLOR)
        photo_gray = cv2.cvtColor(photo_aligned_bgr, cv2.COLOR_BGR2GRAY)
        sk_gray = cv2.cvtColor(sk_aligned, cv2.COLOR_BGR2GRAY)
        overlap = edge_overlap(photo_gray, sk_gray)

        sk_pts, sk_score = yunet.points(sk_sq)
        sketch_info[key] = {
            "sq": sk_sq, "aligned": sk_aligned, "overlap": overlap,
            "method": "photo_transform", "score": sk_score or 0.0,
            "raw": sk_path, "sk_pts": sk_pts,
        }

    overlaps = [v["overlap"] for v in sketch_info.values()]
    p5 = float(np.percentile(overlaps, 5))
    print(f"Step 4: p5 overlap = {p5:.4f}")

    sk_fallback: list[str] = []
    sk_retry_improved: list[str] = []
    for key, info in sketch_info.items():
        if info["overlap"] < p5 and info["sk_pts"] is not None:
            M_sk = similarity(info["sk_pts"], template)
            sk_aligned_new = warp(info["sq"], M_sk)
            photo_gray = cv2.cvtColor(
                cv2.imread(str(ALIGNED_PHOTOS / f"{key}.png"), cv2.IMREAD_COLOR),
                cv2.COLOR_BGR2GRAY,
            )
            sk_gray_new = cv2.cvtColor(sk_aligned_new, cv2.COLOR_BGR2GRAY)
            overlap_new = edge_overlap(photo_gray, sk_gray_new)
            if overlap_new > info["overlap"]:
                info["aligned"] = sk_aligned_new
                info["overlap"] = overlap_new
                info["method"] = "sketch_yunet"
                sk_retry_improved.append(key)
            sk_fallback.append(key)

    print(f"  Low-overlap pairs (< p5): {len(sk_fallback)}; re-aligned improved: {sk_retry_improved or 'none'}")

    for key, info in sketch_info.items():
        sk_gray_final = cv2.cvtColor(info["aligned"], cv2.COLOR_BGR2GRAY)
        cv2.imwrite(str(ALIGNED_SKETCHES / f"{key}.png"), sk_gray_final)

    print(f"  {len(sketch_info)} aligned sketches written (greyscale)")

    # -----------------------------------------------------------------------
    # eye-centre std on aligned photos
    # -----------------------------------------------------------------------
    eye_coords: list[np.ndarray] = []
    for ph in photos:
        key = ph.stem
        aligned_bgr = cv2.imread(str(ALIGNED_PHOTOS / f"{key}.png"), cv2.IMREAD_COLOR)
        pts, _ = yunet.points(aligned_bgr)
        if pts is not None:
            eye_coords.append(pts[:2])  # (2, 2): [eye_l, eye_r]
    if eye_coords:
        all_eyes = np.stack(eye_coords)    # (N, 2, 2)
        # Compute std per eye separately, then average — avoids inter-eye distance inflating the number
        left_std  = all_eyes[:, 0, :].std(axis=0)   # (2,): x-std, y-std of left eye
        right_std = all_eyes[:, 1, :].std(axis=0)   # (2,): x-std, y-std of right eye
        eye_std = float(np.concatenate([left_std, right_std]).mean())
        n_det = len(eye_coords)
        print(f"\nEye-centre std after alignment: {eye_std:.4f} px "
              f"(mean of left/right × x/y stds, n={n_det} detected out of {len(photos)})")
        print(f"  Left eye  mean pos: {all_eyes[:,0,:].mean(axis=0).round(2)}, std: {left_std.round(3)}")
        print(f"  Right eye mean pos: {all_eyes[:,1,:].mean(axis=0).round(2)}, std: {right_std.round(3)}")
    else:
        eye_std = -1.0
        print("Eye-centre std: could not compute (no YuNet detections on aligned photos)")

    # -----------------------------------------------------------------------
    # step 5 — QC sheets
    # -----------------------------------------------------------------------
    rng = random.Random(SEED)
    all_keys = sorted(photo_info)

    # 16 random pairs
    random_keys = rng.sample(all_keys, min(16, len(all_keys)))
    random_pairs = [{
        "key": k, "overlap": sketch_info[k]["overlap"],
        "photo_sq": photo_info[k]["sq"], "sketch_sq": sketch_info[k]["sq"],
        "photo_aligned_path": ALIGNED_PHOTOS / f"{k}.png",
        "sketch_aligned_path": ALIGNED_SKETCHES / f"{k}.png",
    } for k in random_keys]
    _overlay_sheet(random_pairs, "16 random pairs — aligned (sketch edges in red)", QC_DIR / "random_pairs_overlay.png")

    # 8 lowest-overlap pairs
    sorted_by_overlap = sorted(all_keys, key=lambda k: sketch_info[k]["overlap"])
    low_keys = sorted_by_overlap[:8]
    low_pairs = [{
        "key": k, "overlap": sketch_info[k]["overlap"],
        "photo_sq": photo_info[k]["sq"], "sketch_sq": sketch_info[k]["sq"],
        "photo_aligned_path": ALIGNED_PHOTOS / f"{k}.png",
        "sketch_aligned_path": ALIGNED_SKETCHES / f"{k}.png",
    } for k in low_keys]
    _overlay_sheet(low_pairs, "8 lowest-overlap pairs", QC_DIR / "lowest_overlap.png")

    final_overlaps = [sketch_info[k]["overlap"] for k in all_keys]
    _overlap_histogram(final_overlaps, p5, QC_DIR / "overlap_histogram.png")
    print(f"Step 5: QC sheets written to {QC_DIR}")

    # Copy to model/reports/data/
    shutil.copy2(QC_DIR / "random_pairs_overlay.png", REPORTS / "data" / "alignment_random_pairs_overlay.png")
    shutil.copy2(QC_DIR / "lowest_overlap.png",       REPORTS / "data" / "alignment_lowest_overlap.png")
    shutil.copy2(QC_DIR / "overlap_histogram.png",    REPORTS / "data" / "alignment_overlap_histogram.png")
    print(f"       Copies in model/reports/data/")

    # -----------------------------------------------------------------------
    # step 6 — pairs.csv
    # -----------------------------------------------------------------------
    pairs_rows = []
    for key in sorted(photo_info):
        pi = photo_info[key]
        si = sketch_info[key]
        pairs_rows.append({
            "key":              key,
            "sex":              _key_sex(key),
            "photo_raw":        str(pi["raw"]),
            "sketch_raw":       str(si["raw"]),
            "photo_aligned":    str(ALIGNED_PHOTOS  / f"{key}.png"),
            "sketch_aligned":   str(ALIGNED_SKETCHES / f"{key}.png"),
            "photo_det_score":  round(float(pi["score"]), 4),
            "sketch_det_score": round(float(si["score"]), 4),
            "align_method_photo":  pi["method"],
            "align_method_sketch": si["method"],
            "edge_overlap":        round(float(si["overlap"]), 6),
        })
    fieldnames = list(pairs_rows[0].keys())
    with open(PROCESSED / "pairs.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(pairs_rows)
    print(f"Step 6: pairs.csv written ({len(pairs_rows)} rows)")

    # -----------------------------------------------------------------------
    # step 7 — splits
    # -----------------------------------------------------------------------
    splits = _make_splits(all_keys)
    assert len(splits["train"]) == 76, f"train={len(splits['train'])}"
    assert len(splits["val"])   == 12, f"val={len(splits['val'])}"
    assert len(splits["test"])  == 100, f"test={len(splits['test'])}"
    # Disjoint check
    assert not (set(splits["train"]) & set(splits["val"]))
    assert not (set(splits["train"]) & set(splits["test"]))
    assert not (set(splits["val"])   & set(splits["test"]))

    (SPLITS).mkdir(parents=True, exist_ok=True)
    (SPLITS / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    (SPLITS / "splits.md").write_text(_splits_md(splits), encoding="utf-8")

    # Sex-ratio check
    for name in ("train", "val", "test"):
        ks = splits[name]
        nf = sum(1 for k in ks if _key_sex(k) == "female")
        f_pct = 100 * nf / len(ks)
        print(f"  {name}: n={len(ks)}, female={nf} ({f_pct:.1f}%)")
    print(f"Step 7: splits.json + splits.md written")

    # -----------------------------------------------------------------------
    # summary
    # -----------------------------------------------------------------------
    print(f"\n=== M1.1 summary ===")
    print(f"Aligned photos:     {len(list(ALIGNED_PHOTOS.glob('*.png')))}")
    print(f"Aligned sketches:   {len(list(ALIGNED_SKETCHES.glob('*.png')))}")
    print(f"Fallback photos:    {len(fallback_photos)}  {fallback_photos or ''}")
    print(f"Fallback sketches below p5: {len(sk_fallback)}  improved by retry: {len(sk_retry_improved)}")
    print(f"Overlap p5={p5:.4f}  p25={np.percentile(final_overlaps,25):.4f}  "
          f"p50={np.percentile(final_overlaps,50):.4f}  p75={np.percentile(final_overlaps,75):.4f}  "
          f"p95={np.percentile(final_overlaps,95):.4f}")
    print(f"Eye-centre std:     {eye_std:.4f} px (per-eye, mean of x/y)")
    print(f"Splits: train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align raw CUHK images and create identity splits.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    sys.exit(main(dry_run=args.dry_run))
