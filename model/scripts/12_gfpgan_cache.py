"""
GFPGAN restore + canonical unwarp cache for the synthetic CCTV set.

GFPGAN v1.4 is frozen, so run it once over every CCTV input and cache:
  enhanced/        full-frame restore in CCTV geometry (UI stage cctv_enhanced)
  restored/, mask/ TRAIN rows only: teacher path via inv(H_total) + alignment jitter,
                   pixel-aligned to the aligned photo target (GAN 2.0 training input)
  restored_infer/, mask_infer/  EVERY row: inference path via detected landmarks

Writes dataset/cctv_canonical/manifest_canonical.csv.

Run from inside model/ (GFPGAN downloads helper weights into ./gfpgan/weights):
    python scripts/12_gfpgan_cache.py --limit 20
    python scripts/12_gfpgan_cache.py                      # all 2,112 rows
    python scripts/12_gfpgan_cache.py --split val
"""

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visagetrace.data.align import YuNet
from visagetrace.paths import CCTV, CCTV_CANON, GFPGAN, PROCESSED, TEMPLATE, YUNET
from visagetrace.restore.gfpgan import Restorer, cctv_to_canonical

SIZE = 256
SEED = 42
SUBDIRS = ("enhanced", "restored", "mask", "restored_infer", "mask_infer")


def _load_manifest() -> list[dict]:
    with open(CCTV / "cctv_manifest.csv", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _select_rows(rows: list[dict], limit: int | None, split: str | None) -> list[dict]:
    if split:
        rows = [r for r in rows if r["split"] == split]
    if not limit:
        return rows
    # Round-robin by cell so a small --limit spans mixed occlusions and both train/eval splits.
    by_cell: dict = defaultdict(list)
    for r in rows:
        by_cell[(r["occlusion"], r["quality"])].append(r)
    for v in by_cell.values():
        v.sort(key=lambda r: (r["split"] != "train", r["identity"]))  # train first for the eye-error check
    picked: list[dict] = []
    cells = list(by_cell.values())
    i = 0
    while len(picked) < limit and any(cells):
        bucket = cells[i % len(cells)]
        if bucket:
            picked.append(bucket.pop(0))
        i += 1
        if i % len(cells) == 0 and not any(cells):
            break
    return picked[:limit]


def _jitter_matrix(rng: random.Random, size: int = SIZE) -> np.ndarray:
    """3x3 affine imitating detector error: shift up to +/-3 px, rotation +/-3 deg."""
    ang = rng.uniform(-3, 3)
    dx, dy = rng.uniform(-3, 3), rng.uniform(-3, 3)
    A = cv2.getRotationMatrix2D((size / 2, size / 2), ang, 1.0)
    A[:, 2] += (dx, dy)
    return np.vstack([A, [0, 0, 1]]).astype(np.float64)


def _eye_error(img_bgr: np.ndarray, template_pts: np.ndarray, yunet: YuNet) -> float | None:
    """Mean L2 distance of detected eye centres to the two template eye points."""
    pts, _ = yunet.points(img_bgr)
    if pts is None:
        return None
    d_l = float(np.linalg.norm(pts[0] - template_pts[0]))
    d_r = float(np.linalg.norm(pts[1] - template_pts[1]))
    return (d_l + d_r) / 2


def main() -> int:
    ap = argparse.ArgumentParser(description="GFPGAN restore + canonical unwarp cache.")
    ap.add_argument("--limit", type=int, default=None, help="process only N rows (mixed cells) for a trial")
    ap.add_argument("--split", choices=["train", "val", "test"], default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    template = json.loads(TEMPLATE.read_text())
    template_pts = np.asarray(template["points"], np.float32)

    rows_all = _load_manifest()
    rows = _select_rows(rows_all, args.limit, args.split)
    print(f"Manifest rows: {len(rows_all)}; processing {len(rows)}"
          f"{f' (limit {args.limit})' if args.limit else ''}"
          f"{f' (split {args.split})' if args.split else ''}")

    for split in ("train", "val", "test"):
        for sub in SUBDIRS:
            (CCTV_CANON / split / sub).mkdir(parents=True, exist_ok=True)

    print("Loading GFPGAN v1.4 + YuNet ...")
    restorer = Restorer(GFPGAN, device=args.device, weight=0.5)
    yunet = YuNet(YUNET, size=SIZE)

    out_rows: list[dict] = []
    det_by_cell: dict = defaultdict(lambda: [0, 0])       # (split, occ, qual) -> [detected, total]
    method_mix: dict = defaultdict(int)
    train_eye_errors: list[float] = []

    t0 = time.time()
    for row in tqdm(rows, desc="GFPGAN cache", unit="img"):
        split, name = row["split"], Path(row["input"]).name
        bgr = cv2.imread(str(CCTV / row["input"]), cv2.IMREAD_COLOR)
        occ_mask = cv2.imread(str(CCTV / row["occ_mask"]), cv2.IMREAD_GRAYSCALE)
        dark = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean() < 70

        # --- inference path (every row): detected landmarks, not H_total ---
        inf = cctv_to_canonical(bgr, restorer, yunet, template_pts, size=SIZE)

        # --- enhanced frame (step 1): restore of the RAW CCTV input ---
        if inf is not None and not dark:
            enhanced = inf["enhanced_full"]                 # == restore(bgr) when not dark
        else:
            enhanced = restorer.restore(bgr).image          # dark rows / no-face: separate raw restore
        enh_path = CCTV_CANON / split / "enhanced" / name
        cv2.imwrite(str(enh_path), enhanced)

        rec = dict(row)
        rec["enhanced_path"] = str(enh_path.relative_to(CCTV_CANON))

        if inf is not None:
            ri_path = CCTV_CANON / split / "restored_infer" / name
            mi_path = CCTV_CANON / split / "mask_infer" / name
            cv2.imwrite(str(ri_path), inf["canonical"])
            mask_infer = cv2.warpAffine(occ_mask, inf["M"], (SIZE, SIZE), flags=cv2.INTER_NEAREST)
            cv2.imwrite(str(mi_path), mask_infer)
            rec.update({
                "restored_infer_path": str(ri_path.relative_to(CCTV_CANON)),
                "mask_infer_path": str(mi_path.relative_to(CCTV_CANON)),
                "method": inf["method"],
                "det_conf": round(float(inf["det_conf"]), 4),
                "detected": True,
                "gfpgan_face_found": bool(inf["gfpgan_face_found"]),
                "M": json.dumps(np.asarray(inf["M"], float).round(6).tolist()),
            })
        else:
            rec.update({
                "restored_infer_path": "", "mask_infer_path": "",
                "method": "none", "det_conf": 0.0, "detected": False,
                "gfpgan_face_found": False, "M": "",
            })

        if split in ("train", "val"):
            cell = (split, row["occlusion"], row["quality"])
            det_by_cell[cell][1] += 1
            if inf is not None:
                det_by_cell[cell][0] += 1
        method_mix[rec["method"]] += 1

        # --- training teacher path (TRAIN rows only): inv(H_total) + jitter ---
        if split == "train":
            params = json.loads(row["params"])
            H_total = np.asarray(params["H_total"], np.float64)
            Hinv = np.linalg.inv(H_total)
            rng = random.Random(int(row["seed"]))
            Hj = _jitter_matrix(rng) @ Hinv
            restored_train = cv2.warpPerspective(enhanced, Hj, (SIZE, SIZE), flags=cv2.INTER_LINEAR,
                                                 borderMode=cv2.BORDER_REFLECT101)
            mask_train = cv2.warpPerspective(occ_mask, Hj, (SIZE, SIZE), flags=cv2.INTER_NEAREST,
                                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            rt_path = CCTV_CANON / split / "restored" / name
            mt_path = CCTV_CANON / split / "mask" / name
            cv2.imwrite(str(rt_path), restored_train)
            cv2.imwrite(str(mt_path), mask_train)
            rec["restored_path"] = str(rt_path.relative_to(CCTV_CANON))
            rec["mask_path"] = str(mt_path.relative_to(CCTV_CANON))
            rec["target_path"] = str((PROCESSED / "aligned" / "photos" / f"{row['identity']}.png"))
            err = _eye_error(restored_train, template_pts, yunet)
            if err is not None:
                train_eye_errors.append(err)
        else:
            rec["restored_path"] = ""
            rec["mask_path"] = ""
            rec["target_path"] = ""

        out_rows.append(rec)

    minutes = (time.time() - t0) / 60
    print(f"\nProcessed {len(out_rows)} rows in {minutes:.1f} min "
          f"({60 * minutes / max(len(out_rows), 1):.2f} s/row)")

    # Write manifest_canonical.csv (full run only; a trial would be a partial manifest)
    if not args.limit and not args.split:
        fieldnames = list(out_rows[0].keys())
        with open(CCTV_CANON / "manifest_canonical.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=fieldnames)
            wr.writeheader()
            wr.writerows(out_rows)
        print(f"Wrote {CCTV_CANON / 'manifest_canonical.csv'} ({len(out_rows)} rows)")

    # Eye-position error (train, inference-geometry check on the teacher path)
    if train_eye_errors:
        print(f"\nMean eye-position error (unwarped train vs template): "
              f"{np.mean(train_eye_errors):.2f} px  "
              f"(median {np.median(train_eye_errors):.2f}, n={len(train_eye_errors)})")

    # Detection rate per cell (train + val), inference path
    print("\nDetection rate per cell (inference path, train + val):")
    overall_det = overall_tot = 0
    for cell in sorted(det_by_cell):
        det, tot = det_by_cell[cell]
        overall_det += det
        overall_tot += tot
        print(f"  {cell[0]:5s} {cell[1]:8s} {cell[2]:8s}  {det}/{tot} = {100*det/max(tot,1):.1f}%")
    if overall_tot:
        print(f"  OVERALL (train+val): {overall_det}/{overall_tot} = {100*overall_det/overall_tot:.1f}%")

    print("\nMethod mix (all processed rows):")
    for m in ("gfpgan_retinaface", "yunet_restored", "yunet_clahe_x2", "none"):
        print(f"  {m:18s} {method_mix.get(m, 0)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
