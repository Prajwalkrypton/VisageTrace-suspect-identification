"""
Build model/reports/data/cctv_report.md from dataset/cctv/cctv_manifest.csv.

Produces:
  - Count table (split x cell)
  - preview.jpg copy
  - Occlusion-ratio histogram per occluder type
  - Degradation parameter histograms: face_px, blur type, noise, jpeg

Run from inside model/:
    python scripts/11b_cctv_report.py
"""

import json
import shutil
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import csv

matplotlib.use("Agg")
matplotlib.rcParams.update({"font.size": 9, "figure.dpi": 120})

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visagetrace.paths import DATASET, REPORTS

CCTV_DIR = DATASET / "cctv"
MANIFEST = CCTV_DIR / "cctv_manifest.csv"
OUT = REPORTS / "data"


def _load_manifest() -> list[dict]:
    with open(MANIFEST, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _parse_params(row: dict) -> dict:
    try:
        return json.loads(row["params"])
    except Exception:
        return {}


def fig_occ_ratio_histogram(rows: list[dict], out_path: Path) -> None:
    groups = {"none": [], "mask": [], "glasses": [], "both": []}
    for r in rows:
        occ = r["occlusion"]
        if occ in groups:
            groups[occ].append(float(r["occ_ratio"]))

    fig, axes = plt.subplots(1, 4, figsize=(14, 3), sharey=False)
    colors = {"none": "steelblue", "mask": "coral", "glasses": "seagreen", "both": "mediumpurple"}
    for ax, (occ, vals) in zip(axes, groups.items()):
        ax.hist(vals, bins=30, color=colors[occ], alpha=0.85)
        ax.set_title(f"occlusion={occ}\nn={len(vals)}, mean={np.mean(vals):.3f}")
        ax.set_xlabel("occ_ratio (fraction of pixels)")
        ax.set_ylabel("Count")
    fig.suptitle("Occlusion pixel ratio by occluder type")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def fig_degrade_params(rows: list[dict], out_path: Path) -> None:
    face_px, noise, jpeg, blur_types = [], [], [], []
    for r in rows:
        if r["quality"] != "degraded":
            continue
        p = _parse_params(r)
        deg = p.get("degrade", {})
        if "face_px" in deg:
            face_px.append(float(deg["face_px"]))
        if "noise" in deg:
            noise.append(float(deg["noise"]))
        if "jpeg" in deg:
            jpeg.append(int(deg["jpeg"]))
        if "blur" in deg:
            blur_types.append(deg["blur"].split(":")[0])   # "gauss" or "motion"

    fig, axes = plt.subplots(1, 4, figsize=(14, 3))

    axes[0].hist(face_px, bins=25, color="steelblue", alpha=0.85)
    axes[0].set_title(f"face_px (n={len(face_px)})")
    axes[0].set_xlabel("Face width in px before upscale")

    unique_blur = sorted(set(blur_types))
    counts_blur = [blur_types.count(b) for b in unique_blur]
    axes[1].bar(unique_blur, counts_blur, color=["coral", "seagreen"][:len(unique_blur)])
    axes[1].set_title(f"Blur type (n={len(blur_types)})")
    axes[1].set_xlabel("Blur type")
    axes[1].set_ylabel("Count")

    axes[2].hist(noise, bins=25, color="mediumpurple", alpha=0.85)
    axes[2].set_title(f"Noise sigma (n={len(noise)})")
    axes[2].set_xlabel("Gaussian noise std")

    axes[3].hist(jpeg, bins=range(15, 56), color="darkorange", alpha=0.85)
    axes[3].set_title(f"JPEG quality (n={len(jpeg)})")
    axes[3].set_xlabel("JPEG quality (lower = more compression)")

    fig.suptitle("Degradation parameter distributions (degraded cells only)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _count_table(rows: list[dict]) -> str:
    from collections import defaultdict
    counts: dict = defaultdict(int)
    for r in rows:
        counts[(r["split"], r["occlusion"], r["quality"])] += 1

    splits = ["train", "val", "test"]
    occs = ["none", "mask", "glasses", "both"]
    quals = ["clean", "degraded"]

    header = "| split | " + " | ".join(f"{o}/{q}" for o in occs for q in quals) + " | total |"
    sep = "|---|" + "---|" * (len(occs) * len(quals)) + "---|"
    lines = [header, sep]
    for sp in splits:
        cells = [str(counts[(sp, o, q)]) for o in occs for q in quals]
        total = sum(counts[(sp, o, q)] for o in occs for q in quals)
        lines.append("| " + sp + " | " + " | ".join(cells) + f" | {total} |")
    total_row = []
    for o in occs:
        for q in quals:
            total_row.append(str(sum(counts[(sp, o, q)] for sp in splits)))
    grand_total = sum(counts.values())
    lines.append("| **total** | " + " | ".join(total_row) + f" | {grand_total} |")
    return "\n".join(lines)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = _load_manifest()
    print(f"Loaded manifest: {len(rows)} rows")

    # Figures
    occ_hist_path    = OUT / "cctv_occ_ratio_hist.png"
    degrade_hist_path = OUT / "cctv_degrade_params.png"
    preview_dest     = OUT / "cctv_preview.jpg"

    print("Generating occlusion-ratio histogram…")
    fig_occ_ratio_histogram(rows, occ_hist_path)

    print("Generating degradation-parameter histograms…")
    fig_degrade_params(rows, degrade_hist_path)

    print("Copying preview.jpg…")
    shutil.copy2(CCTV_DIR / "preview.jpg", preview_dest)

    # Stats for the report body
    n_train = sum(1 for r in rows if r["split"] == "train")
    n_val   = sum(1 for r in rows if r["split"] == "val")
    n_test  = sum(1 for r in rows if r["split"] == "test")
    n_fail  = 0   # confirmed no failures.csv

    occ_means = {}
    for occ in ("none", "mask", "glasses", "both"):
        vals = [float(r["occ_ratio"]) for r in rows if r["occlusion"] == occ]
        occ_means[occ] = round(float(np.mean(vals)), 4) if vals else 0.0

    md_lines = [
        "# CCTV Synthetic Dataset Report\n\n",
        f"Total images: **{len(rows)}**  "
        f"(train {n_train} / val {n_val} / test {n_test})  "
        f"Failures: {n_fail}\n\n",
        "## Count table (split × cell)\n\n",
        _count_table(rows) + "\n\n",
        "## Preview (8 identities, target + 8 cells)\n\n",
        "![preview](cctv_preview.jpg)\n\n",
        "## Occlusion pixel ratio by occluder type\n\n",
        "![occ ratio histogram](cctv_occ_ratio_hist.png)\n\n",
        "| occluder | mean occ_ratio |\n|---|---|\n",
    ]
    for occ, m in occ_means.items():
        md_lines.append(f"| {occ} | {m} |\n")

    md_lines += [
        "\n## Degradation parameter distributions\n\n",
        "![degrade params](cctv_degrade_params.png)\n\n",
        "Histograms cover all degraded-quality cells. "
        "face_px is the target face width (px) in the downsampled frame before re-upscale. "
        "Blur is either Gaussian (sigma 1–3) or motion (length 5–15 px). "
        "Noise is the Gaussian noise sigma. "
        "JPEG quality ranges 20–50.\n",
    ]

    report_path = OUT / "cctv_report.md"
    report_path.write_text("".join(md_lines), encoding="utf-8")
    print(f"Report written: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
