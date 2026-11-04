"""
M5.2 Ablations: collect existing rows and optionally launch short training runs.

Rows A1/A3/B1-B3/C1-C6 come from existing reports (no training).
Row A2 requires a new ~40-min run (GAN 1.0 without identity/InfoNCE losses).
Rows B4 and E1 are 'only if time' and require --run-b4 / --run-e1 flags.

Usage (run from model/):
  python scripts/51_ablations.py                  # existing rows only
  python scripts/51_ablations.py --run-a2         # also run A2 (~40 min)
  python scripts/51_ablations.py --run-b4         # also run B4 (~50 min, only-if-time)
  python scripts/51_ablations.py --run-a2 --run-b4
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import FuncFormatter
import yaml

ROOT = pathlib.Path(__file__).parent.parent
RUNS_DIR = ROOT / "runs"
REPORTS = ROOT / "reports"
CONFIGS = ROOT / "configs"
OUT_DIR = REPORTS / "ablations"

VAL_FINAL = REPORTS / "val_final" / "summary.json"
BASELINES = REPORTS / "baselines" / "summary.json"
RUNS_MD = RUNS_DIR / "RUNS.md"

# ── helpers ──────────────────────────────────────────────────────────────────

def _load_json(p: pathlib.Path) -> dict[str, Any]:
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _best_epoch(run_dir: pathlib.Path) -> dict[str, float]:
    """Return rank1/rank3/auc for the best val_rank1 epoch in epochs.csv."""
    rows = list(csv.DictReader(open(run_dir / "epochs.csv")))
    best = max(rows, key=lambda r: (float(r["val_rank1"]), float(r["val_auc"])))
    return {
        "rank1": float(best["val_rank1"]),
        "rank3": float(best["val_rank3"]),
        "auc": float(best["val_auc"]),
        "best_epoch": int(best["epoch"]),
    }


def _find_run(tag: str) -> pathlib.Path | None:
    """Find the most recent run directory whose name contains tag."""
    matches = sorted(RUNS_DIR.glob(f"*{tag}*"))
    return matches[-1] if matches else None


def _sys(vf: dict, key: str) -> dict[str, float]:
    s = vf["systems"][key]
    return {"rank1": s["rank1"], "rank3": s["rank3"], "auc": s["auc"]}


# ── ablation run launchers ────────────────────────────────────────────────────

def _train_a2(dry_run: bool = False) -> dict[str, float]:
    """GAN 1.0 without identity/InfoNCE losses (w_id_max=0, w_nce=0)."""
    existing = _find_run("M5_abl_a2")
    if existing:
        print(f"  [A2] using existing run {existing.name}")
        return _best_epoch(existing)

    base_cfg = yaml.safe_load((CONFIGS / "gan_sketch.yaml").read_text(encoding="utf-8"))
    base_cfg["loss"]["w_id_max"] = 0.0
    base_cfg["loss"]["w_nce"] = 0.0
    base_cfg["finetune"]["max_epochs"] = 100

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", dir=CONFIGS, delete=False, encoding="utf-8"
    ) as tmp:
        yaml.dump(base_cfg, tmp, default_flow_style=False)
        tmp_path = pathlib.Path(tmp.name)

    cmd = [
        sys.executable, "scripts/20_train_sketch.py",
        "--config", str(tmp_path.relative_to(ROOT)),
        "--stage", "finetune",
        "--max-epochs", "100",
        "--eval-every", "5",
        "--name", "M5_abl_a2",
    ]
    print(f"  [A2] launching: {' '.join(cmd)}")
    if dry_run:
        tmp_path.unlink(missing_ok=True)
        return {"rank1": float("nan"), "rank3": float("nan"), "auc": float("nan"), "best_epoch": -1}

    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT)
    tmp_path.unlink(missing_ok=True)
    elapsed = (time.time() - t0) / 60
    if proc.returncode != 0:
        raise RuntimeError(f"A2 training failed (exit {proc.returncode})")
    print(f"  [A2] finished in {elapsed:.1f} min")

    run = _find_run("M5_abl_a2")
    assert run, "A2 run dir not found after training"
    result = _best_epoch(run)
    _append_runs_md(run.name, "M5", int(result["best_epoch"]), result["rank1"],
                    "M5.2 A2 ablation (w_id_max=0 w_nce=0)")
    return result


def _prepare_raw_canonical(raw_canon: pathlib.Path) -> None:
    """
    Build dataset/cctv_canonical_raw/ by warping raw CCTV inputs to canonical
    using the stored affine M matrices — no GFPGAN step.

    Mirrors the directory structure expected by DeoccDataset:
        {split}/restored/    (train rows)
        {split}/mask/        (train rows — copied from original)
        {split}/restored_infer/  (all rows)
        {split}/mask_infer/      (all rows — copied from original)
    """
    import csv as _csv
    import json as _json
    import numpy as _np
    import cv2 as _cv2
    from pathlib import PureWindowsPath

    CCTV_CANON = ROOT.parent / "dataset" / "cctv_canonical"
    CCTV_DIR = ROOT.parent / "dataset" / "cctv"
    manifest = list(_csv.DictReader(open(CCTV_CANON / "manifest_canonical.csv")))

    SIZE = 256

    def _warp(inp_path: pathlib.Path, M: _np.ndarray) -> _np.ndarray:
        img = _cv2.imread(str(inp_path))
        if img is None:
            raise FileNotFoundError(inp_path)
        return _cv2.warpAffine(img, M, (SIZE, SIZE), flags=_cv2.INTER_LINEAR,
                               borderMode=_cv2.BORDER_REPLICATE)

    processed = 0
    for row in manifest:
        split = row["split"]
        fname = pathlib.Path(PureWindowsPath(row["restored_path"] or row["restored_infer_path"])).name

        inp_path = CCTV_DIR / split / "input" / fname

        # restored (train rows)
        if row["restored_path"] and row["M"]:
            M = _np.array(_json.loads(row["M"]), dtype=_np.float64)
            out = raw_canon / split / "restored" / fname
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists():
                warped = _warp(inp_path, M)
                _cv2.imwrite(str(out), warped)

        # restored_infer (all rows) — use M if available, else identity warp
        if row["restored_infer_path"]:
            M_infer = (
                _np.array(_json.loads(row["M"]), dtype=_np.float64)
                if row["M"]
                else _np.eye(2, 3, dtype=_np.float64)
            )
            # For val/test rows M may be empty; fall back to centre-crop warp
            if not row["M"]:
                M_infer[0, 2] = 0.0
                M_infer[1, 2] = 0.0
            out_inf = raw_canon / split / "restored_infer" / fname
            out_inf.parent.mkdir(parents=True, exist_ok=True)
            if not out_inf.exists():
                warped = _warp(inp_path, M_infer)
                _cv2.imwrite(str(out_inf), warped)

        processed += 1
        if processed % 200 == 0:
            print(f"    raw_canonical: {processed}/{len(manifest)}")

    # Copy masks from original (synthesis masks, independent of restoration)
    import shutil as _shutil
    for split in ("train", "val", "test"):
        for subdir in ("mask", "mask_infer"):
            src = CCTV_CANON / split / subdir
            dst = raw_canon / split / subdir
            if src.exists() and not dst.exists():
                _shutil.copytree(src, dst)

    print(f"  [B4] raw_canonical ready: {raw_canon}  ({processed} rows)")


def _train_b4() -> dict[str, float]:
    """GAN 2.0 using raw canonical CCTV as condition (no GFPGAN restoration)."""
    existing = _find_run("M5_abl_b4")
    if existing:
        print(f"  [B4] using existing run {existing.name}")
        return _best_epoch(existing)

    raw_canon = ROOT.parent / "dataset" / "cctv_canonical_raw"
    if not (raw_canon / "train" / "restored").exists():
        print(f"  [B4] preparing raw canonical dataset…")
        _prepare_raw_canonical(raw_canon)

    raw_canon_rel = pathlib.Path("../dataset/cctv_canonical_raw")
    base_cfg = yaml.safe_load((CONFIGS / "gan_cctv.yaml").read_text(encoding="utf-8"))
    base_cfg["data"]["canonical_dir"] = str(raw_canon_rel)
    base_cfg["train"]["epochs"] = 40
    base_cfg["train"]["lr_decay_start"] = 20
    base_cfg["eval"]["early_stop_patience"] = 4
    base_cfg["train"]["init_from"] = None  # train from scratch, no GFPGAN warmup

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", dir=CONFIGS, delete=False, encoding="utf-8"
    ) as tmp:
        yaml.dump(base_cfg, tmp, default_flow_style=False)
        tmp_path = pathlib.Path(tmp.name)

    cmd = [
        sys.executable, "scripts/30_train_deocc.py",
        "--config", str(tmp_path.relative_to(ROOT)),
        "--max-epochs", "40",
        "--eval-every", "5",
        "--name", "M5_abl_b4",
    ]
    print(f"  [B4] launching: {' '.join(cmd)}")
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT)
    tmp_path.unlink(missing_ok=True)
    elapsed = (time.time() - t0) / 60
    if proc.returncode != 0:
        raise RuntimeError(f"B4 training failed (exit {proc.returncode})")
    print(f"  [B4] finished in {elapsed:.1f} min")

    run = _find_run("M5_abl_b4")
    assert run, "B4 run dir not found after training"
    result = _best_epoch(run)
    _append_runs_md(run.name, "M5", int(result["best_epoch"]), result["rank1"],
                    "M5.2 B4 ablation (GAN2 no GFPGAN)")
    return result


def _append_runs_md(
    run_id: str, phase: str, best_epoch: int, val_rank1: float, notes: str
) -> None:
    line = f"| {run_id} | {phase} | {best_epoch} | {val_rank1:.4f} | - | - | {notes} |"
    with open(RUNS_MD, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ── row builder ───────────────────────────────────────────────────────────────

def _mk_row(
    row: str,
    description: str,
    metrics: dict[str, float],
    source: str,
    group: str,
    note: str = "",
) -> dict[str, Any]:
    return {
        "row": row,
        "description": description,
        "group": group,
        "source": source,
        "rank1": round(metrics["rank1"], 4) if metrics["rank1"] == metrics["rank1"] else None,
        "rank3": round(metrics["rank3"], 4) if metrics["rank3"] == metrics["rank3"] else None,
        "auc": round(metrics["auc"], 4) if metrics["auc"] == metrics["auc"] else None,
        "note": note,
    }


def build_rows(
    vf: dict, baselines: dict,
    run_a2: bool, run_b4: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # Oracle
    rows.append(_mk_row(
        "oracle", "GT photo → ArcFace",
        _sys(baselines, "oracle_photo"), "baselines", "reference",
    ))

    # ── Sketch branch ──
    rows.append(_mk_row(
        "A1", "raw sketch → ArcFace (no GAN)",
        _sys(vf, "raw_sketch"), "val_final:raw_sketch", "sketch",
    ))

    # A2: optional new run
    if run_a2:
        print("[A2] launching GAN 1.0 no-id/NCE ablation…")
        m = _train_a2()
    else:
        existing = _find_run("M5_abl_a2")
        if existing:
            m = _best_epoch(existing)
            print(f"  [A2] found existing run {existing.name}")
        else:
            m = {"rank1": float("nan"), "rank3": float("nan"), "auc": float("nan")}

    rows.append(_mk_row(
        "A2", "GAN 1.0 sketch w/o identity & InfoNCE losses",
        m,
        "new run (M5_abl_a2)" if not (m["rank1"] != m["rank1"]) else "NOT RUN (pass --run-a2)",
        "sketch",
        note="" if m["rank1"] == m["rank1"] else "not run",
    ))

    rows.append(_mk_row(
        "A3", "GAN 1.0 sketch full (w_id_max=5, w_nce=1)",
        _sys(vf, "gan1_sketch"), "val_final:gan1_sketch", "sketch",
    ))

    rows.append(_mk_row(
        "A4", "GAN 1.0 with pretrain vs. fine-tune only",
        {"rank1": float("nan"), "rank3": float("nan"), "auc": float("nan")},
        "skipped — M2.2 (pretrain) not run",
        "sketch",
        note="skipped",
    ))

    # ── CCTV branch ──
    rows.append(_mk_row(
        "B1", "raw CCTV → YuNet align → ArcFace",
        _sys(vf, "raw_cctv"), "val_final:raw_cctv", "cctv",
    ))
    rows.append(_mk_row(
        "B2", "GFPGAN only → ArcFace",
        _sys(vf, "gfpgan_cctv"), "val_final:gfpgan_cctv", "cctv",
    ))
    rows.append(_mk_row(
        "B3", "GFPGAN + GAN 2.0 (full, shipped)",
        _sys(vf, "gan2_cctv"), "val_final:gan2_cctv", "cctv",
    ))

    # B4: only-if-time
    if run_b4:
        print("[B4] launching GAN 2.0 no-GFPGAN ablation…")
        m4 = _train_b4()
    else:
        existing = _find_run("M5_abl_b4")
        if existing:
            m4 = _best_epoch(existing)
        else:
            m4 = {"rank1": float("nan"), "rank3": float("nan"), "auc": float("nan")}

    rows.append(_mk_row(
        "B4", "GAN 2.0 without GFPGAN (raw canonical CCTV as cond)",
        m4,
        "new run (M5_abl_b4)" if m4["rank1"] == m4["rank1"] else "NOT RUN (only-if-time, pass --run-b4)",
        "cctv",
        note="" if m4["rank1"] == m4["rank1"] else "not run (only-if-time)",
    ))

    # E1: always skipped unless a run already exists
    existing_e1 = _find_run("M5_abl_e1")
    if existing_e1:
        me1 = _best_epoch(existing_e1)
        note_e1 = ""
    else:
        me1 = {"rank1": float("nan"), "rank3": float("nan"), "auc": float("nan")}
        note_e1 = "not run (only-if-time, expect inflated — trained+eval with ArcFace; explains D-5)"
    rows.append(_mk_row(
        "E1", "GAN 1.0 with ArcFace id-loss instead of FaceNet",
        me1,
        "new run (M5_abl_e1)" if existing_e1 else "NOT RUN (only-if-time)",
        "sketch",
        note=note_e1,
    ))

    # ── Fusion comparison ──
    rows.append(_mk_row(
        "C1", "sketch branch alone (F0a = GAN1 sketch)",
        _sys(vf, "gan1_sketch"), "val_final:gan1_sketch", "fusion",
    ))
    rows.append(_mk_row(
        "C2", "CCTV branch alone (F0b = GAN2 CCTV)",
        _sys(vf, "gan2_cctv"), "val_final:gan2_cctv", "fusion",
    ))
    rows.append(_mk_row(
        "C3", "fused fixed α=0.5 (F1)",
        _sys(vf, "fused_fixed"), "val_final:fused_fixed", "fusion",
    ))
    rows.append(_mk_row(
        "C4", "fused quality-weighted (F2)",
        _sys(vf, "fused_quality"), "val_final:fused_quality", "fusion",
    ))
    rows.append(_mk_row(
        "C5", "fused gate (F3, shipped)",
        _sys(vf, "fused_gate"), "val_final:fused_gate", "fusion",
        note="shipped",
    ))
    rows.append(_mk_row(
        "C6", "fused score-level (F4)",
        _sys(vf, "fused_score"), "val_final:fused_score", "fusion",
    ))

    return rows


# ── report writers ────────────────────────────────────────────────────────────

def _pct(v: float | None) -> str:
    if v is None or v != v:  # NaN
        return "—"
    return f"{v * 100:.1f}"


def write_md(rows: list[dict], out: pathlib.Path) -> None:
    lines = [
        "# M5.2 Ablations (validation split)",
        "",
        "All rows evaluated on the 12 validation identities (96 queries for CCTV/fusion, 12 for sketch-only).",
        "Rows marked *not run* were omitted due to time constraints or missing prerequisites.",
        "",
        "| Row | Description | Rank-1 % | Rank-3 % | AUC | Note |",
        "|-----|-------------|----------|----------|-----|------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['row']} | {r['description']} | {_pct(r['rank1'])} "
            f"| {_pct(r['rank3'])} | {_pct(r['auc'])} | {r['note']} |"
        )
    lines += ["", f"Source: `{VAL_FINAL.relative_to(ROOT)}`, `{BASELINES.relative_to(ROOT)}`"]
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"  wrote {out}")


def write_png(rows: list[dict], out: pathlib.Path) -> None:
    groups = {
        "Sketch branch": [r for r in rows if r["group"] == "sketch"],
        "CCTV branch": [r for r in rows if r["group"] == "cctv"],
        "Fusion": [r for r in rows if r["group"] == "fusion"],
    }

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    metrics = [("rank1", "Rank-1"), ("rank3", "Rank-3"), ("auc", "AUC")]
    colors = {"Sketch branch": "#4C72B0", "CCTV branch": "#DD8452", "Fusion": "#55A868"}

    for ax, (metric, mlabel) in zip(axes, metrics):
        x_pos = 0
        tick_pos, tick_labels = [], []

        for group_name, group_rows in groups.items():
            for r in group_rows:
                v = r[metric]
                if v is not None and v == v:  # not NaN
                    ax.bar(x_pos, v, color=colors[group_name], alpha=0.85, width=0.7,
                       edgecolor="white")
                    ax.text(x_pos, v + 0.005, f"{v:.3f}", ha="center", va="bottom",
                            fontsize=6, rotation=90)
                else:
                    ax.bar(x_pos, 0, color="#cccccc", alpha=0.4, width=0.7,
                           edgecolor="white", linestyle="--")
                tick_pos.append(x_pos)
                tick_labels.append(r["row"])
                x_pos += 1
            x_pos += 0.5  # gap between groups

        ax.set_xticks(tick_pos)
        ax.set_xticklabels(tick_labels, fontsize=8, rotation=45, ha="right")
        ax.set_ylabel(mlabel)
        ax.set_ylim(0, 1.08)
        ax.set_title(mlabel)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
        ax.grid(axis="y", alpha=0.3)
        ax.axhline(1.0, color="grey", linestyle=":", linewidth=0.8)

    legend_patches = [
        mpatches.Patch(color=c, label=g) for g, c in colors.items()
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("VisageTrace M5.2 Ablations (validation)", fontweight="bold")
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  wrote {out}")


def write_summary_json(rows: list[dict], out: pathlib.Path) -> None:
    def _clean(r: dict) -> dict:
        return {
            k: (None if isinstance(v, float) and v != v else v)
            for k, v in r.items()
        }
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"ablations": [_clean(r) for r in rows]}, f, indent=2)
    print(f"  wrote {out}")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Collect M5.2 ablation rows and produce model/reports/ablations/.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--run-a2", action="store_true",
                    help="Launch GAN 1.0 no-id/NCE ablation (~40 min).")
    ap.add_argument("--run-b4", action="store_true",
                    help="Launch GAN 2.0 no-GFPGAN ablation (~50 min, only-if-time).")
    args = ap.parse_args()

    vf = _load_json(VAL_FINAL)
    baselines = _load_json(BASELINES)

    print("Building ablation rows…")
    rows = build_rows(vf, baselines, run_a2=args.run_a2, run_b4=args.run_b4)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_md(rows, OUT_DIR / "ablations.md")
    write_png(rows, OUT_DIR / "ablations.png")
    write_summary_json(rows, OUT_DIR / "summary.json")

    # Print the table
    print("\nAblation table:")
    print(f"{'Row':<6} {'Description':<50} {'R1%':>6} {'R3%':>6} {'AUC%':>7}  Note")
    print("-" * 90)
    prev_group = None
    for r in rows:
        if r["group"] != prev_group:
            print()
            prev_group = r["group"]
        note = f" [{r['note']}]" if r["note"] else ""
        print(
            f"{r['row']:<6} {r['description'][:49]:<50} "
            f"{_pct(r['rank1']):>6} {_pct(r['rank3']):>6} {_pct(r['auc']):>7} {note}"
        )

    missing = [r["row"] for r in rows if r["rank1"] is None or (isinstance(r["rank1"], float) and r["rank1"] != r["rank1"])]
    if missing:
        print(f"\nRows without numbers (not run): {', '.join(missing)}")
        if "A2" in missing:
            print("  to fill A2: python scripts/51_ablations.py --run-a2  (~40 min)")
        if "B4" in missing:
            print("  to fill B4: python scripts/51_ablations.py --run-b4  (~50 min)")
    else:
        print("\nAll rows have numbers.")

    print(f"\nOutputs: {OUT_DIR}/ablations.{{md,png,summary.json}}")


if __name__ == "__main__":
    main()
