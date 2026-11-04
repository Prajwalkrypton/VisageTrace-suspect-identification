"""
scripts/50_diagnose.py  --  Buffer-phase decision tree (Phase 5, M5.1).

Reads model/reports/val_final/summary.json (M4.2) plus the best-epoch train/val rank-1 of the
shipped GAN runs, prints every decision-tree input (per-system and per-cell validation rank-1,
gaps, detection rates, ECE), then evaluates the decision tree in
docs/model/phase_5_buffer_finetune/context/01_buffer_plan.md and prints the FIRST applicable
branch with its prescribed action and budget.

Validation only; never reads the test split.

Run from model/ (no torch needed):
    python scripts/50_diagnose.py
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from visagetrace import paths

CELLS = ["none/clean", "none/degraded", "mask/clean", "mask/degraded",
         "glasses/clean", "glasses/degraded", "both/clean", "both/degraded"]
DEGRADED_CELLS = [c for c in CELLS if c.endswith("/degraded")]
PERSON = 1.0 / 12.0   # one val person out of 12 (sketch systems)


def _best_row(run_dir: Path, metric="val_rank1") -> dict:
    """Best epochs.csv row by metric (+1e-3*val_id_cos tie-break), as a dict of floats."""
    rows = []
    with open(run_dir / "epochs.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                rows.append({k: (float(v) if v not in ("", None) else None) for k, v in r.items()})
            except ValueError:
                continue
    rows = [r for r in rows if r.get(metric) is not None]
    if not rows:
        return {}
    return max(rows, key=lambda r: r[metric] + 1e-3 * (r.get("val_id_cos") or 0.0))


def main() -> None:
    ap = argparse.ArgumentParser(description="Buffer-phase diagnosis (M5.1).")
    ap.add_argument("--summary", default=str(paths.REPORTS / "val_final" / "summary.json"))
    ap.add_argument("--gan1-run", default="20261102-0110_M2_finetune_resume")
    ap.add_argument("--gan2-run", default="20261103-0255_M3_fix")
    args = ap.parse_args()

    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    systems = summary["systems"]
    per_cell = summary["per_cell_rank1"]
    det_rate = summary.get("detection_rate", {})
    ece = float(summary["calibration"]["ece"])

    def r1(name):
        return float(systems[name]["rank1"])

    # ---- train/val gaps from the GAN runs
    g1 = _best_row(paths.RUNS / args.gan1_run)
    g2 = _best_row(paths.RUNS / args.gan2_run)
    gan1_gap = (g1.get("train_rank1") or 0.0) - (g1.get("val_rank1") or 0.0)
    gan2_gap = (g2.get("train_rank1") or 0.0) - (g2.get("val_rank1") or 0.0)

    # ===================================================================== print inputs
    print("=" * 72)
    print("M5.1 DIAGNOSIS  (validation only, gallery 88)")
    print("=" * 72)

    print("\n-- Per-system validation rank-1 --")
    for name in ("raw_sketch", "gan1_sketch", "raw_cctv", "gfpgan_cctv", "gan2_cctv",
                 "fused_fixed", "fused_quality", "fused_score", "fused_gate"):
        if name in systems:
            print(f"   {name:16s} {r1(name):.4f}")

    print("\n-- Per-cell rank-1 (gan2_cctv vs gfpgan_cctv) --")
    print(f"   {'cell':16s} {'gan2':>7s} {'gfpgan':>7s} {'raw':>7s}  gan2<gfpgan")
    gc = per_cell.get("gan2_cctv", {})
    fc = per_cell.get("gfpgan_cctv", {})
    rc = per_cell.get("raw_cctv", {})
    n_gan2_below = 0
    for c in CELLS:
        a, b, d = gc.get(c), fc.get(c), rc.get(c)
        below = (a is not None and b is not None and a < b - 1e-9)
        n_gan2_below += int(below)
        print(f"   {c:16s} {('%.3f'%a) if a is not None else '  -  ':>7s} "
              f"{('%.3f'%b) if b is not None else '  -  ':>7s} "
              f"{('%.3f'%d) if d is not None else '  -  ':>7s}  {'YES' if below else ''}")

    # one cell > 15 pts below the mean, evaluated on the weak CCTV generator (gan2_cctv)
    gc_vals = [v for v in gc.values() if v is not None]
    gan2_mean = sum(gc_vals) / len(gc_vals) if gc_vals else 0.0
    worst_cell, worst_gap = None, 0.0
    for c in CELLS:
        if gc.get(c) is not None:
            gap = gan2_mean - gc[c]
            if gap > worst_gap:
                worst_cell, worst_gap = c, gap

    print("\n-- Gaps --")
    print(f"   gan1_sketch - raw_sketch        = {r1('gan1_sketch') - r1('raw_sketch'):+.4f}  "
          f"(1 person = {PERSON:.4f})")
    print(f"   gan2_cctv cells below gfpgan    = {n_gan2_below}")
    print(f"   gan2_cctv worst cell vs mean    = {worst_cell} ({worst_gap:+.4f} below mean {gan2_mean:.3f})")
    print(f"   GAN1 train-val rank1 gap        = {gan1_gap:+.4f}  (best epoch {int(g1.get('epoch',0))})")
    print(f"   GAN2 train-val rank1 gap        = {gan2_gap:+.4f}  (best epoch {int(g2.get('epoch',0))})")

    print("\n-- Detection rates (val) --")
    inf_path = {}      # inference detection path = GFPGAN+YuNet (gan2_cctv / gfpgan_cctv)
    for sysname in ("gan2_cctv", "gfpgan_cctv"):
        if sysname in det_rate:
            inf_path = det_rate[sysname]
            break
    raw_dr = det_rate.get("raw_cctv", {})
    print(f"   {'cell':16s} {'raw_cctv':>9s} {'inference':>10s}")
    for c in CELLS:
        rv = raw_dr.get(c)
        iv = inf_path.get(c, 1.0)   # the pipeline path (GFPGAN) detects 100% in val
        print(f"   {c:16s} {('%.3f'%rv) if rv is not None else '  -  ':>9s} {iv:>10.3f}")
    deg_inf_min = min((inf_path.get(c, 1.0) for c in DEGRADED_CELLS), default=1.0)
    print(f"   inference-path min over degraded cells = {deg_inf_min:.3f}")

    print(f"\n-- Calibration --\n   ECE = {ece:.4f}")

    # ===================================================================== decision tree
    print("\n" + "=" * 72)
    print("DECISION TREE  (first applicable branch wins)")
    print("=" * 72)

    branches = []
    # 1
    b1 = r1("gan1_sketch") <= r1("raw_sketch") + PERSON + 1e-9
    branches.append((b1, "B1", "GAN 1.0 not helping (ties/does not beat raw sketch by >1 person)",
                     "retrain GAN 1.0 from pretrain ckpt (none -> from scratch) with w_id_max 8 "
                     "and nce_start_epoch 10", "1.5 h"))
    # 2
    b2 = n_gan2_below >= 3
    branches.append((b2, "B2", f"GAN 2.0 below GFPGAN on {n_gan2_below} cells (>=3)",
                     "retrain GAN 2.0 with GAN 1.0 warm start, else deocc_enabled=false; re-run M4.1-M4.3",
                     "2 h / 20 min"))
    # 3
    b3 = worst_gap > 0.15 + 1e-9
    branches.append((b3, "B3", f"cell '{worst_cell}' {worst_gap:.3f} > 0.15 below gan2 mean",
                     "targeted GAN 2.0 fine-tune from best EMA: 20 ep, LR 5e-5, weak_cell_boost 2.0",
                     "45 min"))
    # 4
    b4 = max(gan1_gap, gan2_gap) > 0.35 + 1e-9
    branches.append((b4, "B4", f"train-val gap {max(gan1_gap, gan2_gap):+.3f} > 0.35",
                     "fine-tune 15 ep LR 2e-5, DiffAugment p 1.0, dropout kept, select by val", "30 min"))
    # 5
    b5 = deg_inf_min < 0.85
    branches.append((b5, "B5", f"inference detection {deg_inf_min:.3f} < 0.85 on degraded cells",
                     "YuNet floor 0.2 + 3x upscale retry in cctv_to_canonical; re-cache val", "20 min"))
    # 6
    b6 = ece > 0.10
    branches.append((b6, "B6", f"ECE {ece:.4f} > 0.10", "refit T with bound 0.005; check reliability", "5 min"))

    chosen = None
    for applies, tag, why, action, budget in branches:
        flag = "**APPLIES**" if applies else "no"
        print(f"   [{tag}] {flag:12s} {why}")
        if applies and chosen is None:
            chosen = (tag, why, action, budget)

    print("\n" + "-" * 72)
    if chosen is None:
        print("RESULT: everything fine -> skip to M5.2 (ablations)")
    else:
        tag, why, action, budget = chosen
        print(f"RESULT: first applicable branch = {tag}")
        print(f"   why    : {why}")
        print(f"   action : {action}")
        print(f"   budget : {budget}")
    print("-" * 72)


if __name__ == "__main__":
    main()
