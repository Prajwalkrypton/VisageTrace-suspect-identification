"""
Compare two or more run directories on their best validation evaluation.

    python scripts/52_compare_runs.py runs/<run_a> runs/<run_b> [--metric val_rank1] [--out reports/compare.md]

Prints a markdown table (best epoch and the main val metrics per run) and the per-cell rank-1 at each run's best
epoch when available. Use it for every buffer-phase decision: a change ships only if it wins on validation.

Target location in repo: model/scripts/52_compare_runs.py
"""

import argparse
import json
from pathlib import Path

import pandas as pd

COLS = ["val_rank1", "val_rank3", "val_rank5", "val_mrr", "val_auc", "val_f1", "val_id_cos", "val_ssim",
        "val_lpips", "val_mask_iou", "train_rank1"]


def best_row(run, metric):
    ep = pd.read_csv(Path(run) / "epochs.csv")
    ep = ep[ep[metric].notna()]
    key = ep[metric] + 1e-3 * ep.get("val_id_cos", 0).fillna(0)
    return ep.loc[key.idxmax()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--metric", default="val_rank1")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows, cells = [], {}
    for r in a.runs:
        b = best_row(r, a.metric)
        rows.append({"run": Path(r).name, "best_epoch": int(b["epoch"]),
                     **{c: round(float(b[c]), 4) for c in COLS if c in b and pd.notna(b[c])}})
        ev = Path(r) / "eval" / f"epoch_{int(b['epoch']):04d}.json"
        if ev.exists():
            pc = json.loads(ev.read_text()).get("per_cell_rank1")
            if pc:
                cells[Path(r).name] = pc
    df = pd.DataFrame(rows)
    md = ["## Best validation epoch per run", "", df.to_markdown(index=False)]
    if cells:
        md += ["", "## Per-cell rank-1 at best epoch", "", pd.DataFrame(cells).round(3).to_markdown()]
    text = "\n".join(md)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
