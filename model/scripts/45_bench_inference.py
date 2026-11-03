"""
scripts/45_bench_inference.py  --  Inference latency benchmark (Phase 4, M4.3).

Runs 20 full queries (validation identities only, both inputs present) through RealPipeline
and reports mean and p95 milliseconds per stage and for the total, plus peak VRAM, into
model/reports/inference_bench.md. Target: total under 2 s per query.

Validation identities only, so nothing is measured or decided on the test split.

Run from model/ with the project venv:
    .venv/Scripts/python scripts/45_bench_inference.py
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import numpy as np

from visagetrace import paths
from visagetrace.interface import STAGE_KEYS
from visagetrace.train.common import load_pairs_df


def _p(a: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(a, dtype=np.float64), q)) if a else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark RealPipeline latency (M4.3).")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()

    import torch
    from visagetrace.inference import RealPipeline
    import cv2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = RealPipeline.from_export_dir(export_dir=paths.EXPORT, device=device)

    pairs_df = load_pairs_df(paths.PROCESSED / "pairs.csv")
    splits = json.loads((paths.SPLITS / "splits.json").read_text(encoding="utf-8"))
    val_keys = sorted(splits["val"])

    # one val CCTV input per identity (none/clean), falling back to any val cell
    cc_input: dict = {}
    with open(paths.CCTV / "cctv_manifest.csv", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] != "val":
                continue
            cc_input.setdefault(row["identity"], {})[row["cell"]] = row["input"]

    # build the 20-query list (cycle through the 12 val people)
    queries = []
    i = 0
    while len(queries) < args.n:
        key = val_keys[i % len(val_keys)]
        i += 1
        cells = cc_input.get(key)
        if not cells:
            continue
        cell = cells.get("1") or next(iter(cells.values()))
        sketch = cv2.imread(str(pairs_df[key]["sketch_aligned"]))
        cctv = cv2.imread(str(paths.CCTV / cell.replace("\\", "/")))
        if sketch is None or cctv is None:
            continue
        queries.append((key, sketch, cctv))

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    per_stage: dict = {}
    branch_times: dict = {"sketch_branch": [], "cctv_branch": [], "fusion": []}
    totals = []
    for key, sketch, cctv in queries:
        out = pipe.identify(sketch, cctv, fusion="auto")
        totals.append(out.timings_ms["total"])
        for k in branch_times:
            if k in out.timings_ms:
                branch_times[k].append(out.timings_ms[k])
        for st in out.stages:
            per_stage.setdefault(st.key, []).append(st.ms)

    vram_peak = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0

    # ---- report
    lines = [
        "# Inference latency benchmark (M4.3)",
        "",
        f"Device: **{device}**  |  queries: {len(queries)} (validation identities, both inputs)  "
        f"|  model: `{pipe.model_version}`",
        f"Peak VRAM: **{vram_peak:.3f} GB**",
        "",
        "Note: ArcFace runs on the onnxruntime CPU provider on this machine "
        "(CUDAExecutionProvider needs cublasLt64_13.dll); GPU ArcFace would lower these numbers.",
        "",
        "## Per-stage (ms)",
        "",
        "| Stage | mean | p95 |",
        "|---|---|---|",
    ]
    for key, _ in STAGE_KEYS:
        if key in per_stage:
            lines.append(f"| {key} | {np.mean(per_stage[key]):.1f} | {_p(per_stage[key], 95):.1f} |")

    lines += [
        "",
        "## Per-branch and total (ms)",
        "",
        "| Segment | mean | p95 |",
        "|---|---|---|",
    ]
    for k in ("sketch_branch", "cctv_branch", "fusion"):
        if branch_times[k]:
            lines.append(f"| {k} | {np.mean(branch_times[k]):.1f} | {_p(branch_times[k], 95):.1f} |")
    lines.append(f"| **total** | **{np.mean(totals):.1f}** | **{_p(totals, 95):.1f}** |")

    mean_total, p95_total = float(np.mean(totals)), _p(totals, 95)
    target_ok = p95_total < 2000.0
    lines += [
        "",
        f"## Target: total < 2000 ms per query",
        "",
        f"- mean total = **{mean_total:.1f} ms**",
        f"- p95 total  = **{p95_total:.1f} ms**",
        f"- **{'PASS' if target_ok else 'FAIL'}** (p95 {'<' if target_ok else '>='} 2000 ms)",
    ]

    out_path = paths.REPORTS / "inference_bench.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"[bench] {len(queries)} queries on {device}")
    print(f"[bench] mean total = {mean_total:.1f} ms  |  p95 total = {p95_total:.1f} ms  "
          f"|  peak VRAM {vram_peak:.3f} GB")
    print(f"[bench] target (<2000 ms p95): {'PASS' if target_ok else 'FAIL'}")
    print(f"[bench] report -> {out_path}")


if __name__ == "__main__":
    main()
