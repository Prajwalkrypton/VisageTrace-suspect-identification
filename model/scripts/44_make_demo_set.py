"""
scripts/44_make_demo_set.py  --  Demo set for the dashboard (Phase 4, M4.3).

Picks 12 TEST identities at random (seed 7) and copies, per person:
  - the aligned sketch                      -> dataset/demo/<key>_sketch.png
  - one EASY CCTV input (none/clean or glasses/clean)
  - one HARD CCTV input (mask/degraded or both/degraded)
CCTV files are named <key>_c<cell>_<occ>_<quality>.png.

Writes dataset/demo/demo_samples.json following the DemoSample contract (media URLs under
/media/demo/, expected_subject_code = the identity key).

Copying files is permitted by CLAUDE.md rule 3 (every identity is treated identically; no
metric is computed and no choice is based on the test outputs). Run from model/:
    python scripts/44_make_demo_set.py
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

import numpy as np

from visagetrace import paths
from visagetrace.train.common import load_pairs_df

EASY_CELLS = {"1": ("none", "clean"), "5": ("glasses", "clean")}
HARD_CELLS = {"4": ("mask", "degraded"), "8": ("both", "degraded")}


def _subject_number(subjects_csv: Path) -> dict:
    """subject_code -> display_name, from the exported gallery (so demo titles match)."""
    out = {}
    if subjects_csv.exists():
        with open(subjects_csv, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                out[row["subject_code"]] = row["display_name"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the demo set (M4.3).")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n", type=int, default=12)
    args = ap.parse_args()

    demo_dir = paths.DEMO
    demo_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads((paths.SPLITS / "splits.json").read_text(encoding="utf-8"))
    test_keys = sorted(splits["test"])
    pairs_df = load_pairs_df(paths.PROCESSED / "pairs.csv")
    names = _subject_number(paths.EXPORT / "gallery" / "subjects.csv")

    rng = np.random.default_rng(args.seed)
    chosen = sorted(rng.choice(test_keys, size=min(args.n, len(test_keys)), replace=False).tolist())

    # index CCTV test inputs by (identity, cell)
    by_key_cell: dict = {}
    with open(paths.CCTV / "cctv_manifest.csv", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] != "test":
                continue
            by_key_cell[(row["identity"], row["cell"])] = row

    samples = []
    for i, key in enumerate(chosen, start=1):
        # sketch
        sk_src = Path(pairs_df[key]["sketch_aligned"])
        sk_dst = demo_dir / f"{key}_sketch.png"
        shutil.copyfile(sk_src, sk_dst)

        # pick one easy + one hard cell that exist for this identity
        easy_opts = [c for c in EASY_CELLS if (key, c) in by_key_cell]
        hard_opts = [c for c in HARD_CELLS if (key, c) in by_key_cell]
        easy_cell = easy_opts[int(rng.integers(len(easy_opts)))] if easy_opts else None
        hard_cell = hard_opts[int(rng.integers(len(hard_opts)))] if hard_opts else None

        title_name = names.get(key, f"Subject {i}")

        for cell, table in ((easy_cell, EASY_CELLS), (hard_cell, HARD_CELLS)):
            if cell is None:
                continue
            occ, qual = table[cell]
            row = by_key_cell[(key, cell)]
            src = paths.CCTV / row["input"].replace("\\", "/")
            fname = f"{key}_c{cell}_{occ}_{qual}.png"
            shutil.copyfile(src, demo_dir / fname)
            samples.append({
                "id": f"demo-{i:02d}-{'easy' if table is EASY_CELLS else 'hard'}",
                "title": f"{title_name}, {occ}/{qual}",
                "sketch_url": f"/media/demo/{key}_sketch.png",
                "cctv_url": f"/media/demo/{fname}",
                "condition": f"{occ}/{qual}",
                "expected_subject_code": key,
            })

    (demo_dir / "demo_samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    n_img = len(list(demo_dir.glob("*.png")))
    print(f"[demo] {len(chosen)} identities, {len(samples)} samples, {n_img} images -> {demo_dir}")
    print(f"[demo] demo_samples.json: {len(samples)} entries")
    for s in samples[:4]:
        print(f"[demo]   {s['id']}: {s['title']}  sketch={Path(s['sketch_url']).name}  cctv={Path(s['cctv_url']).name}")


if __name__ == "__main__":
    main()
