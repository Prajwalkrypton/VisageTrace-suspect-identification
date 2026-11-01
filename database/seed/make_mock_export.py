"""
Create placeholder gallery photos and a mock model export in the contract format, so the database, backend and
frontend can work without the real dataset or model.

    python seed/make_mock_export.py --n 188 --out seed/mock_export --photos seed/placeholder_photos

Writes:
  seed/placeholder_photos/s-001.png ... (256x256 drawn faces, distinct per subject, no real people)
  seed/mock_export/{manifest.json, calibration.json, fusion.json, gallery/subjects.csv, gallery/embeddings.npy}
Embeddings come from MockPipeline.embed_gallery_photo so they match what the backend's mock pipeline produces.

Target location: database/seed/make_mock_export.py
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]


def draw_face(i, size=256):
    rng = np.random.default_rng(1000 + i)
    bg = rng.integers(170, 225)
    img = np.full((size, size, 3), bg, np.uint8)
    skin = tuple(int(v) for v in rng.integers([90, 120, 160], [150, 175, 225]))
    hair = tuple(int(v) for v in rng.integers(10, 90, 3))
    cx, cy = size // 2 + int(rng.integers(-6, 7)), size // 2 + 8
    fw, fh = int(rng.integers(62, 78)), int(rng.integers(80, 96))
    cv2.ellipse(img, (cx, cy - fh // 2), (fw + 8, int(fh * 0.7)), 0, 180, 360, hair, -1)
    cv2.ellipse(img, (cx, cy), (fw, fh), 0, 0, 360, skin, -1)
    ex, ey = int(fw * 0.42), cy - int(fh * 0.18)
    for sx in (-1, 1):
        cv2.ellipse(img, (cx + sx * ex, ey), (9, 5), 0, 0, 360, (245, 245, 245), -1)
        cv2.circle(img, (cx + sx * ex, ey), 3, (40, 30, 20), -1)
        cv2.line(img, (cx + sx * ex - 11, ey - 12), (cx + sx * ex + 11, ey - 14 + int(rng.integers(-3, 4))), hair, 3)
    cv2.line(img, (cx, ey + 6), (cx - 4, cy + int(fh * 0.25)), tuple(int(c * 0.8) for c in skin), 2)
    mw = int(rng.integers(16, 26))
    cv2.ellipse(img, (cx, cy + int(fh * 0.5)), (mw, 6), 0, 0, 180, (60, 60, 150), 2)
    cv2.putText(img, f"s-{i + 1:03d}", (8, size - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=188)
    ap.add_argument("--out", default=str(Path(__file__).parent / "mock_export"))
    ap.add_argument("--photos", default=str(Path(__file__).parent / "placeholder_photos"))
    a = ap.parse_args()

    sys.path.insert(0, str(REPO / "model"))
    from visagetrace.interface import MockPipeline, MODEL_VERSION_MOCK

    pipe = MockPipeline(delay_ms=0)
    photos, out = Path(a.photos), Path(a.out)
    photos.mkdir(parents=True, exist_ok=True)
    (out / "gallery").mkdir(parents=True, exist_ok=True)
    rows, embs = [], []
    for i in range(a.n):
        code = f"s-{i + 1:03d}"
        img = draw_face(i)
        cv2.imwrite(str(photos / f"{code}.png"), img)
        e, _ = pipe.embed_gallery_photo(img)
        embs.append(e)
        split = "train" if i < round(a.n * 76 / 188) else ("val" if i < round(a.n * 88 / 188) else "test")
        rows.append({"subject_code": code, "display_name": f"Subject {i + 1:03d}", "split": split,
                     "photo_file": f"{code}.png", "sex": "f" if i % 2 == 0 else "m"})
    with open(out / "gallery" / "subjects.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.save(out / "gallery" / "embeddings.npy", np.stack(embs).astype(np.float32))
    (out / "manifest.json").write_text(json.dumps({
        "model_version": MODEL_VERSION_MOCK, "mode": "mock", "recognizer": "mock", "embed_dim": 512,
        "gallery_count": a.n, "photo_root_hint": str(photos)}, indent=2))
    (out / "calibration.json").write_text(json.dumps({"temperature": 0.05, "threshold": 0.30, "far": 0.01}, indent=2))
    (out / "fusion.json").write_text(json.dumps({"method": "gate"}, indent=2))
    print(f"wrote {a.n} placeholder photos to {photos} and a mock export to {out}")


if __name__ == "__main__":
    main()
