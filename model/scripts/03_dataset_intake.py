"""
Dataset intake: move CUHK photos and sketches into dataset/raw/, build inventory.csv, lock the directory.

Run from inside model/:
    python scripts/03_dataset_intake.py --dry-run
    python scripts/03_dataset_intake.py
"""

import argparse
import csv
import hashlib
import os
import re
import shutil
import stat
import sys
from pathlib import Path
from typing import NamedTuple

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visagetrace.paths import DATASET, RAW

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
_IGNORE_DIRS = {"raw", "processed", "splits", "cctv", "cctv_canonical", "external", "demo", "sanity_real"}

# Spec regex (?i)([fm])\d?-(\d{3})-(\d{2}) collapses f1-NNN and f-NNN to the same
# key when their numbers overlap, producing 44 duplicates in this 188-person subset.
# Fix: treat F2/M2 sketch prefixes as the base f/m set; preserve f1/m1 as distinct.
_RE_F2 = re.compile(r"(?i)^([fm])2-(\d{3})-(\d{2})")    # F2-NNN / M2-NNN → f-NNN
_RE_F1 = re.compile(r"(?i)^([fm]1)-(\d{3})-(\d{2})")    # f1-NNN / m1-NNN → f1-NNN
_RE_F0 = re.compile(r"(?i)^([fm])-(\d{3})-(\d{2})")     # f-NNN  / m-NNN  → f-NNN


class FileRecord(NamedTuple):
    original: Path
    key: str
    kind: str   # "photo" or "sketch"
    ext: str
    width: int
    height: int
    channels: int
    bytes: int
    sha256: str


def _extract_key(name: str) -> str | None:
    for pat, keep_digit in ((_RE_F2, False), (_RE_F1, True), (_RE_F0, False)):
        m = pat.match(name)
        if m is not None:
            prefix = m.group(1).lower() if keep_digit else m.group(1)[0].lower()
            return f"{prefix}-{m.group(2)}-{m.group(3)}"
    return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _image_dims(path: Path) -> tuple[int, int, int]:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cv2 could not read {path}")
    if img.ndim == 2:
        h, w, ch = img.shape[0], img.shape[1], 1
    else:
        h, w, ch = img.shape[0], img.shape[1], img.shape[2]
    return w, h, ch


def _collect_sources(dataset: Path) -> tuple[list[Path], list[Path]]:
    """Return (photo_files, sketch_files) from dataset/."""
    photos: list[Path] = []
    sketches: list[Path] = []
    for child in sorted(dataset.iterdir()):
        if not child.is_dir():
            if child.suffix.lower() in _IMAGE_EXTS:
                photos.append(child)
            continue
        if child.name.lower() in _IGNORE_DIRS or child.name.lower().startswith("cctv"):
            continue
        is_sketch = "sketch" in child.name.lower()
        bucket = sketches if is_sketch else photos
        for f in sorted(child.rglob("*")):
            if f.is_file() and f.suffix.lower() in _IMAGE_EXTS:
                bucket.append(f)
    return photos, sketches


def _build_records(files: list[Path], kind: str) -> tuple[dict[str, FileRecord], list[str]]:
    records: dict[str, FileRecord] = {}
    orphans: list[str] = []
    for f in files:
        key = _extract_key(f.name)
        if key is None:
            orphans.append(f.name)
            continue
        if key in records:
            orphans.append(f"DUPLICATE {kind} key {key}: {f.name} vs {records[key].original.name}")
            continue
        w, h, ch = _image_dims(f)
        records[key] = FileRecord(
            original=f,
            key=key,
            kind=kind,
            ext=f.suffix.lower(),
            width=w,
            height=h,
            channels=ch,
            bytes=f.stat().st_size,
            sha256=_sha256(f),
        )
    return records, orphans


def _make_readonly(root: Path) -> None:
    for p in root.rglob("*"):
        if p.is_file():
            p.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
    root.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    for sub in root.iterdir():
        if sub.is_dir():
            sub.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def main(dry_run: bool = False) -> int:
    photo_files, sketch_files = _collect_sources(DATASET)
    print(f"Source scan: {len(photo_files)} photo files, {len(sketch_files)} sketch files")

    print("Reading photo metadata …")
    photo_map, photo_orphans = _build_records(photo_files, "photo")
    print("Reading sketch metadata …")
    sketch_map, sketch_orphans = _build_records(sketch_files, "sketch")

    all_orphans = photo_orphans + sketch_orphans
    paired_keys = sorted(set(photo_map) & set(sketch_map))
    photo_only = sorted(set(photo_map) - set(sketch_map))
    sketch_only = sorted(set(sketch_map) - set(photo_map))

    print(f"\nPhoto keys:  {len(photo_map)}  (orphans: {len(photo_orphans)})")
    print(f"Sketch keys: {len(sketch_map)}  (orphans: {len(sketch_orphans)})")
    print(f"Paired keys: {len(paired_keys)}")
    print(f"Photo-only:  {len(photo_only)}")
    print(f"Sketch-only: {len(sketch_only)}")

    print("\n5 example triples (photo_name, sketch_name, key):")
    for k in paired_keys[:5]:
        print(f"  {photo_map[k].original.name:<30}  {sketch_map[k].original.name:<35}  {k}")

    if all_orphans or photo_only or sketch_only or len(photo_map) != 188 or len(sketch_map) != 188:
        print("\nFAIL — pairing errors detected:")
        for o in all_orphans[:20]:
            print(f"  orphan: {o}")
        for k in photo_only[:10]:
            print(f"  photo with no sketch: {k}")
        for k in sketch_only[:10]:
            print(f"  sketch with no photo: {k}")
        return 1

    print(f"\nAll checks PASS: 188/188 pairs, 0 orphans, 0 duplicates.")

    if dry_run:
        print("(dry-run) stopping here — re-run without --dry-run to move files.")
        return 0

    raw_photos = RAW / "photos"
    raw_sketches = RAW / "sketches"
    raw_photos.mkdir(parents=True, exist_ok=True)
    raw_sketches.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for k in sorted(paired_keys):
        for rec, dst_dir in ((photo_map[k], raw_photos), (sketch_map[k], raw_sketches)):
            dst = dst_dir / f"{rec.key}{rec.ext}"
            shutil.move(str(rec.original), dst)
            rows.append({
                "original": str(rec.original),
                "new_path": str(dst),
                "key": rec.key,
                "kind": rec.kind,
                "width": rec.width,
                "height": rec.height,
                "channels": rec.channels,
                "bytes": rec.bytes,
                "sha256": rec.sha256,
            })

    inventory_path = RAW / "inventory.csv"
    with open(inventory_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["original", "new_path", "key", "kind", "width", "height", "channels", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)

    _make_readonly(RAW)
    print(f"\nMoved 376 files → {RAW}")
    print(f"Inventory written: {inventory_path}")
    print("dataset/raw/ locked read-only.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Move CUHK dataset into dataset/raw/ with inventory.")
    parser.add_argument("--dry-run", action="store_true", help="Show counts and 5 triples without moving.")
    args = parser.parse_args()
    sys.exit(main(dry_run=args.dry_run))
