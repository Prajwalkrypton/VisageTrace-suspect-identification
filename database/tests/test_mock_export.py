"""
D1.1 validation: verify shapes, unit norms, and CSV columns of the mock export.
Run from repo root: DATABASE_URL=... database/.venv/bin/pytest database/tests/test_mock_export.py -q
"""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

EXPORT = Path(__file__).resolve().parents[1] / "seed" / "mock_export"
PHOTOS = Path(__file__).resolve().parents[1] / "seed" / "placeholder_photos"


def test_placeholder_photos_count_and_size():
    pngs = list(PHOTOS.glob("s-*.png"))
    assert len(pngs) == 188, f"expected 188 PNGs, got {len(pngs)}"
    import cv2
    for p in pngs[:5]:
        img = cv2.imread(str(p))
        assert img is not None
        assert img.shape == (256, 256, 3), f"{p.name} wrong shape {img.shape}"


def test_manifest_fields():
    manifest = json.loads((EXPORT / "manifest.json").read_text())
    assert "model_version" in manifest
    assert manifest["embed_dim"] == 512
    assert manifest["gallery_count"] == 188
    assert manifest["mode"] == "mock"


def test_calibration_json():
    cal = json.loads((EXPORT / "calibration.json").read_text())
    assert "temperature" in cal
    assert "threshold" in cal
    assert 0 < cal["temperature"] < 1
    assert 0 < cal["threshold"] < 1


def test_fusion_json():
    fusion = json.loads((EXPORT / "fusion.json").read_text())
    assert "method" in fusion


def test_subjects_csv_columns_and_count():
    with open(EXPORT / "gallery" / "subjects.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 188
    required = {"subject_code", "display_name", "split", "photo_file"}
    assert required.issubset(rows[0].keys()), f"Missing columns: {required - rows[0].keys()}"
    codes = [r["subject_code"] for r in rows]
    assert codes[0] == "s-001"
    assert codes[-1] == "s-188"


def test_subjects_csv_splits():
    with open(EXPORT / "gallery" / "subjects.csv") as fh:
        rows = list(csv.DictReader(fh))
    splits = [r["split"] for r in rows]
    train_count = splits.count("train")
    val_count = splits.count("val")
    test_count = splits.count("test")
    assert train_count == 76, f"Expected 76 train, got {train_count}"
    assert val_count == 12, f"Expected 12 val, got {val_count}"
    assert test_count == 100, f"Expected 100 test, got {test_count}"


def test_embeddings_shape_and_unit_norm():
    emb = np.load(EXPORT / "gallery" / "embeddings.npy")
    assert emb.shape == (188, 512), f"Expected (188, 512), got {emb.shape}"
    assert emb.dtype == np.float32
    norms = np.linalg.norm(emb, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3), (
        f"Embeddings not unit-norm: min={norms.min():.4f}, max={norms.max():.4f}"
    )
