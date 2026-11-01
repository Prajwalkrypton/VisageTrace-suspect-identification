"""
M2.1 tests: SketchPhotoDataset shapes, ranges, augmentation consistency, bank_idx, split purity.

Run from model/:
  pytest tests/test_sketch_data.py -v
"""

import json
import random

import numpy as np
import pytest
import torch
from PIL import Image

from visagetrace import paths
from visagetrace.data.datasets import SketchPhotoDataset

_PAIRS = paths.PROCESSED / "pairs.csv"
_SPLITS = paths.SPLITS / "splits.json"

pytestmark = pytest.mark.skipif(
    not _PAIRS.exists(),
    reason="processed dataset absent; run M1.1 first",
)


@pytest.fixture(scope="module")
def train_ds():
    return SketchPhotoDataset(_PAIRS, _SPLITS, split="train", augment=False)


@pytest.fixture(scope="module")
def train_aug_ds():
    return SketchPhotoDataset(_PAIRS, _SPLITS, split="train", augment=True)


# ---------------------------------------------------------------- shape and range

def test_shapes(train_ds):
    item = train_ds[0]
    assert item["cond"].shape == (1, 256, 256), f"cond shape {item['cond'].shape}"
    assert item["target"].shape == (3, 256, 256), f"target shape {item['target'].shape}"
    assert item["bank_idx"].dtype == torch.int64
    assert isinstance(item["identity"], str)


def test_value_range(train_ds):
    for i in range(min(5, len(train_ds))):
        item = train_ds[i]
        assert float(item["cond"].min()) >= -1.0 - 1e-5
        assert float(item["cond"].max()) <= 1.0 + 1e-5
        assert float(item["target"].min()) >= -1.0 - 1e-5
        assert float(item["target"].max()) <= 1.0 + 1e-5


def test_dtype(train_ds):
    item = train_ds[0]
    assert item["cond"].dtype == torch.float32
    assert item["target"].dtype == torch.float32


# ---------------------------------------------------------------- bank_idx

def test_bank_idx_matches_sorted_train_keys(train_ds):
    with open(_SPLITS) as fh:
        splits = json.load(fh)
    train_keys_sorted = sorted(splits["train"])
    expected_map = {k: i for i, k in enumerate(train_keys_sorted)}

    for item in train_ds.items:
        k = item["key"]
        got = train_ds._bank_key_to_idx.get(k, -1)
        assert got == expected_map.get(k, -1), f"bank_idx mismatch for key {k}: {got} vs {expected_map.get(k)}"


def test_bank_idx_unique_per_identity(train_ds):
    seen: dict[str, int] = {}
    for i in range(len(train_ds)):
        item = train_ds[i]
        pid = item["identity"]
        idx = int(item["bank_idx"])
        if pid in seen:
            assert seen[pid] == idx, f"bank_idx not stable for {pid}"
        seen[pid] = idx
    assert len(seen) == len(train_ds), "duplicate items in train dataset?"


# ---------------------------------------------------------------- split purity

def test_no_val_keys_in_train(train_ds):
    with open(_SPLITS) as fh:
        splits = json.load(fh)
    forbidden = set(splits["val"]) | set(splits["test"])
    for row in train_ds.items:
        assert row["key"] not in forbidden, f"val/test key {row['key']} found in train dataset"


def test_dataset_size(train_ds):
    with open(_SPLITS) as fh:
        splits = json.load(fh)
    assert len(train_ds) == len(splits["train"]), (
        f"Expected {len(splits['train'])} train items, got {len(train_ds)}"
    )


# ---------------------------------------------------------------- geometric augment consistency

def test_shared_geometric_transform(train_aug_ds):
    """
    The same horizontal flip is applied to both sketch and photo.
    Uses a step function (left half dark, right half bright) so photometric
    augmentation (contrast, noise, erode) does not change which half is brighter.
    """
    # Step function: left half = 0, right half = 200
    arr = np.zeros((256, 256), dtype=np.uint8)
    arr[:, 128:] = 200
    sk = Image.fromarray(arr, "L")
    ph_arr = np.zeros((256, 256, 3), dtype=np.uint8)
    ph_arr[:, 128:, 0] = 200   # R channel: same step
    ph = Image.fromarray(ph_arr, "RGB")

    for seed in range(20):
        random.seed(seed)
        np.random.seed(seed)
        sk_out, ph_out = train_aug_ds._augment(sk, ph)

        sk_np = np.array(sk_out, dtype=np.float32)
        ph_np = np.array(ph_out, dtype=np.float32)[:, :, 0]

        # If flipped: left half becomes bright. Use mean of each half.
        sk_flipped = sk_np[:, :128].mean() > sk_np[:, 128:].mean()
        ph_flipped = ph_np[:, :128].mean() > ph_np[:, 128:].mean()

        assert sk_flipped == ph_flipped, (
            f"seed={seed}: sketch flipped={sk_flipped} but photo flipped={ph_flipped}; "
            f"flip transform is not shared between sketch and photo"
        )


# ---------------------------------------------------------------- limit_ids

def test_limit_ids():
    n = 4
    ds = SketchPhotoDataset(_PAIRS, _SPLITS, split="train", augment=False, limit_ids=n)
    assert len(ds) == n, f"Expected {n} items with limit_ids={n}, got {len(ds)}"


def test_limit_ids_uses_sorted_prefix():
    """limit_ids gives the first N sorted train keys."""
    with open(_SPLITS) as fh:
        splits = json.load(fh)
    n = 5
    expected_keys = sorted(splits["train"])[:n]
    ds = SketchPhotoDataset(_PAIRS, _SPLITS, split="train", augment=False, limit_ids=n)
    got_keys = [row["key"] for row in ds.items]
    assert got_keys == expected_keys
