"""
SketchPhotoDataset: aligned sketch (1-ch) + photo (3-ch RGB) pairs for GAN 1.0.
DeoccDataset (CCTV + occlusion mask) is added in Phase 3 (GAN 2.0).
"""

import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset


class SketchPhotoDataset(Dataset):
    """
    Reads aligned sketch + photo pairs from pairs.csv filtered by the requested split.

    split        "train" | "val" | "test"
    augment      applies shared geometric + sketch-only photometric augmentation;
                 set False for val / eval probes
    limit_ids    restrict to the first N sorted keys of the split (smoke / overfit runs)

    Returns per item:
        cond       float32 (1, 256, 256)  sketch in [-1, 1]
        target     float32 (3, 256, 256)  aligned photo in [-1, 1] (RGB order)
        bank_idx   int64   ()             index in sorted train key list (for InfoNCE bank)
        identity   str                    key, e.g. "f-006-01"
    """

    def __init__(
        self,
        pairs_csv: Path,
        splits_json: Path,
        split: str = "train",
        augment: bool = True,
        limit_ids: int | None = None,
    ):
        self.split = split
        self.augment = augment and split == "train"

        with open(splits_json) as fh:
            splits = json.load(fh)
        split_keys = set(splits[split])

        # Sorted train keys are the canonical order for the InfoNCE bank.
        train_keys_sorted = sorted(splits["train"])
        self._bank_key_to_idx: dict[str, int] = {k: i for i, k in enumerate(train_keys_sorted)}

        if limit_ids is not None:
            split_keys = set(sorted(split_keys)[:limit_ids])

        all_rows: dict[str, dict] = {}
        with open(pairs_csv, newline="") as fh:
            for row in csv.DictReader(fh):
                all_rows[row["key"]] = row

        self.items = [all_rows[k] for k in sorted(split_keys) if k in all_rows]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        row = self.items[idx]
        sketch = Image.open(row["sketch_aligned"]).convert("L")
        photo = Image.open(row["photo_aligned"]).convert("RGB")

        if self.augment:
            sketch, photo = self._augment(sketch, photo)

        cond = TF.to_tensor(sketch) * 2.0 - 1.0    # (1, H, W) float32 [-1, 1]
        target = TF.to_tensor(photo) * 2.0 - 1.0   # (3, H, W) float32 [-1, 1]

        return {
            "cond": cond,
            "target": target,
            "bank_idx": torch.tensor(self._bank_key_to_idx.get(row["key"], 0), dtype=torch.long),
            "identity": row["key"],
        }

    def _augment(self, sketch: Image.Image, photo: Image.Image) -> tuple:
        """
        Shared geometric: horizontal flip (p=0.5), affine rotation ±5° / scale ±4% with
        BORDER_REFLECT_101 — same transform matrix applied to both images.
        Sketch-only photometric: contrast [0.8, 1.25], 1-px erode/dilate (p=0.3),
        Gaussian noise std=0.03 in [0, 1] space.
        Photo gets no photometric augmentation (it is the reconstruction target).
        """
        sk_np = np.array(sketch, dtype=np.uint8)   # (H, W)
        ph_np = np.array(photo, dtype=np.uint8)    # (H, W, 3)

        # --- shared geometric: horizontal flip
        if random.random() < 0.5:
            sk_np = sk_np[:, ::-1].copy()
            ph_np = ph_np[:, ::-1].copy()

        # --- shared geometric: affine (same matrix M for both)
        h, w = sk_np.shape
        angle = random.uniform(-5.0, 5.0)
        scale = random.uniform(0.96, 1.04)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        sk_np = cv2.warpAffine(sk_np, M, (w, h),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)
        ph_np = cv2.warpAffine(ph_np, M, (w, h),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)

        # --- sketch-only: contrast
        contrast_factor = random.uniform(0.8, 1.25)
        sk_pil = TF.adjust_contrast(Image.fromarray(sk_np, "L"), contrast_factor)
        sk_np = np.array(sk_pil, dtype=np.uint8)

        # --- sketch-only: erode or dilate with p=0.3 (1-px structuring element)
        if random.random() < 0.3:
            kernel = np.ones((3, 3), np.uint8)
            if random.random() < 0.5:
                sk_np = cv2.erode(sk_np, kernel, iterations=1)
            else:
                sk_np = cv2.dilate(sk_np, kernel, iterations=1)

        # --- sketch-only: Gaussian paper noise std=0.03 in [0, 1]
        sk_f = sk_np.astype(np.float32) / 255.0
        sk_f += np.random.randn(*sk_f.shape).astype(np.float32) * 0.03
        sk_f = np.clip(sk_f, 0.0, 1.0)
        sk_np = (sk_f * 255.0).astype(np.uint8)

        return Image.fromarray(sk_np, "L"), Image.fromarray(ph_np, "RGB")
