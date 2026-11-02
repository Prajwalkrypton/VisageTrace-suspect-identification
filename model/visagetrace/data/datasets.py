"""
SketchPhotoDataset: aligned sketch (1-ch) + photo (3-ch RGB) pairs for GAN 1.0.
DeoccDataset: GFPGAN-restored CCTV (3-ch) + occlusion mask pairs for GAN 2.0 (Phase 3).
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

CELL_LABEL = {
    1: "none/clean", 2: "none/degraded", 3: "mask/clean", 4: "mask/degraded",
    5: "glasses/clean", 6: "glasses/degraded", 7: "both/clean", 8: "both/degraded",
}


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


class DeoccDataset(Dataset):
    """
    GAN 2.0 pairs: GFPGAN-restored CCTV (3-ch) -> clean aligned photo (3-ch) + occlusion mask (1-ch).

    Reads `cctv_canonical/manifest_canonical.csv`. One row per (identity, cell, variant).

    split        "train" | "val" | "test"
    use_infer    False -> training path: cond = restored_path (canonical, inference jitter baked in),
                          occ_mask = mask_path (the synthesis-time mask, warped to that frame).
                 True  -> honest inference path: cond = restored_infer_path (detected landmarks),
                          occ_mask = mask_infer_path. Rows with detected=False are returned with a
                          black cond and detected=False so the evaluator counts them as misses.
    augment      horizontal flip p=0.5 applied jointly to cond, mask and target (train path only;
                 the CCTV synthesis already randomised pose, light and degradation).
    variant      None keeps all variants; an int keeps only that variant (the train probe uses 0).
    limit_ids    restrict to the first N sorted identities of the split (smoke / probe sets).

    Returns per item:
        cond        float32 (3, 256, 256)  restored CCTV in [-1, 1] (RGB order)
        target      float32 (3, 256, 256)  aligned ground-truth photo in [-1, 1] (RGB order)
        occ_mask    float32 (1, 256, 256)  occlusion mask in {0, 1}
        bank_idx    int64   ()             index in the sorted train key list (InfoNCE bank)
        identity    str                    e.g. "f-006-01"
        cell        str                    "occlusion/quality", e.g. "mask/degraded"
        detected    bool                   False marks an inference miss (use_infer only)
        input_path  str                    raw CCTV input image, for the sample grid only
    """

    def __init__(
        self,
        manifest_csv: Path,
        canonical_dir: Path,
        splits_json: Path,
        aligned_dir: Path,
        split: str = "train",
        use_infer: bool = False,
        augment: bool = True,
        variant: int | None = None,
        limit_ids: int | None = None,
        cctv_dir: Path | None = None,
    ):
        self.canonical_dir = Path(canonical_dir)
        self.aligned_dir = Path(aligned_dir)
        # raw CCTV inputs live in dataset/cctv/ (not the canonical dir); for the sample grid only
        self.cctv_dir = Path(cctv_dir) if cctv_dir is not None else None
        self.split = split
        self.use_infer = use_infer
        self.augment = augment and split == "train" and not use_infer

        with open(splits_json) as fh:
            splits = json.load(fh)
        train_keys_sorted = sorted(splits["train"])
        self._bank_key_to_idx: dict[str, int] = {k: i for i, k in enumerate(train_keys_sorted)}

        # identities belonging to this split, in sorted order (stable, for limit_ids)
        split_people = sorted(splits[split])
        if limit_ids is not None:
            split_people = split_people[:limit_ids]
        keep_people = set(split_people)

        rows = []
        with open(manifest_csv, newline="") as fh:
            for row in csv.DictReader(fh):
                if row["split"] != split or row["identity"] not in keep_people:
                    continue
                if variant is not None and int(row["variant"]) != variant:
                    continue
                rows.append(row)
        # deterministic order: identity, then cell, then variant
        rows.sort(key=lambda r: (r["identity"], int(r["cell"]), int(r["variant"])))
        self.items = rows

        # aligned with self.items; consumed by CellBalancedSampler
        self.cells = [CELL_LABEL[int(r["cell"])] for r in rows]
        self.identities = [r["identity"] for r in rows]

    def __len__(self) -> int:
        return len(self.items)

    def _resolve(self, rel: str) -> Path:
        # manifest stores Windows-style relative paths like "train\\restored\\x.png"
        return self.canonical_dir / Path(rel.replace("\\", "/"))

    def __getitem__(self, idx: int) -> dict:
        row = self.items[idx]
        identity = row["identity"]
        cell = CELL_LABEL[int(row["cell"])]
        detected = str(row["detected"]).strip().lower() == "true"

        cond_col = "restored_infer_path" if self.use_infer else "restored_path"
        mask_col = "mask_infer_path" if self.use_infer else "mask_path"
        cond_path = self._resolve(row[cond_col]) if row.get(cond_col) else None
        mask_path = self._resolve(row[mask_col]) if row.get(mask_col) else None

        target_path = self.aligned_dir / f"{identity}.png"
        photo = Image.open(target_path).convert("RGB")

        miss = self.use_infer and (not detected or cond_path is None or not cond_path.exists())
        if miss:
            # black cond + empty mask; the evaluator will score this probe as a miss
            cond_np = np.zeros((256, 256, 3), dtype=np.uint8)
            mask_np = np.zeros((256, 256), dtype=np.uint8)
            detected = False
        else:
            cond_np = cv2.cvtColor(cv2.imread(str(cond_path)), cv2.COLOR_BGR2RGB)
            mask_img = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if (mask_path and mask_path.exists()) else None
            mask_np = mask_img if mask_img is not None else np.zeros((256, 256), dtype=np.uint8)

        ph_np = np.array(photo, dtype=np.uint8)
        mask_bin = (mask_np > 127).astype(np.uint8)   # {0,1}

        if self.augment and random.random() < 0.5:
            cond_np = cond_np[:, ::-1].copy()
            mask_bin = mask_bin[:, ::-1].copy()
            ph_np = ph_np[:, ::-1].copy()

        cond = torch.from_numpy(cond_np).permute(2, 0, 1).float() / 127.5 - 1.0
        target = torch.from_numpy(ph_np).permute(2, 0, 1).float() / 127.5 - 1.0
        occ_mask = torch.from_numpy(mask_bin).unsqueeze(0).float()

        return {
            "cond": cond,
            "target": target,
            "occ_mask": occ_mask,
            "bank_idx": torch.tensor(self._bank_key_to_idx.get(identity, 0), dtype=torch.long),
            "identity": identity,
            "cell": cell,
            "detected": detected,
            "input_path": self._resolve_input(row.get("input", "")),
        }

    def _resolve_input(self, rel: str) -> str:
        """Raw CCTV input path (display only). Lives under cctv_dir, not canonical_dir."""
        if not rel:
            return ""
        root = self.cctv_dir if self.cctv_dir is not None else self.canonical_dir
        return str(root / Path(rel.replace("\\", "/")))
