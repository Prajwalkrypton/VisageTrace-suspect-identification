"""
M3.1 tests: DeoccDataset shapes, binary mask, joint flip; CellBalancedSampler balance;
honest evaluation counts misses (one forced miss lowers rank-1 by exactly 1/N).

Run from model/:
  pytest tests/test_deocc.py -v
"""

import pytest
import torch

from visagetrace import paths
from visagetrace.data.datasets import DeoccDataset
from visagetrace.data.samplers import CellBalancedSampler
from visagetrace.train.train_deocc import honest_rank_metrics

_MANIFEST = paths.CCTV_CANON / "manifest_canonical.csv"
_CANON = paths.CCTV_CANON
_SPLITS = paths.SPLITS / "splits.json"
_ALIGNED = paths.PROCESSED / "aligned" / "photos"

pytestmark = pytest.mark.skipif(
    not _MANIFEST.exists(),
    reason="canonical CCTV manifest absent; run M1.3 first",
)


@pytest.fixture(scope="module")
def train_ds():
    return DeoccDataset(_MANIFEST, _CANON, _SPLITS, _ALIGNED, split="train",
                        use_infer=False, augment=False, limit_ids=16)


# ---------------------------------------------------------------- shapes, ranges

def test_shapes(train_ds):
    item = train_ds[0]
    assert item["cond"].shape == (3, 256, 256), item["cond"].shape
    assert item["target"].shape == (3, 256, 256), item["target"].shape
    assert item["occ_mask"].shape == (1, 256, 256), item["occ_mask"].shape
    assert item["bank_idx"].dtype == torch.int64
    assert isinstance(item["identity"], str)
    assert "/" in item["cell"]


def test_value_range(train_ds):
    for i in range(0, len(train_ds), 37):
        item = train_ds[i]
        assert float(item["cond"].min()) >= -1.0 - 1e-5
        assert float(item["cond"].max()) <= 1.0 + 1e-5
        assert float(item["target"].min()) >= -1.0 - 1e-5
        assert float(item["target"].max()) <= 1.0 + 1e-5


# ---------------------------------------------------------------- binary mask

def test_mask_is_binary(train_ds):
    for i in range(0, len(train_ds), 17):
        m = train_ds[i]["occ_mask"]
        uniq = set(torch.unique(m).tolist())
        assert uniq <= {0.0, 1.0}, f"mask has non-binary values: {sorted(uniq)}"


def test_occluded_cell_has_mask(train_ds):
    """At least one 'both' cell item must have a non-empty mask; 'none' cells are empty."""
    found_occ = found_none = False
    for i in range(len(train_ds)):
        item = train_ds[i]
        frac = float(item["occ_mask"].mean())
        if item["cell"].startswith("both") and frac > 0.02:
            found_occ = True
        if item["cell"].startswith("none"):
            assert frac == 0.0, f"none-cell mask should be empty, got {frac}"
            found_none = True
    assert found_occ, "no occluded 'both' cell with a non-empty mask"
    assert found_none, "no 'none' cell found"


# ---------------------------------------------------------------- joint horizontal flip

def test_joint_flip_applies_to_cond_mask_target():
    """A forced horizontal flip must move cond, mask and target together (same column order)."""
    ds = DeoccDataset(_MANIFEST, _CANON, _SPLITS, _ALIGNED, split="train",
                      use_infer=False, augment=True, limit_ids=16)
    # pick an occluded item so the mask carries signal
    idx = next(i for i in range(len(ds)) if ds.items[i]["occlusion"] == "both")

    # augment=False reference (no flip)
    ref = DeoccDataset(_MANIFEST, _CANON, _SPLITS, _ALIGNED, split="train",
                       use_infer=False, augment=False, limit_ids=16)[idx]

    import random
    saw_flip = False
    for seed in range(30):
        random.seed(seed)
        item = ds[idx]
        cond_flipped = torch.allclose(item["cond"], torch.flip(ref["cond"], dims=[2]), atol=1e-4)
        if cond_flipped:
            saw_flip = True
            mask_flipped = torch.allclose(item["occ_mask"], torch.flip(ref["occ_mask"], dims=[2]), atol=1e-4)
            tgt_flipped = torch.allclose(item["target"], torch.flip(ref["target"], dims=[2]), atol=1e-4)
            assert mask_flipped, f"seed={seed}: cond flipped but mask did not"
            assert tgt_flipped, f"seed={seed}: cond flipped but target did not"
        else:
            # not flipped -> all three must equal the reference
            assert torch.allclose(item["occ_mask"], ref["occ_mask"], atol=1e-4)
            assert torch.allclose(item["target"], ref["target"], atol=1e-4)
    assert saw_flip, "no flip occurred across 30 seeds; cannot verify joint behaviour"


# ---------------------------------------------------------------- CellBalancedSampler

def test_sampler_eight_distinct_cells_per_batch(train_ds):
    sampler = CellBalancedSampler(train_ds.cells, train_ds.identities, batch_size=8, seed=0)
    batches = list(sampler)
    assert len(batches) >= 1
    for b in batches:
        assert len(b) == 8
        cells = {train_ds.cells[i] for i in b}
        assert len(cells) == 8, f"batch covers {len(cells)} cells, not 8: {sorted(cells)}"


def test_sampler_hard_id_weighting_runs(train_ds):
    """set_hard_identities and set_cell_weights must not break iteration.

    With a non-uniform cell weight the boosted cell is intentionally oversampled, so
    perfect 8-distinct-cells-per-batch no longer holds — only that batches stay full
    and the boosted cell appears at least as often as the others overall.
    """
    sampler = CellBalancedSampler(train_ds.cells, train_ds.identities, batch_size=8, seed=1)
    sampler.set_cell_weights({"both/degraded": 1.5})
    sampler.set_hard_identities(train_ds.identities[:3], weight=2.0)
    batches = list(sampler)
    assert len(batches) >= 1
    from collections import Counter
    cell_counts = Counter(train_ds.cells[i] for b in batches for i in b)
    for b in batches:
        assert len(b) == 8
    # the boosted cell should be sampled no less than any other cell
    assert cell_counts["both/degraded"] >= max(cell_counts.values()) - 1


def test_sampler_balanced_by_default(train_ds):
    """With equal weights every batch of 8 holds exactly one item per cell."""
    sampler = CellBalancedSampler(train_ds.cells, train_ds.identities, batch_size=8, seed=0)
    for b in sampler:
        assert len({train_ds.cells[i] for i in b}) == 8


# ---------------------------------------------------------------- honest miss accounting

def test_forced_miss_lowers_rank1_by_one_over_n():
    """Flipping one rank-1 probe to undetected lowers overall rank-1 by exactly 1/N."""
    n = 12
    gallery_size = 88
    true_ranks = [1] * n            # everyone is a rank-1 hit
    detected = [True] * n

    base = honest_rank_metrics(true_ranks, detected, gallery_size)
    assert base["rank1"] == pytest.approx(1.0)

    detected_miss = detected.copy()
    detected_miss[3] = False        # force one miss
    after = honest_rank_metrics(true_ranks, detected_miss, gallery_size)

    assert after["rank1"] == pytest.approx(base["rank1"] - 1.0 / n, abs=1e-9), (
        f"rank-1 dropped by {base['rank1'] - after['rank1']}, expected {1.0 / n}"
    )


def test_miss_counts_wrong_at_every_rank():
    n = 8
    gallery_size = 88
    true_ranks = [1, 2, 1, 3, 1, 1, 5, 1]
    detected = [True] * n
    base = honest_rank_metrics(true_ranks, detected, gallery_size)

    d = detected.copy(); d[0] = False     # probe 0 was rank-1
    after = honest_rank_metrics(true_ranks, d, gallery_size)
    assert after["rank1"] == pytest.approx(base["rank1"] - 1.0 / n)
    # a miss is beyond the gallery, so it is wrong at rank-3 and rank-5 too
    assert after["rank5"] <= base["rank5"]
    # mrr contribution of the missed probe becomes 0
    assert after["mrr"] < base["mrr"]


def test_per_cell_rank1_with_miss():
    cells = ["none/clean", "none/clean", "both/degraded", "both/degraded"]
    true_ranks = [1, 1, 1, 1]
    detected = [True, True, True, False]   # one both/degraded miss
    out = honest_rank_metrics(true_ranks, detected, 88, cells=cells)
    assert out["per_cell_rank1"]["none/clean"] == pytest.approx(1.0)
    assert out["per_cell_rank1"]["both/degraded"] == pytest.approx(0.5)
