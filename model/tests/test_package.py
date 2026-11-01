"""
Package unit tests for M0.2. All run on CPU, finish under 60 s.
Run from repo root:  pytest model/tests -q
"""
import sys
from pathlib import Path

# ensure the installed editable package is found whether pytest is invoked from
# repo root or from model/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import torch


# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------

def test_imports_nets():
    import visagetrace.nets.unet_attn  # noqa: F401
    import visagetrace.nets.patchgan   # noqa: F401
    import visagetrace.nets.deocc      # noqa: F401
    import visagetrace.nets.fusion     # noqa: F401


def test_imports_train():
    import visagetrace.train.diffaug   # noqa: F401
    import visagetrace.train.common    # noqa: F401
    import visagetrace.train.loop      # noqa: F401


def test_imports_losses():
    import visagetrace.losses          # noqa: F401
    import visagetrace.losses.core     # noqa: F401


def test_imports_eval():
    import visagetrace.eval.metrics    # noqa: F401
    import visagetrace.eval.calibrate  # noqa: F401


def test_imports_data():
    import visagetrace.data.align      # noqa: F401
    import visagetrace.data.samplers   # noqa: F401


def test_imports_paths():
    from visagetrace import paths      # noqa: F401
    assert hasattr(paths, "MODEL")
    assert hasattr(paths, "RUNS")


# ---------------------------------------------------------------------------
# UNetAttn shape test
# ---------------------------------------------------------------------------

def test_unet_attn_shape():
    from visagetrace.nets.unet_attn import UNetAttn
    net = UNetAttn(in_ch=1, out_ch=3, nf=8, depth=5, attn_res=32, dropout=0.0)
    net.eval()
    with torch.no_grad():
        x = torch.zeros(1, 1, 256, 256)
        y = net(x)
    assert y.shape == (1, 3, 256, 256), y.shape


def test_unet_attn_gated_shape():
    from visagetrace.nets.unet_attn import UNetAttn
    net = UNetAttn(in_ch=4, out_ch=3, nf=8, depth=5, attn_res=32, dropout=0.0, gated=True)
    net.eval()
    with torch.no_grad():
        y = net(torch.zeros(1, 4, 256, 256))
    assert y.shape == (1, 3, 256, 256)


# ---------------------------------------------------------------------------
# PatchDiscriminator shape test
# ---------------------------------------------------------------------------

def test_patch_discriminator_shape():
    from visagetrace.nets.patchgan import PatchDiscriminator
    d = PatchDiscriminator(nf=8)
    d.eval()
    with torch.no_grad():
        cond = torch.zeros(1, 1, 256, 256)
        img = torch.zeros(1, 3, 256, 256)
        out = d(cond, img)
    assert out.ndim == 4 and out.shape[1] == 1


# ---------------------------------------------------------------------------
# DeoccNet shape test
# ---------------------------------------------------------------------------

def test_deocc_net_shape():
    from visagetrace.nets.deocc import DeoccNet
    net = DeoccNet(nf=8)
    net.eval()
    with torch.no_grad():
        x = torch.zeros(1, 3, 256, 256)
        restored, mask_logits = net(x)
    assert restored.shape == (1, 3, 256, 256)
    assert mask_logits.shape == (1, 1, 256, 256)


# ---------------------------------------------------------------------------
# GateFusion with missing modality
# ---------------------------------------------------------------------------

def test_gate_fusion_full():
    from visagetrace.nets.fusion import GateFusion
    gf = GateFusion()
    gf.eval()
    with torch.no_grad():
        e_s = torch.randn(2, 512)
        e_c = torch.randn(2, 512)
        q_s = torch.ones(2, 4)
        q_c = torch.ones(2, 4)
        fused, g = gf(e_s, e_c, q_s, q_c)
    assert fused.shape == (2, 512)
    norms = fused.norm(dim=1)
    assert torch.allclose(norms, torch.ones(2), atol=1e-5), norms
    assert g.shape == (2, 512)


def test_gate_fusion_missing_cctv():
    """c_present=False: gate forces g=1 so output == e_s (normalised)."""
    from visagetrace.nets.fusion import GateFusion
    gf = GateFusion()
    gf.eval()
    with torch.no_grad():
        e_s = torch.randn(2, 512)
        e_c = torch.zeros(2, 512)
        q_s = torch.ones(2, 4)
        q_c = torch.zeros(2, 4)
        c_present = torch.zeros(2, dtype=torch.bool)
        fused, _ = gf(e_s, e_c, q_s, q_c, c_present=c_present)
    assert fused.shape == (2, 512)


def test_gate_fusion_missing_sketch():
    """s_present=False: gate forces g=0 so output == e_c (normalised)."""
    from visagetrace.nets.fusion import GateFusion
    gf = GateFusion()
    gf.eval()
    with torch.no_grad():
        e_s = torch.zeros(2, 512)
        e_c = torch.randn(2, 512)
        q_s = torch.zeros(2, 4)
        q_c = torch.ones(2, 4)
        s_present = torch.zeros(2, dtype=torch.bool)
        fused, _ = gf(e_s, e_c, q_s, q_c, s_present=s_present)
    assert fused.shape == (2, 512)


# ---------------------------------------------------------------------------
# retrieval_metrics with 5x5 toy gallery
# ---------------------------------------------------------------------------

def test_retrieval_metrics_toy():
    from visagetrace.eval.metrics import retrieval_metrics
    rng = np.random.default_rng(0)
    # 5 query embeddings, same 5 as gallery (oracle: rank-1 == 1.0)
    embs = rng.standard_normal((5, 512)).astype(np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs = embs / norms
    labels = list(range(5))
    # signature: (q_emb, q_ids, g_emb, g_ids, ks)
    m = retrieval_metrics(embs, labels, embs, labels, ks=(1, 3, 5))
    assert m["rank1"] == pytest.approx(1.0), m
    assert m["rank3"] == pytest.approx(1.0), m


def test_retrieval_metrics_shuffled():
    from visagetrace.eval.metrics import retrieval_metrics
    rng = np.random.default_rng(1)
    # gallery has the same 5 vectors, queries are noisy versions
    gallery = rng.standard_normal((5, 512)).astype(np.float32)
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
    queries = gallery + rng.standard_normal((5, 512)).astype(np.float32) * 0.01
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    labels = list(range(5))
    # signature: (q_emb, q_ids, g_emb, g_ids, ks)
    m = retrieval_metrics(queries, labels, gallery, labels, ks=(1, 3))
    assert m["rank1"] == pytest.approx(1.0), m


# ---------------------------------------------------------------------------
# CellBalancedSampler 8-cell balance
# ---------------------------------------------------------------------------

def test_cell_balanced_sampler_balance():
    from visagetrace.data.samplers import CellBalancedSampler
    from visagetrace.data.cctv_synth import CELLS

    n_ids = 10
    cells_list = [f"{o}_{q}" for _ in range(n_ids) for o, q in CELLS]
    ids_list = [str(i // len(CELLS)) for i in range(len(cells_list))]
    sampler = CellBalancedSampler(cells_list, ids_list, batch_size=8, seed=0)

    all_indices = []
    for batch in sampler:
        assert len(batch) == 8
        all_indices.extend(batch)

    cell_counts: dict = {}
    for idx in all_indices:
        c = cells_list[idx]
        cell_counts[c] = cell_counts.get(c, 0) + 1

    counts = list(cell_counts.values())
    assert len(counts) == 8, counts
    max_imbalance = max(counts) - min(counts)
    assert max_imbalance <= max(counts) * 0.3, f"imbalanced: {cell_counts}"


def test_cell_balanced_sampler_hard_ids():
    from visagetrace.data.samplers import CellBalancedSampler
    from visagetrace.data.cctv_synth import CELLS

    n_ids = 20
    cells_list = [f"{o}_{q}" for _ in range(n_ids) for o, q in CELLS]
    ids_list = [str(i // len(CELLS)) for i in range(len(cells_list))]
    sampler = CellBalancedSampler(cells_list, ids_list, batch_size=8, seed=7)
    sampler.set_hard_identities(["0", "1"], weight=3.0)
    batches = list(sampler)
    assert len(batches) > 0
