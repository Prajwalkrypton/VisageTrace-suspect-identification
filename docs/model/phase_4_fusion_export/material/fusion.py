"""
Fusion of the sketch embedding e_s and the CCTV embedding e_c into one 512-d query.

F1 fixed      norm(a*e_s + (1-a)*e_c)
F2 quality    a = sigmoid(w * (Q_s - Q_c)), Q = scalar quality from q-vector
F3 gate       g = sigmoid(MLP([e_s, e_c, q_s, q_c])) in (0,1)^512 ; norm(g*e_s + (1-g)*e_c)
F4 score      score_j = w_s*cos(e_s, v_j) + w_c*cos(e_c, v_j)    (no single query vector)
Missing input: pass None for that branch; every method falls back to the available one.

Rocchio relevance feedback for the investigator loop is at the bottom.

Target location in repo: model/visagetrace/nets/fusion.py
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EMB_DIM = 512
Q_DIM = 4       # see docs/model/shared/training_protocol.md section "quality vector"


def _norm(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def fuse_fixed(e_s, e_c, alpha=0.5):
    if e_s is None:
        return _norm(e_c)
    if e_c is None:
        return _norm(e_s)
    return _norm(alpha * e_s + (1 - alpha) * e_c)


def quality_scalar(q):
    """q = [det_conf, emb_norm_z, occlusion_ratio_or_edge_density, blur_z]; higher is better
    except occlusion ratio, which is already stored as (1 - ratio) by the pipeline."""
    q = np.asarray(q, dtype=np.float32)
    return float(q.mean())


def fuse_quality(e_s, e_c, q_s, q_c, w=4.0):
    if e_s is None or e_c is None:
        return fuse_fixed(e_s, e_c), (1.0 if e_c is None else 0.0)
    a = 1 / (1 + np.exp(-w * (quality_scalar(q_s) - quality_scalar(q_c))))
    return _norm(a * e_s + (1 - a) * e_c), float(a)


def score_level(e_s, e_c, gallery, w_s=0.5):
    """gallery (G,512) normalised. Returns (G,) scores."""
    if e_s is None:
        return gallery @ e_c
    if e_c is None:
        return gallery @ e_s
    return w_s * (gallery @ e_s) + (1 - w_s) * (gallery @ e_c)


class GateFusion(nn.Module):
    """Per-dimension gate: the 'suppress or raise' operation. ~0.4M parameters."""

    def __init__(self, dim=EMB_DIM, q_dim=Q_DIM, hidden=256, dropout=0.3, modality_dropout=0.15):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * dim + 2 * q_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
        self.missing_q = nn.Parameter(torch.zeros(q_dim))   # learned "missing" quality token
        self.p_drop = modality_dropout

    def forward(self, e_s, e_c, q_s, q_c, s_present=None, c_present=None):
        """All tensors (B, ...). s_present / c_present: bool (B,) or None (= all present)."""
        b = e_s.shape[0]
        dev = e_s.device
        s_present = torch.ones(b, dtype=torch.bool, device=dev) if s_present is None else s_present.clone()
        c_present = torch.ones(b, dtype=torch.bool, device=dev) if c_present is None else c_present.clone()
        if self.training and self.p_drop > 0:
            r = torch.rand(b, device=dev)
            drop_s = (r < self.p_drop / 2) & c_present
            drop_c = (r > 1 - self.p_drop / 2) & s_present
            s_present &= ~drop_s
            c_present &= ~drop_c
        e_s = e_s * s_present[:, None]
        e_c = e_c * c_present[:, None]
        q_s = torch.where(s_present[:, None], q_s, self.missing_q.expand_as(q_s))
        q_c = torch.where(c_present[:, None], q_c, self.missing_q.expand_as(q_c))
        g = torch.sigmoid(self.mlp(torch.cat([e_s, e_c, q_s, q_c], dim=1)))
        g = torch.where(~c_present[:, None], torch.ones_like(g), g)     # only sketch -> use sketch
        g = torch.where(~s_present[:, None], torch.zeros_like(g), g)    # only cctv -> use cctv
        fused = F.normalize(g * e_s + (1 - g) * e_c, dim=1)
        return fused, g


def gate_info_nce(fused, target_idx, gallery_bank, tau=0.05):
    return F.cross_entropy(fused @ gallery_bank.t() / tau, target_idx)


def rocchio(query, relevant, rejected, beta=0.5, gamma=0.25):
    """query (512,), relevant/rejected: lists of gallery embeddings marked by the investigator."""
    q = np.asarray(query, dtype=np.float32).copy()
    if len(relevant):
        q = q + beta * np.mean(relevant, axis=0)
    if len(rejected):
        q = q - gamma * np.mean(rejected, axis=0)
    return _norm(q)
