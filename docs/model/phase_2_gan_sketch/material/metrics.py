"""
Evaluation metrics for VisageTrace. Pure numpy / sklearn / torch, no plotting here.

Identification (the product metric)
    rank-k accuracy (rank-1 is "identification accuracy"), CMC curve, MRR
Verification (genuine vs impostor pairs, needed for the confidence threshold)
    ROC + AUC, PR + AP, EER, TAR@FAR, and at a chosen threshold:
    accuracy, precision, recall, F1, confusion counts
Segmentation (GAN 2.0 occlusion mask head)
    IoU, Dice, pixel precision, recall, F1, accuracy
Image quality
    SSIM, PSNR (LPIPS via the `lpips` package in the trainer)

Target location in repo: model/visagetrace/eval/metrics.py
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score,
                             roc_curve)


def l2norm(x, axis=1, eps=1e-12):
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + eps)


# ---------------------------------------------------------------- identification

def retrieval_metrics(q_emb, q_ids, g_emb, g_ids, ks=(1, 3, 5, 10), max_rank=20):
    """q_emb (Q,D), g_emb (G,D) L2-normalised. q_ids, g_ids: sequences of identity labels.
    Every query identity must exist in the gallery (closed set)."""
    q_ids, g_ids = np.asarray(q_ids), np.asarray(g_ids)
    sims = q_emb @ g_emb.T
    order = np.argsort(-sims, axis=1)
    ranked_ids = g_ids[order]
    hit = ranked_ids == q_ids[:, None]
    if not hit.any(axis=1).all():
        missing = q_ids[~hit.any(axis=1)][:5]
        raise ValueError(f"query ids not in gallery: {missing}")
    first = hit.argmax(axis=1)                       # 0-based rank of the true identity
    max_rank = min(max_rank, g_emb.shape[0])
    cmc = np.array([(first < r).mean() for r in range(1, max_rank + 1)])
    out = {f"rank{k}": float((first < k).mean()) for k in ks if k <= g_emb.shape[0]}
    out["mrr"] = float((1.0 / (first + 1)).mean())
    out["mean_true_rank"] = float(first.mean() + 1)
    out["cmc"] = cmc.tolist()
    out["true_rank_per_query"] = (first + 1).tolist()
    out["top3_ids"] = ranked_ids[:, :3].tolist()
    out["true_cos_mean"] = float(sims[np.arange(len(q_ids)), order[np.arange(len(q_ids)), first]].mean())
    return out


# ---------------------------------------------------------------- verification

def verification_pairs(q_emb, q_ids, g_emb, g_ids):
    """All query x gallery pairs. Returns (scores, labels) with label 1 for genuine."""
    sims = q_emb @ g_emb.T
    labels = (np.asarray(q_ids)[:, None] == np.asarray(g_ids)[None, :]).astype(np.int32)
    return sims.ravel(), labels.ravel()


def threshold_at_far(scores, labels, far=1e-2):
    imp = np.sort(scores[labels == 0])[::-1]
    if len(imp) == 0:
        return float(scores.min())
    k = max(int(np.floor(far * len(imp))), 1)
    return float(imp[k - 1])


def verification_metrics(scores, labels, threshold=None, fars=(1e-1, 1e-2, 1e-3)):
    scores, labels = np.asarray(scores), np.asarray(labels)
    fpr, tpr, thr = roc_curve(labels, scores)
    prec, rec, _ = precision_recall_curve(labels, scores)
    eer_idx = np.nanargmin(np.abs(fpr - (1 - tpr)))
    out = {
        "auc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
        "eer": float((fpr[eer_idx] + 1 - tpr[eer_idx]) / 2),
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr": {"precision": prec.tolist(), "recall": rec.tolist()},
        "genuine_mean": float(scores[labels == 1].mean()),
        "impostor_mean": float(scores[labels == 0].mean()),
    }
    for far in fars:
        t = threshold_at_far(scores, labels, far)
        out[f"tar@far{far:g}"] = float((scores[labels == 1] >= t).mean())
    if threshold is None:
        threshold = threshold_at_far(scores, labels, 1e-2)
    pred = scores >= threshold
    tp = int((pred & (labels == 1)).sum()); fp = int((pred & (labels == 0)).sum())
    fn = int((~pred & (labels == 1)).sum()); tn = int((~pred & (labels == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    out.update({
        "threshold": float(threshold),
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
        "balanced_accuracy": 0.5 * (recall + tn / max(tn + fp, 1)),
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    })
    return out


# ---------------------------------------------------------------- segmentation

def seg_metrics(prob, target, thr=0.5):
    """prob, target: arrays or tensors of the same shape, values in [0,1]."""
    if torch.is_tensor(prob):
        prob, target = prob.detach().float().cpu().numpy(), target.detach().float().cpu().numpy()
    p = prob >= thr
    t = target >= 0.5
    tp = np.logical_and(p, t).sum(); fp = np.logical_and(p, ~t).sum()
    fn = np.logical_and(~p, t).sum(); tn = np.logical_and(~p, ~t).sum()
    precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1)
    return {
        "iou": float(tp / max(tp + fp + fn, 1)),
        "dice": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "precision": float(precision), "recall": float(recall),
        "f1": float(2 * precision * recall / max(precision + recall, 1e-12)),
        "pixel_acc": float((tp + tn) / max(tp + tn + fp + fn, 1)),
    }


# ---------------------------------------------------------------- image quality

def _gaussian_window(size=11, sigma=1.5, ch=3, device="cpu"):
    g = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).unsqueeze(1)
    w = (g @ g.t()).expand(ch, 1, size, size).contiguous()
    return w


@torch.no_grad()
def ssim(pred, target):
    """pred, target in [-1,1], (B,C,H,W). Returns per-image SSIM (B,)."""
    x, y = (pred + 1) / 2, (target + 1) / 2
    c = x.shape[1]
    w = _gaussian_window(ch=c, device=x.device)
    mu_x = F.conv2d(x, w, padding=5, groups=c); mu_y = F.conv2d(y, w, padding=5, groups=c)
    sxx = F.conv2d(x * x, w, padding=5, groups=c) - mu_x ** 2
    syy = F.conv2d(y * y, w, padding=5, groups=c) - mu_y ** 2
    sxy = F.conv2d(x * y, w, padding=5, groups=c) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return m.mean(dim=(1, 2, 3))


@torch.no_grad()
def psnr(pred, target):
    x, y = (pred + 1) / 2, (target + 1) / 2
    mse = ((x - y) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
    return 10 * torch.log10(1.0 / mse)


# ---------------------------------------------------------------- grouping helper

def by_group(values, groups):
    """Mean of `values` per group label. Used for per-cell (8 CCTV conditions) reporting."""
    values, groups = np.asarray(values, dtype=float), np.asarray(groups)
    return {str(g): float(values[groups == g].mean()) for g in np.unique(groups)}
