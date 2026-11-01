"""
Losses for GAN 1.0 and GAN 2.0.

Images are tensors in [-1, 1], shape (B, 3, 256, 256), canonical aligned frame.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- adversarial

def lsgan_d_loss(d_real, d_fake):
    return 0.5 * (F.mse_loss(d_real, torch.ones_like(d_real)) +
                  F.mse_loss(d_fake, torch.zeros_like(d_fake)))


def lsgan_g_loss(d_fake):
    return F.mse_loss(d_fake, torch.ones_like(d_fake))


# ---------------------------------------------------------------- reconstruction

def weighted_l1(pred, target, weight_map=None):
    """weight_map: (B,1,H,W), e.g. 5 inside the occlusion mask, 1 elsewhere."""
    diff = (pred - target).abs()
    if weight_map is None:
        return diff.mean()
    return (diff * weight_map).sum() / (weight_map.sum() * pred.shape[1] + 1e-8)


class VGGPerceptual(nn.Module):
    """L1 between VGG16 features at relu1_2, relu2_2, relu3_3, relu4_3."""

    def __init__(self, weights="IMAGENET1K_V1", layer_weights=(1.0, 1.0, 1.0, 1.0)):
        super().__init__()
        from torchvision.models import vgg16
        feats = vgg16(weights=weights).features.eval()
        for p in feats.parameters():
            p.requires_grad_(False)
        cuts = [4, 9, 16, 23]
        self.slices = nn.ModuleList()
        prev = 0
        for c in cuts:
            self.slices.append(feats[prev:c])
            prev = c
        self.layer_weights = layer_weights
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _prep(self, x):
        return ((x + 1) / 2 - self.mean) / self.std

    def forward(self, pred, target):
        x, y = self._prep(pred), self._prep(target)
        loss = 0.0
        for w, s in zip(self.layer_weights, self.slices):
            x, y = s(x), s(y)
            loss = loss + w * F.l1_loss(x, y)
        return loss


# ---------------------------------------------------------------- identity

def identity_loss(emb_fake, emb_real):
    """1 - cosine. Both inputs L2-normalised."""
    return (1 - (emb_fake * emb_real).sum(dim=1)).mean()


def info_nce_bank(emb_fake, target_idx, bank, tau=0.07):
    """Retrieval loss against a memory bank of all TRAIN identities.

    emb_fake   (B, D) normalised embeddings of generated faces
    target_idx (B,)   row index of each sample's own identity in the bank
    bank       (N, D) normalised embeddings of the ground-truth train photos (precomputed, frozen)
    """
    logits = emb_fake @ bank.t() / tau
    return F.cross_entropy(logits, target_idx)


def ramp(epoch, start, end, max_w):
    """Linear ramp of a loss weight from 0 at `start` to `max_w` at `end`."""
    if epoch <= start:
        return 0.0
    if epoch >= end:
        return max_w
    return max_w * (epoch - start) / (end - start)


# ---------------------------------------------------------------- mask head

def bce_dice_loss(logits, target, eps=1.0):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    union = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = 1 - ((2 * inter + eps) / (union + eps)).mean()
    return bce + dice
