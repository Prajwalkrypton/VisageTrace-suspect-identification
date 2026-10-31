"""
Differentiable augmentation for data-efficient GAN training (Zhao et al., NeurIPS 2020),
adapted for conditional pairs: geometric ops (translation, cutout) are applied identically
to the condition and the image, colour ops only to the image channels.

Use it on BOTH real and fake pairs, in BOTH the D step and the G step.

Target location in repo: model/visagetrace/train/diffaug.py
"""

import torch
import torch.nn.functional as F


def _brightness(x):
    return x + (torch.rand(x.size(0), 1, 1, 1, device=x.device) - 0.5)


def _saturation(x):
    mean = x.mean(dim=1, keepdim=True)
    return (x - mean) * (torch.rand(x.size(0), 1, 1, 1, device=x.device) * 2) + mean


def _contrast(x):
    mean = x.mean(dim=[1, 2, 3], keepdim=True)
    return (x - mean) * (torch.rand(x.size(0), 1, 1, 1, device=x.device) + 0.5) + mean


def _translation(x, ratio=0.125):
    b, _, h, w = x.shape
    sx, sy = int(w * ratio + 0.5), int(h * ratio + 0.5)
    tx = torch.randint(-sx, sx + 1, (b, 1, 1), device=x.device)
    ty = torch.randint(-sy, sy + 1, (b, 1, 1), device=x.device)
    gb, gy, gx = torch.meshgrid(torch.arange(b, device=x.device), torch.arange(h, device=x.device),
                                torch.arange(w, device=x.device), indexing="ij")
    gy = torch.clamp(gy + ty + 1, 0, h + 1)
    gx = torch.clamp(gx + tx + 1, 0, w + 1)
    padded = F.pad(x, [1, 1, 1, 1])
    return padded.permute(0, 2, 3, 1)[gb, gy, gx].permute(0, 3, 1, 2).contiguous()


def _cutout(x, ratio=0.25):
    b, _, h, w = x.shape
    ch, cw = int(h * ratio + 0.5), int(w * ratio + 0.5)
    oy = torch.randint(0, h + (1 - ch % 2), (b, 1, 1), device=x.device)
    ox = torch.randint(0, w + (1 - cw % 2), (b, 1, 1), device=x.device)
    gb, gy, gx = torch.meshgrid(torch.arange(b, device=x.device), torch.arange(ch, device=x.device),
                                torch.arange(cw, device=x.device), indexing="ij")
    gy = torch.clamp(gy + oy - ch // 2, 0, h - 1)
    gx = torch.clamp(gx + ox - cw // 2, 0, w - 1)
    mask = torch.ones(b, h, w, dtype=x.dtype, device=x.device)
    mask[gb, gy, gx] = 0
    return x * mask.unsqueeze(1)


def diff_augment_pair(cond, img, policy="color,translation,cutout", p=1.0):
    """Augment a (condition, image) pair consistently. Returns (cond_aug, img_aug).

    p is the probability per batch of applying the policy. Raise it if D overfits,
    lower it if outputs start showing augmentation artefacts (leaking).
    """
    if not policy or torch.rand(1).item() > p:
        return cond, img
    ops = policy.split(",")
    if "color" in ops:
        img = _contrast(_saturation(_brightness(img)))
    x = torch.cat([cond, img], dim=1)
    if "translation" in ops:
        x = _translation(x)
    if "cutout" in ops:
        x = _cutout(x)
    return x[:, :cond.shape[1]], x[:, cond.shape[1]:]
