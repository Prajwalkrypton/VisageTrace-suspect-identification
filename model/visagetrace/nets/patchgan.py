"""
PatchDiscriminator: 70x70 PatchGAN with spectral norm.
"""

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


class PatchDiscriminator(nn.Module):
    """70x70 PatchGAN. Input is cat(condition, image). Output is a patch map of logits."""

    def __init__(self, in_ch=4, nf=64):
        super().__init__()
        sn = spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(in_ch, nf, 4, 2, 1)), nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(nf, nf * 2, 4, 2, 1)), nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(nf * 2, nf * 4, 4, 2, 1)), nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(nf * 4, nf * 8, 4, 1, 1)), nn.LeakyReLU(0.2, inplace=True),
            sn(nn.Conv2d(nf * 8, 1, 4, 1, 1)),
        )

    def forward(self, cond, img):
        return self.net(torch.cat([cond, img], dim=1))
