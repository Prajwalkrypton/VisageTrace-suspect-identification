"""
DeoccNet: GAN 2.0 generator. Mask U-Net + gated U-Net.
"""

import torch
import torch.nn as nn

from visagetrace.nets.unet_attn import UNetAttn


class DeoccNet(nn.Module):
    """Returns (restored_image in [-1,1], mask_logits)."""

    def __init__(self, nf=64, mask_nf=32, depth=8, mask_depth=6, size=256, attn_res=32):
        super().__init__()
        self.mask_net = UNetAttn(in_ch=3, out_ch=1, nf=mask_nf, depth=mask_depth, size=size, attn_res=0,
                                 dropout=0.0)
        self.mask_net.final[-1] = nn.Identity()
        self.gen = UNetAttn(in_ch=4, out_ch=3, nf=nf, depth=depth, size=size, attn_res=attn_res, gated=True)

    def forward(self, x):
        mask_logits = self.mask_net(x)
        # Detach before gen: gen gradients (adv/L1/id/NCE) must not flow back into the
        # mask head — only the explicit bce_dice supervision should train mask_net.
        m = torch.sigmoid(mask_logits).detach()
        gen_out = self.gen(torch.cat([x, m], dim=1))
        # Composite: keep the real (visible) pixels from the input and repaint only the
        # occluded region. ArcFace identity lives in the unoccluded face; letting the
        # generator rewrite those pixels regresses identity below the GFPGAN baseline.
        # Compositing confines the GAN (and its hallucination) to the mask, where
        # reconstruction actually helps, and leaves visible identity cues untouched.
        # A convex blend of two [-1,1] tensors with m in [0,1] stays in [-1,1].
        out = x * (1.0 - m) + gen_out * m
        return out, mask_logits
