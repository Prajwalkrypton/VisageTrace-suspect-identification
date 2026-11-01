"""
Networks for VisageTrace.

UNetAttn       pix2pix-style U-Net (8 levels for 256x256) with one SAGAN self-attention
               block in the decoder and optional gated convolutions in the encoder.
PatchDiscriminator  70x70 PatchGAN with spectral norm, conditioned on the input image.
DeoccNet       GAN 2.0 generator: a small mask U-Net predicts the occlusion map, the
               main U-Net receives RGB + mask probability and restores the face.

Target location in repo: model/visagetrace/nets/
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class SelfAttention(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.q = nn.Conv2d(ch, ch // 8, 1)
        self.k = nn.Conv2d(ch, ch // 8, 1)
        self.v = nn.Conv2d(ch, ch, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, h, w = x.shape
        q = self.q(x).flatten(2).transpose(1, 2)            # b, hw, c/8
        k = self.k(x).flatten(2)                            # b, c/8, hw
        attn = torch.softmax(torch.bmm(q, k) / (k.shape[1] ** 0.5), dim=-1)
        v = self.v(x).flatten(2)                            # b, c, hw
        out = torch.bmm(v, attn.transpose(1, 2)).view(b, c, h, w)
        return x + self.gamma * out


class GatedConv2d(nn.Module):
    def __init__(self, cin, cout, k, s, p):
        super().__init__()
        self.feat = nn.Conv2d(cin, cout, k, s, p)
        self.gate = nn.Conv2d(cin, cout, k, s, p)

    def forward(self, x):
        return self.feat(x) * torch.sigmoid(self.gate(x))


class Down(nn.Module):
    def __init__(self, cin, cout, norm=True, gated=False):
        super().__init__()
        conv = GatedConv2d(cin, cout, 4, 2, 1) if gated else nn.Conv2d(cin, cout, 4, 2, 1, bias=not norm)
        self.block = nn.Sequential(
            conv,
            nn.InstanceNorm2d(cout, affine=True) if norm else nn.Identity(),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    """Nearest upsample + 3x3 conv (avoids the checkerboard of transposed conv)."""

    def __init__(self, cin, cout, dropout=0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(cin, cout, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(cout, affine=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNetAttn(nn.Module):
    def __init__(self, in_ch=1, out_ch=3, nf=64, depth=8, attn_res=32, size=256,
                 dropout=0.5, gated=False):
        super().__init__()
        chs = [min(nf * 2 ** i, nf * 8) for i in range(depth)]          # 64,128,256,512,512,...
        self.downs = nn.ModuleList()
        cin = in_ch
        for i, c in enumerate(chs):
            self.downs.append(Down(cin, c, norm=(0 < i < depth - 1), gated=gated))
            cin = c

        self.ups = nn.ModuleList()
        self.attn_index = None
        res = size // 2 ** depth
        for i in range(depth - 1):
            skip_c = chs[depth - 2 - i]
            in_c = chs[depth - 1] if i == 0 else chs[depth - 1 - i] * 2
            self.ups.append(Up(in_c, skip_c, dropout=dropout if i < 3 else 0.0))
            res *= 2
            if res == attn_res and self.attn_index is None:
                self.attn_index = i
        self.attn = SelfAttention(chs[depth - 2 - self.attn_index] * 2) if self.attn_index is not None else None
        self.final = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(chs[0] * 2, out_ch, 3, 1, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        skips = []
        for d in self.downs:
            x = d(x)
            skips.append(x)
        x = skips.pop()
        for i, u in enumerate(self.ups):
            x = torch.cat([u(x), skips.pop()], dim=1)
            if self.attn is not None and i == self.attn_index:
                x = self.attn(x)
        return self.final(x)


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


class DeoccNet(nn.Module):
    """Returns (restored_image in [-1,1], mask_logits)."""

    def __init__(self, nf=64, mask_nf=32, depth=8, mask_depth=6, size=256, attn_res=32):
        super().__init__()
        self.mask_net = UNetAttn(in_ch=3, out_ch=1, nf=mask_nf, depth=mask_depth, size=size, attn_res=0,
                                 dropout=0.0)
        self.mask_net.final[-1] = nn.Identity()            # raw logits
        self.gen = UNetAttn(in_ch=4, out_ch=3, nf=nf, depth=depth, size=size, attn_res=attn_res, gated=True)

    def forward(self, x):
        mask_logits = self.mask_net(x)
        # Detach before gen: gen gradients (adv/L1/id/NCE) must not flow back into the
        # mask head — only the explicit bce_dice supervision should train mask_net.
        m = torch.sigmoid(mask_logits).detach()
        out = self.gen(torch.cat([x, m], dim=1))
        return out, mask_logits


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def init_weights(m, gain=0.02):
    for mod in m.modules():
        if isinstance(mod, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(mod.weight, 0.0, gain)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)
        elif isinstance(mod, nn.InstanceNorm2d) and mod.affine:
            nn.init.normal_(mod.weight, 1.0, gain)
            nn.init.zeros_(mod.bias)
