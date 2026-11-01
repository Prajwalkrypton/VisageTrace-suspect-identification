"""
UNetAttn, SelfAttention, GatedConv2d, Down, Up, count_params, init_weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.q = nn.Conv2d(ch, ch // 8, 1)
        self.k = nn.Conv2d(ch, ch // 8, 1)
        self.v = nn.Conv2d(ch, ch, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, h, w = x.shape
        q = self.q(x).flatten(2).transpose(1, 2)
        k = self.k(x).flatten(2)
        attn = torch.softmax(torch.bmm(q, k) / (k.shape[1] ** 0.5), dim=-1)
        v = self.v(x).flatten(2)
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
        chs = [min(nf * 2 ** i, nf * 8) for i in range(depth)]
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
