"""U-Net écrit en PyTorch, sans bibliothèque de segmentation : la référence du projet.

Améliorations par rapport au U-Net d'origine (Ronneberger et al., 2015) :
- normalisation de groupe (stable avec de petits lots, contrairement à BatchNorm) ;
- blocs résiduels dans l'encodeur et le décodeur ;
- sur-échantillonnage bilinéaire + convolution, au lieu de convolutions transposées
  (pas d'artefacts en damier) ;
- supervision profonde optionnelle : une sortie auxiliaire par niveau du décodeur.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _norm(ch: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=min(8, ch), num_channels=ch)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.n1 = _norm(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.n2 = _norm(cout)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.skip = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()

    def forward(self, x):
        h = F.silu(self.n1(self.conv1(x)))
        h = self.drop(h)
        h = self.n2(self.conv2(h))
        return F.silu(h + self.skip(x))


class Up(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int, dropout: float = 0.0):
        super().__init__()
        self.reduce = nn.Conv2d(cin, cout, 1, bias=False)
        self.block = ResBlock(cout + cskip, cout, dropout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([self.reduce(x), skip], dim=1))


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        base: int = 32,
        depth: int = 4,
        dropout: float = 0.1,
        deep_supervision: bool = True,
    ):
        super().__init__()
        chans = [base * 2**i for i in range(depth + 1)]  # 32, 64, 128, 256, 512
        self.stem = ResBlock(in_channels, chans[0])
        self.downs = nn.ModuleList(ResBlock(chans[i], chans[i + 1], dropout if i >= 2 else 0.0) for i in range(depth))
        self.ups = nn.ModuleList(
            Up(chans[i + 1], chans[i], chans[i], dropout if i >= 2 else 0.0) for i in reversed(range(depth))
        )
        self.head = nn.Conv2d(chans[0], 1, 1)
        self.deep_supervision = deep_supervision
        self.aux_heads = nn.ModuleList(nn.Conv2d(chans[i], 1, 1) for i in reversed(range(1, depth)))

    def forward(self, x):
        size = x.shape[-2:]
        skips = [self.stem(x)]
        h = skips[0]
        for down in self.downs:
            h = down(F.max_pool2d(h, 2))
            skips.append(h)
        h = skips.pop()
        aux = []
        for i, up in enumerate(self.ups):
            h = up(h, skips.pop())
            if self.training and self.deep_supervision and i < len(self.aux_heads):
                aux.append(F.interpolate(self.aux_heads[i](h), size=size, mode="bilinear", align_corners=False))
        out = self.head(h)
        if self.training and self.deep_supervision:
            return out, aux
        return out
