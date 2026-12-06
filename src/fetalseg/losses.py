"""Fonction de perte : entropie croisée binaire + Dice.

La BCE donne des gradients stables pixel par pixel ; le Dice optimise directement le
recouvrement de la région, ce qui compte pour la mesure (le contour de l'ellipse).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(logits)
    dims = tuple(range(1, p.ndim))
    inter = (p * target).sum(dims)
    union = p.sum(dims) + target.sum(dims)
    return (1 - (2 * inter + eps) / (union + eps)).mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5, aux_weight: float = 0.3):
        super().__init__()
        self.bce_weight = bce_weight
        self.aux_weight = aux_weight

    def single(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target)
        return self.bce_weight * bce + (1 - self.bce_weight) * soft_dice_loss(logits, target)

    def forward(self, output, target):
        if isinstance(output, tuple):  # supervision profonde du U-Net
            main, aux = output
            loss = self.single(main, target)
            if aux:
                loss = loss + self.aux_weight * sum(self.single(a, target) for a in aux) / len(aux)
            return loss
        return self.single(output, target)
