"""Modèles pré-entraînés, via Hugging Face (téléchargés au premier usage).

- SegFormer (Xie et al., 2021) : encodeur Transformer hiérarchique pré-entraîné sur ImageNet,
  décodeur léger. Sortie au quart de la résolution, remise à la taille d'entrée.
- DINOv2 (Oquab et al., 2023) : foundation model auto-supervisé. On le teste de deux façons,
  comme on évalue tout foundation model : encodeur figé (sonde linéaire améliorée, mesure la
  qualité des features telles quelles) puis affiné (fine-tuning complet, lr réduit).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _require_transformers():
    try:
        import transformers  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise ImportError("Ces modèles demandent `pip install transformers`") from e


class SegFormer(nn.Module):
    def __init__(self, checkpoint: str = "nvidia/mit-b2", pretrained: bool = True):
        super().__init__()
        _require_transformers()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        if pretrained:
            self.net = SegformerForSemanticSegmentation.from_pretrained(
                checkpoint, num_labels=1, ignore_mismatched_sizes=True
            )
        else:  # architecture seule, poids aléatoires (tests hors ligne)
            self.net = SegformerForSemanticSegmentation(SegformerConfig(num_labels=1))

    def forward(self, x):
        logits = self.net(pixel_values=x).logits  # (B, 1, H/4, W/4)
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def param_groups(self, lr: float):
        enc = [p for n, p in self.named_parameters() if ".segformer." in n]
        dec = [p for n, p in self.named_parameters() if ".segformer." not in n]
        return [{"params": enc, "lr": lr}, {"params": dec, "lr": lr * 10}]


class DINOv2Seg(nn.Module):
    """Encodeur DINOv2 + décodeur convolutif progressif.

    Les features de 4 couches intermédiaires sont concaténées (meilleur compromis détails /
    sémantique que la dernière couche seule), projetées, puis remontées en résolution par
    étapes de x2 avec un rappel de l'image d'entrée pour retrouver les contours fins.
    """

    def __init__(self, checkpoint: str = "facebook/dinov2-small", freeze_backbone: bool = True,
                 layers=(3, 6, 9, 12), pretrained: bool = True):
        super().__init__()
        _require_transformers()
        from transformers import Dinov2Config, Dinov2Model

        if pretrained:
            self.backbone = Dinov2Model.from_pretrained(checkpoint)
        else:  # architecture de dinov2-small, poids aléatoires (tests hors ligne)
            self.backbone = Dinov2Model(Dinov2Config(hidden_size=384, num_hidden_layers=12,
                                                     num_attention_heads=6, patch_size=14))
        self.layers = layers
        self.patch = self.backbone.config.patch_size
        dim = self.backbone.config.hidden_size
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.proj = nn.Sequential(nn.Conv2d(dim * len(layers), 256, 1), nn.GroupNorm(8, 256), nn.GELU())
        self.up = nn.ModuleList(
            nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.GELU())
            for cin, cout in [(256, 128), (128, 64), (64, 32)]
        )
        self.refine = nn.Sequential(nn.Conv2d(32 + 3, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU())
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        gh, gw = h // self.patch, w // self.patch
        xin = F.interpolate(x, size=(gh * self.patch, gw * self.patch), mode="bilinear", align_corners=False)
        with torch.set_grad_enabled(not self.freeze_backbone and self.training):
            out = self.backbone(pixel_values=xin, output_hidden_states=True)
        feats = []
        for i in self.layers:
            t = out.hidden_states[i][:, 1:]  # sans le jeton [CLS]
            t = t[:, -gh * gw :]  # sans jetons de registre éventuels
            feats.append(t.transpose(1, 2).reshape(x.shape[0], -1, gh, gw))
        y = self.proj(torch.cat(feats, dim=1))
        for block in self.up:
            y = block(F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False))
        y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
        y = self.refine(torch.cat([y, x], dim=1))
        return self.head(y)

    def param_groups(self, lr: float):
        head = [p for n, p in self.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
        groups = [{"params": head, "lr": lr}]
        if not self.freeze_backbone:
            groups.append({"params": list(self.backbone.parameters()), "lr": lr * 0.1})
        return groups
