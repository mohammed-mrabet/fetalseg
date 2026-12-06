"""Fabrique de modèles : un nom dans la configuration, un modèle prêt à entraîner."""

from __future__ import annotations

from torch import nn

from .unet import UNet


def build_model(name: str, **kwargs) -> nn.Module:
    name = name.lower()
    if name == "unet":
        return UNet(**kwargs)
    if name == "segformer":
        from .pretrained import SegFormer

        return SegFormer(**kwargs)
    if name in ("dinov2", "dinov2_frozen", "dinov2_finetune"):
        from .pretrained import DINOv2Seg

        if name == "dinov2_frozen":
            kwargs.setdefault("freeze_backbone", True)
        if name == "dinov2_finetune":
            kwargs.setdefault("freeze_backbone", False)
        return DINOv2Seg(**kwargs)
    raise ValueError(f"Modèle inconnu : {name} (unet, segformer, dinov2_frozen, dinov2_finetune)")


def param_groups(model: nn.Module, lr: float):
    if hasattr(model, "param_groups"):
        return model.param_groups(lr)
    return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


__all__ = ["UNet", "build_model", "param_groups", "count_parameters"]
