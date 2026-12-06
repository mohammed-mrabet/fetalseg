"""Inférence à pleine résolution : image d'origine -> probabilités -> ellipse -> périmètre en mm.

Utilisé par l'évaluation, la soumission au challenge et la démo. Gère :
- le chargement d'un ou plusieurs points de contrôle (ensemble des plis de validation croisée) ;
- la test-time augmentation par miroir horizontal ;
- le retour exact à la géométrie de l'image d'origine avant l'ajustement de l'ellipse.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import Config
from .data import Letterbox, to_model_input
from .ellipse import Ellipse, field_of_view, fit_ellipse_to_mask
from .models import build_model


@dataclass
class Prediction:
    prob: np.ndarray | None  # (H, W) probabilités à la taille d'origine
    mask: np.ndarray  # (H, W) uint8
    ellipse: Ellipse | None
    confidence: float  # probabilité moyenne dans la région retenue

    def hc_mm(self, pixel_size_mm: float) -> float | None:
        return None if self.ellipse is None else self.ellipse.perimeter_mm(pixel_size_mm)


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[torch.nn.Module, Config]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = Config(**{**ckpt["config"], "input_size": tuple(ckpt["config"]["input_size"])})
    model = build_model(cfg.model, **cfg.model_kwargs)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, cfg


class Predictor:
    def __init__(self, checkpoints: list[str | Path], device: str | None = None, tta: bool = True,
                 threshold: float = 0.5, fov_aware: bool = True):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        loaded = [load_checkpoint(c, self.device) for c in checkpoints]
        self.models = [m for m, _ in loaded]
        sizes = {c.input_size for _, c in loaded}
        if len(sizes) != 1:
            raise ValueError(f"Points de contrôle avec des tailles d'entrée différentes : {sizes}")
        self.input_size = sizes.pop()
        self.tta = tta
        self.threshold = threshold
        self.fov_aware = fov_aware

    @torch.no_grad()
    def probabilities(self, gray: np.ndarray) -> np.ndarray:
        h, w = gray.shape
        out_w, out_h = self.input_size
        lb = Letterbox.fit(w, h, out_w, out_h)
        x = to_model_input(lb.apply(gray, out_w, out_h))[None].to(self.device)
        acc = torch.zeros((1, 1, out_h, out_w), device=self.device)
        n = 0
        for model in self.models:
            acc += torch.sigmoid(model(x).float())
            n += 1
            if self.tta:
                acc += torch.flip(torch.sigmoid(model(torch.flip(x, dims=[-1])).float()), dims=[-1])
                n += 1
        prob = (acc / n)[0, 0].cpu().numpy()
        return lb.invert(prob, cv2.INTER_LINEAR)

    def __call__(self, gray: np.ndarray) -> Prediction:
        prob = self.probabilities(gray)
        mask = (prob > self.threshold).astype(np.uint8)
        ell = fit_ellipse_to_mask(mask, fov=field_of_view(gray) if self.fov_aware else None)
        conf = float(prob[mask > 0].mean()) if mask.any() else 0.0
        return Prediction(prob=prob, mask=mask, ellipse=ell, confidence=conf)


def overlay(gray: np.ndarray, pred: Prediction, ref: Ellipse | None = None) -> np.ndarray:
    """Image couleur : ellipse prédite en vert, référence éventuelle en rouge."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    tint = rgb.copy()
    tint[pred.mask > 0] = (0, 160, 255)
    rgb = cv2.addWeighted(rgb, 0.8, tint, 0.2, 0)
    for ell, color in ((ref, (255, 60, 60)), (pred.ellipse, (40, 220, 90))):
        if ell is not None:
            cv2.ellipse(rgb, (int(ell.cx), int(ell.cy)), (int(ell.a), int(ell.b)),
                        float(np.degrees(ell.angle)), 0, 360, color, 2, cv2.LINE_AA)
    return rgb
