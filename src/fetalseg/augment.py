"""Augmentations adaptées à l'échographie, écrites avec NumPy et OpenCV.

Pourquoi pas une bibliothèque : les transformations doivent rester cohérentes entre l'image et
le masque, et certaines sont propres à l'échographie (bruit de speckle multiplicatif, gain
variable, ombres acoustiques). Les écrire ici les rend lisibles, testables et stables d'une
version de bibliothèque à l'autre.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class AugmentConfig:
    p_hflip: float = 0.5
    p_vflip: float = 0.2
    max_rotate_deg: float = 25.0
    scale_range: tuple[float, float] = (0.8, 1.15)
    max_shift: float = 0.08  # fraction de la largeur / hauteur
    p_gamma: float = 0.5
    gamma_range: tuple[float, float] = (0.7, 1.5)
    p_contrast: float = 0.5
    p_speckle: float = 0.5
    speckle_sigma: tuple[float, float] = (0.05, 0.25)
    p_blur: float = 0.2
    p_shadow: float = 0.25


class Augmenter:
    def __init__(self, cfg: AugmentConfig | None = None, seed: int | None = None):
        self.cfg = cfg or AugmentConfig()
        self.rng = np.random.default_rng(seed)

    def __call__(self, img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        img, mask = self.geometric(img, mask)
        img = self.photometric(img)
        return img, mask

    # --- transformations géométriques : appliquées à l'image ET au masque ---
    def geometric(self, img, mask):
        c, r = self.cfg, self.rng
        if r.random() < c.p_hflip:
            img, mask = img[:, ::-1], mask[:, ::-1]
        if r.random() < c.p_vflip:
            img, mask = img[::-1], mask[::-1]
        h, w = img.shape
        angle = r.uniform(-c.max_rotate_deg, c.max_rotate_deg)
        scale = r.uniform(*c.scale_range)
        tx, ty = r.uniform(-c.max_shift, c.max_shift) * w, r.uniform(-c.max_shift, c.max_shift) * h
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        m[:, 2] += (tx, ty)
        img = cv2.warpAffine(np.ascontiguousarray(img), m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        mask = cv2.warpAffine(np.ascontiguousarray(mask), m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        return img, mask

    # --- transformations d'intensité : image seule ---
    def photometric(self, img):
        c, r = self.cfg, self.rng
        x = img.astype(np.float32) / 255.0
        if r.random() < c.p_gamma:
            x = np.power(x, r.uniform(*c.gamma_range))
        if r.random() < c.p_contrast:  # gain et décalage, comme un réglage de l'échographe
            x = x * r.uniform(0.75, 1.3) + r.uniform(-0.08, 0.08)
        if r.random() < c.p_speckle:  # bruit de speckle : multiplicatif, typique de l'échographie
            sigma = r.uniform(*c.speckle_sigma)
            x = x * (1 + sigma * r.standard_normal(x.shape).astype(np.float32))
        if r.random() < c.p_shadow:
            x = self._acoustic_shadow(x)
        if r.random() < c.p_blur:
            k = int(r.choice([3, 5]))
            x = cv2.GaussianBlur(x, (k, k), 0)
        return (np.clip(x, 0, 1) * 255).astype(np.uint8)

    def _acoustic_shadow(self, x):
        """Bande sombre en éventail, comme l'ombre portée derrière un os."""
        h, w = x.shape
        r = self.rng
        apex_x = r.uniform(0.2, 0.8) * w
        theta = r.uniform(-0.6, 0.6)
        width = r.uniform(0.04, 0.12)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ang = np.arctan2(xx - apex_x, yy + 1.0)
        band = np.abs(ang - theta) < width
        start = r.uniform(0.3, 0.7) * h
        shadow = band & (yy > start)
        out = x.copy()
        out[shadow] *= r.uniform(0.2, 0.6)
        return out


def hflip_tta(fn, x):
    """Moyenne des probabilités sur l'image et son miroir horizontal (test-time augmentation)."""
    import torch

    p = torch.sigmoid(fn(x))
    p_flip = torch.sigmoid(fn(torch.flip(x, dims=[-1])))
    return (p + torch.flip(p_flip, dims=[-1])) / 2


__all__ = ["AugmentConfig", "Augmenter", "hflip_tta"]
