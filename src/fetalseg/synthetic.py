"""Échographies synthétiques au format HC18, pour les tests et l'intégration continue.

Ce ne sont PAS des données médicales : des ellipses brillantes (le crâne) dans un secteur
d'échographie bruité, avec un tracé d'annotation et un CSV identiques à ceux du vrai jeu.
Elles permettent de vérifier tout le pipeline (lecture, découpage, entraînement, mesure,
évaluation) sans télécharger HC18, et de contrôler la mesure sur une vérité exactement connue.

    python -m fetalseg.synthetic --out data/synthetic --n 60
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from .ellipse import Ellipse

W, H = 800, 540


def _sector_mask(rng) -> np.ndarray:
    """Secteur en éventail d'une sonde convexe."""
    m = np.zeros((H, W), np.uint8)
    apex = (W // 2, int(-0.25 * H))
    r_out = int(1.3 * H)
    half = rng.uniform(32, 40)
    cv2.ellipse(m, apex, (r_out, r_out), 90, -half, half, 1, -1)
    cv2.circle(m, apex, int(0.3 * H), 0, -1)
    return m


def render(ellipse: Ellipse, rng: np.random.Generator) -> np.ndarray:
    """Image en niveaux de gris : tissu texturé, crâne brillant, cerveau plus sombre, speckle."""
    sector = _sector_mask(rng)
    base = cv2.GaussianBlur(rng.random((H, W)).astype(np.float32), (0, 0), 3) * 0.35 + 0.15
    img = base.copy()
    inner = np.zeros((H, W), np.uint8)
    cv2.ellipse(inner, (int(ellipse.cx), int(ellipse.cy)), (int(ellipse.a), int(ellipse.b)),
                math.degrees(ellipse.angle), 0, 360, 1, -1)
    img[inner > 0] *= rng.uniform(0.4, 0.7)  # cerveau hypoéchogène
    ring = np.zeros((H, W), np.float32)
    thick = int(rng.uniform(6, 14))
    gap_start = rng.uniform(0, 360)
    cv2.ellipse(ring, (int(ellipse.cx), int(ellipse.cy)), (int(ellipse.a), int(ellipse.b)),
                math.degrees(ellipse.angle), gap_start + 25, gap_start + 360, 1.0, thick)  # crâne incomplet
    ring = cv2.GaussianBlur(ring, (0, 0), 2)
    img = np.maximum(img, ring * rng.uniform(0.7, 1.0))
    img *= 1 + 0.35 * rng.standard_normal((H, W)).astype(np.float32)  # speckle
    img = cv2.GaussianBlur(img, (3, 3), 0) * sector
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def random_ellipse(rng) -> Ellipse:
    a = rng.uniform(80, 230)
    b = a * rng.uniform(0.72, 0.92)
    return Ellipse(cx=rng.uniform(0.38, 0.62) * W, cy=rng.uniform(0.45, 0.62) * H, a=a, b=b,
                   angle=rng.uniform(-math.pi / 2, math.pi / 2))


def make_dataset(out: str | Path, n: int = 60, n_test: int = 10, seed: int = 0) -> Path:
    out = Path(out)
    rng = np.random.default_rng(seed)
    for split, count in (("training", n), ("test", n_test)):
        folder = out / f"{split}_set"
        folder.mkdir(parents=True, exist_ok=True)
        lines = []
        names = []
        exam = 0
        while len(names) < count:
            # comme HC18 : certains examens ont deux clichés (005_HC.png et 005_2HC.png)
            names.append(f"{exam:03d}_HC.png")
            if rng.random() < 0.3 and len(names) < count:
                names.append(f"{exam:03d}_2HC.png")
            exam += 1
        for name in names:
            e = random_ellipse(rng)
            px = rng.uniform(0.08, 0.3)
            cv2.imwrite(str(folder / name), render(e, rng))
            if split == "training":
                outline = np.zeros((H, W), np.uint8)
                cv2.ellipse(outline, (int(round(e.cx)), int(round(e.cy))), (int(round(e.a)), int(round(e.b))),
                            math.degrees(e.angle), 0, 360, 255, 2)
                cv2.imwrite(str(folder / name.replace(".png", "_Annotation.png")), outline)
                lines.append(f"{name},{px:.9f},{e.perimeter_mm(px):.2f}")
            else:
                lines.append(f"{name},{px:.9f}")
        header = "filename,pixel size(mm),head circumference (mm)" if split == "training" else "filename,pixel size(mm)"
        csv = out / ("training_set_pixel_size_and_HC.csv" if split == "training" else "test_set_pixel_size.csv")
        csv.write_text(header + "\n" + "\n".join(lines) + "\n")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Créer un jeu synthétique au format HC18")
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--n-test", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    print(make_dataset(a.out, a.n, a.n_test, a.seed))


if __name__ == "__main__":
    main()
