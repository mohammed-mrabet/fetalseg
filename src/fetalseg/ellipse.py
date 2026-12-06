"""Du masque à la mesure clinique : ajustement d'ellipse et périmètre crânien en millimètres.

Le périmètre crânien (HC, head circumference) est mesuré en clinique comme le périmètre d'une
ellipse posée sur la face externe de l'os du crâne. Le modèle produit un masque ; on en extrait
le plus grand contour, on y ajuste une ellipse par moindres carrés (OpenCV), puis on calcule son
périmètre avec la seconde approximation de Ramanujan (erreur relative < 1e-9 pour ces formes).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Ellipse:
    """Ellipse en pixels : centre, demi-axes (a >= b) et angle du grand axe en radians."""

    cx: float
    cy: float
    a: float
    b: float
    angle: float

    def perimeter_px(self) -> float:
        return ramanujan_perimeter(self.a, self.b)

    def perimeter_mm(self, pixel_size_mm: float) -> float:
        return self.perimeter_px() * pixel_size_mm

    def scaled(self, factor: float) -> Ellipse:
        """Même ellipse dans une image redimensionnée d'un facteur `factor`."""
        return Ellipse(self.cx * factor, self.cy * factor, self.a * factor, self.b * factor, self.angle)

    def to_mm(self, pixel_size_mm: float) -> dict:
        """Format de soumission du challenge HC18 (centre et demi-axes en mm, angle en radians)."""
        return {
            "center_x_mm": self.cx * pixel_size_mm,
            "center_y_mm": self.cy * pixel_size_mm,
            "semi_axes_a_mm": self.a * pixel_size_mm,
            "semi_axes_b_mm": self.b * pixel_size_mm,
            "angle_rad": self.angle,
        }

    def as_dict(self) -> dict:
        return asdict(self)


def ramanujan_perimeter(a: float, b: float) -> float:
    """Périmètre d'une ellipse de demi-axes a et b (seconde formule de Ramanujan)."""
    if a <= 0 or b <= 0:
        return 0.0
    h = ((a - b) / (a + b)) ** 2
    return math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))


def _from_cv2(box: tuple) -> Ellipse:
    (cx, cy), (w, h), angle_deg = box
    # OpenCV renvoie les axes complets ; l'angle est celui de l'axe `w`.
    if w >= h:
        a, b, ang = w / 2, h / 2, math.radians(angle_deg)
    else:
        a, b, ang = h / 2, w / 2, math.radians(angle_deg + 90)
    ang = (ang + math.pi / 2) % math.pi - math.pi / 2  # ramené dans [-pi/2, pi/2[
    return Ellipse(float(cx), float(cy), float(a), float(b), float(ang))


def fit_ellipse_to_points(points_xy: np.ndarray) -> Ellipse | None:
    """Ajuste une ellipse à un nuage de points (N, 2) en coordonnées (x, y)."""
    if points_xy is None or len(points_xy) < 5:
        return None
    pts = np.asarray(points_xy, dtype=np.float32).reshape(-1, 1, 2)
    return _from_cv2(cv2.fitEllipse(pts))


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Garde la plus grande composante connexe (supprime les petites fausses détections)."""
    m = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == biggest).astype(np.uint8)


def field_of_view(gray: np.ndarray, margin: int = 6) -> np.ndarray:
    """Zone réellement imagée par la sonde (le secteur), réduite d'une petite marge.

    En dehors du secteur, l'image est exactement noire : on ne sait pas où passe le crâne.
    À l'intérieur, le liquide amniotique est aussi très sombre ; ces « trous » entourés de
    tissu sont rebouchés pour ne pas être pris pour l'extérieur du secteur.
    """
    from scipy.ndimage import binary_fill_holes

    raw = (gray > 3).astype(np.uint8)
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # pixels de bruit isolés
    fov = largest_component(raw)
    fov = cv2.morphologyEx(fov, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    fov = binary_fill_holes(fov).astype(np.uint8)
    if margin > 0:
        fov = cv2.erode(fov, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8))
        fov[:margin, :] = 0
        fov[-margin:, :] = 0
        fov[:, :margin] = 0
        fov[:, -margin:] = 0
    return fov


def fit_ellipse_to_mask(mask: np.ndarray, min_area: int = 50, fov: np.ndarray | None = None) -> Ellipse | None:
    """Ellipse ajustée au contour externe de la plus grande région du masque.

    Si `fov` (zone imagée) est fourni, les points du contour situés au bord du secteur ou de
    l'image sont écartés : quand la tête dépasse du champ, ce bord est une coupure de l'image,
    pas le crâne. L'ellipse est alors extrapolée à partir de la partie visible du crâne.

    Renvoie None si le masque est vide ou trop petit pour une mesure fiable : dans ce cas
    l'image doit être signalée (pas de mesure inventée).
    """
    m = largest_component(mask)
    if int(m.sum()) < min_area:
        return None
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    pts = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if fov is not None:
        inside = fov[pts[:, 1], pts[:, 0]] > 0
        # on n'écarte le bord que s'il reste assez de crâne visible pour un ajustement stable
        if inside.sum() >= max(20, 0.3 * len(pts)):
            pts = pts[inside]
    return fit_ellipse_to_points(pts)


def ellipse_from_annotation(outline: np.ndarray) -> Ellipse | None:
    """HC18 fournit le tracé de l'ellipse (un trait fin), pas une région pleine.

    On ajuste une ellipse sur les pixels du tracé. C'est plus robuste qu'un remplissage de trous,
    qui échoue quand l'ellipse sort de l'image et que le tracé n'est donc pas fermé.
    """
    ys, xs = np.nonzero(outline > 0)
    if len(xs) < 5:
        return None
    return fit_ellipse_to_points(np.stack([xs, ys], axis=1))


def draw_filled(ellipse: Ellipse, shape: tuple[int, int]) -> np.ndarray:
    """Masque binaire (H, W) de l'ellipse pleine."""
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.ellipse(
        mask,
        (int(round(ellipse.cx)), int(round(ellipse.cy))),
        (max(1, int(round(ellipse.a))), max(1, int(round(ellipse.b)))),
        math.degrees(ellipse.angle),
        0,
        360,
        1,
        thickness=-1,
    )
    return mask
