"""Métriques du challenge HC18 et intervalles de confiance.

Pour chaque image :
- DF  : différence de périmètre (prédit - référence), en mm ; son signe révèle un biais ;
- ADF : différence absolue, en mm ; c'est la métrique de classement du challenge ;
- DSC : coefficient de Dice entre l'ellipse prédite et l'ellipse de référence ;
- HD  : distance de Hausdorff entre les deux contours, en mm (pire écart local).

Les moyennes sont accompagnées d'un intervalle de confiance à 95 % obtenu par bootstrap
« par examen » : on rééchantillonne des examens entiers, pas des images, car les clichés d'un
même examen ne sont pas indépendants.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.spatial import cKDTree

from .ellipse import Ellipse, draw_filled


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * np.logical_and(a, b).sum() / s)


def ellipse_contour_points(e: Ellipse, n: int = 720) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ca, sa = np.cos(e.angle), np.sin(e.angle)
    x = e.cx + e.a * np.cos(t) * ca - e.b * np.sin(t) * sa
    y = e.cy + e.a * np.cos(t) * sa + e.b * np.sin(t) * ca
    return np.stack([x, y], axis=1)


def hausdorff_mm(pred: Ellipse, ref: Ellipse, pixel_size_mm: float) -> float:
    """Distance de Hausdorff symétrique entre deux contours d'ellipse échantillonnés finement."""
    p, r = ellipse_contour_points(pred), ellipse_contour_points(ref)
    d1 = cKDTree(r).query(p)[0].max()
    d2 = cKDTree(p).query(r)[0].max()
    return float(max(d1, d2) * pixel_size_mm)


def image_metrics(
    pred: Ellipse | None, ref: Ellipse, pixel_size_mm: float, shape: tuple[int, int], hc_ref_mm: float | None = None
) -> dict:
    """Métriques d'une image. `hc_ref_mm` : HC officiel du CSV (sinon, celui de l'ellipse de référence)."""
    hc_ref = hc_ref_mm if hc_ref_mm is not None and np.isfinite(hc_ref_mm) else ref.perimeter_mm(pixel_size_mm)
    if pred is None:
        return {"hc_pred_mm": np.nan, "hc_ref_mm": hc_ref, "df_mm": np.nan, "adf_mm": np.nan,
                "dice": 0.0, "hd_mm": np.nan, "failed": True}
    hc_pred = pred.perimeter_mm(pixel_size_mm)
    return {
        "hc_pred_mm": hc_pred,
        "hc_ref_mm": hc_ref,
        "df_mm": hc_pred - hc_ref,
        "adf_mm": abs(hc_pred - hc_ref),
        "dice": dice(draw_filled(pred, shape), draw_filled(ref, shape)),
        "hd_mm": hausdorff_mm(pred, ref, pixel_size_mm),
        "failed": False,
    }


def bootstrap_ci(values, groups=None, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0, stat=np.nanmean):
    """Intervalle de confiance (1 - alpha) de `stat`, bootstrap par groupe si `groups` est fourni."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    if groups is None:
        groups = np.arange(len(values))
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    stats = np.empty(n_boot)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # tirage composé uniquement d'échecs (NaN)
        for i in range(n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([members[g] for g in pick])
            stats[i] = stat(values[idx])
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(stat(values)), float(lo), float(hi)


def summarize(rows: list[dict], groups=None) -> dict:
    """Résumé d'un jeu d'évaluation : moyennes ± IC 95 %, écarts-types, taux d'échec."""
    import pandas as pd

    df = pd.DataFrame(rows)
    out = {"n_images": len(df), "n_failed": int(df["failed"].sum())}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # colonnes vides si toutes les mesures échouent
        for col in ("adf_mm", "df_mm", "dice", "hd_mm"):
            mean, lo, hi = bootstrap_ci(df[col].to_numpy(), groups)
            out[col] = {"mean": mean, "ci95": [lo, hi], "std": float(np.nanstd(df[col])),
                        "median": float(np.nanmedian(df[col]))}
    # part des mesures dans une tolérance cliniquement parlante
    adf = df["adf_mm"].to_numpy()
    for tol in (2.0, 3.0, 5.0):
        out[f"within_{tol:g}mm"] = float(np.nanmean(adf <= tol))
    return out
