"""Évaluation à pleine résolution sur le pli de validation, comme pour un dossier réglementaire.

    python -m fetalseg.evaluate --checkpoint runs/unet_fold0/best.pt

Produit dans le dossier du modèle :
- predictions.csv : une ligne par image (périmètres prédit et de référence, DF, ADF, Dice, HD) ;
- summary.json    : moyennes avec intervalles de confiance à 95 % (bootstrap par examen) ;
- report.md       : rapport lisible, analyse par tranche de taille de tête et pires cas ;
- worst_cases.png : les 8 images les plus mal mesurées, référence en rouge, prédiction en vert ;
- bland_altman.png: accord entre mesure automatique et mesure de l'échographiste.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_index, read_gray, split_samples
from .ellipse import ellipse_from_annotation
from .inference import Predictor, overlay
from .metrics import image_metrics, summarize


def evaluate(checkpoint: str, data_root: str | None = None, tta: bool = True, out_dir: str | None = None,
             fov_aware: bool = True) -> dict:
    predictor = Predictor([checkpoint], tta=tta, fov_aware=fov_aware)
    from .inference import load_checkpoint

    _, cfg = load_checkpoint(checkpoint, predictor.device)
    root = data_root or cfg.data_root
    samples = load_index(root, "training")
    _, val = split_samples(samples, cfg.fold, cfg.n_folds, cfg.seed)
    out = Path(out_dir or Path(checkpoint).parent)
    out.mkdir(parents=True, exist_ok=True)

    rows, cache = [], {}
    for s in val:
        img = read_gray(s.image_path)
        ref = ellipse_from_annotation(read_gray(s.annotation_path))
        pred = predictor(img)
        m = image_metrics(pred.ellipse, ref, s.pixel_size_mm, img.shape, s.hc_mm)
        rows.append({"filename": s.name, "group": s.group, "pixel_size_mm": s.pixel_size_mm,
                     "confidence": pred.confidence, **m})
        pred.prob = None  # la carte de probabilités n'est plus utile : on libère la mémoire
        cache[s.name] = (img, pred, ref)

    df = pd.DataFrame(rows)
    df.to_csv(out / "predictions.csv", index=False)
    summary = summarize(rows, groups=df["group"].to_numpy())
    summary["checkpoint"] = str(checkpoint)
    summary["tta"] = tta
    summary["fov_aware"] = fov_aware
    summary["by_hc_tercile"] = _by_size(df)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    _worst_cases(df, cache, out / "worst_cases.png")
    _bland_altman(df, out / "bland_altman.png")
    (out / "report.md").write_text(_report(summary, df, cfg.name))
    print((out / "report.md").read_text())
    return summary


def _by_size(df: pd.DataFrame) -> list[dict]:
    """Erreur selon la taille de la tête : les petites têtes (début de grossesse) sont plus difficiles."""
    bins = pd.qcut(df["hc_ref_mm"], 3, labels=["petites", "moyennes", "grandes"], duplicates="drop")
    res = []
    for label, part in df.groupby(bins, observed=True):
        res.append({"tranche": str(label), "n": int(len(part)),
                    "hc_min_mm": float(part["hc_ref_mm"].min()), "hc_max_mm": float(part["hc_ref_mm"].max()),
                    "adf_mm": float(part["adf_mm"].mean()), "dice": float(part["dice"].mean())})
    return res


def _worst_cases(df: pd.DataFrame, cache: dict, path: Path, k: int = 8) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    worst = df.assign(_e=df["adf_mm"].fillna(np.inf)).nlargest(k, "_e")
    cols = 4
    rows = int(np.ceil(len(worst) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, (_, r) in zip(np.atleast_1d(axes).ravel(), worst.iterrows(), strict=False):
        img, pred, ref = cache[r["filename"]]
        ax.imshow(overlay(img, pred, ref))
        err = "échec" if r["failed"] else f"ADF {r['adf_mm']:.1f} mm"
        ax.set_title(f"{r['filename']} – {err}", fontsize=9)
    fig.suptitle("Pires cas (rouge : échographiste, vert : modèle)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _bland_altman(df: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df.dropna(subset=["hc_pred_mm"])
    mean = (d["hc_pred_mm"] + d["hc_ref_mm"]) / 2
    diff = d["hc_pred_mm"] - d["hc_ref_mm"]
    bias, sd = diff.mean(), diff.std()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(mean, diff, s=10, alpha=0.6, color="#2563eb")
    for y, ls in ((bias, "-"), (bias + 1.96 * sd, "--"), (bias - 1.96 * sd, "--")):
        ax.axhline(y, color="#111827", ls=ls, lw=1)
    ax.set_xlabel("Moyenne des deux mesures (mm)")
    ax.set_ylabel("Modèle − échographiste (mm)")
    ax.set_title(f"Bland-Altman : biais {bias:+.2f} mm, limites ±{1.96 * sd:.2f} mm")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _fmt(m: dict, unit: str = "", digits: int = 2) -> str:
    lo, hi = m["ci95"]
    return f"{m['mean']:.{digits}f}{unit} [IC 95 % : {lo:.{digits}f} – {hi:.{digits}f}]"


def _report(s: dict, df: pd.DataFrame, name: str) -> str:
    lines = [
        f"# Évaluation – {name}",
        "",
        f"{s['n_images']} images de validation (examens jamais vus à l'entraînement), "
        f"{s['n_failed']} sans mesure possible. Test-time augmentation : {'oui' if s['tta'] else 'non'} ; "
        f"ellipse ajustée hors bords du secteur : {'oui' if s['fov_aware'] else 'non'}.",
        "",
        "| Métrique | Valeur |",
        "|---|---|",
        f"| ADF : erreur absolue de périmètre | {_fmt(s['adf_mm'], ' mm')} |",
        f"| DF : biais de périmètre | {_fmt(s['df_mm'], ' mm')} |",
        f"| Dice | {_fmt(s['dice'], '', 4)} |",
        f"| Distance de Hausdorff | {_fmt(s['hd_mm'], ' mm')} |",
        f"| Mesures à ±2 mm / ±3 mm / ±5 mm | {s['within_2mm']:.1%} / {s['within_3mm']:.1%} / {s['within_5mm']:.1%} |",
        "",
        "## Par taille de tête",
        "",
        "| Tranche | Images | Périmètre (mm) | ADF (mm) | Dice |",
        "|---|---|---|---|---|",
    ]
    for t in s["by_hc_tercile"]:
        lines.append(f"| {t['tranche']} | {t['n']} | {t['hc_min_mm']:.0f} – {t['hc_max_mm']:.0f} | "
                     f"{t['adf_mm']:.2f} | {t['dice']:.4f} |")
    worst = df.assign(_e=df["adf_mm"].fillna(np.inf)).nlargest(5, "_e")
    lines += ["", "## Cinq pires cas", "", "| Image | ADF (mm) | Dice | Confiance |", "|---|---|---|---|"]
    for _, r in worst.iterrows():
        adf = "échec" if r["failed"] else f"{r['adf_mm']:.2f}"
        lines.append(f"| {r['filename']} | {adf} | {r['dice']:.3f} | {r['confidence']:.2f} |")
    lines += ["", "![Pires cas](worst_cases.png)", "", "![Bland-Altman](bland_altman.png)", ""]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Évaluer un modèle FetalSeg sur son pli de validation")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root")
    p.add_argument("--no-tta", action="store_true")
    p.add_argument("--no-fov", action="store_true",
                   help="ajuster l'ellipse sur tout le contour, bords du secteur compris")
    p.add_argument("--out-dir")
    a = p.parse_args(argv)
    evaluate(a.checkpoint, a.data_root, tta=not a.no_tta, out_dir=a.out_dir, fov_aware=not a.no_fov)


if __name__ == "__main__":
    main()
