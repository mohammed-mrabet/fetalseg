"""Démo web : déposer une échographie, obtenir le contour de la tête et le périmètre crânien.

    python app.py --checkpoints runs/unet_fold0/best.pt

Démonstration technique uniquement : ce n'est pas un dispositif médical, aucune décision
clinique ne doit être prise à partir de ce résultat.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from fetalseg.inference import Predictor, overlay  # noqa: E402

WARNING = ("Démonstration technique, pas un dispositif médical. "
           "Les mesures ne doivent pas être utilisées pour une décision clinique.")


def pixel_sizes(csv_path: str | None) -> dict[str, float]:
    """Taille de pixel de chaque image, lue dans le CSV de HC18 (colonne « pixel size(mm) »)."""
    if not csv_path:
        return {}
    import pandas as pd

    df = pd.read_csv(csv_path)
    fcol = next(c for c in df.columns if "filename" in c.lower())
    pcol = next(c for c in df.columns if "pixel" in c.lower())
    return dict(zip(df[fcol].astype(str).str.strip(), df[pcol].astype(float), strict=True))


def build_demo(checkpoints: list[str], examples: list[str] | None = None, pixel_csv: str | None = None):
    import gradio as gr

    predictor = Predictor(checkpoints)

    def run(image, pixel_size_mm):
        if image is None:
            return None, "Déposez une image."
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        pred = predictor(gray.astype(np.uint8))
        if pred.ellipse is None:
            return overlay(gray, pred), "Aucune tête détectée : image hors du plan standard ou de mauvaise qualité."
        hc = pred.hc_mm(float(pixel_size_mm))
        e = pred.ellipse
        text = (f"**Périmètre crânien estimé : {hc:.1f} mm**\n\n"
                f"Demi-axes : {e.a * pixel_size_mm:.1f} mm et {e.b * pixel_size_mm:.1f} mm · "
                f"confiance moyenne du modèle : {pred.confidence:.2f}\n\n_{WARNING}_")
        return overlay(gray, pred), text

    with gr.Blocks(title="FetalSeg") as demo:
        gr.Markdown("# FetalSeg – segmentation de la tête fœtale et périmètre crânien\n" + WARNING)
        with gr.Row():
            with gr.Column():
                img = gr.Image(label="Échographie (plan standard du périmètre crânien)", type="numpy")
                px = gr.Number(label="Taille d'un pixel (mm)", value=0.15, precision=4)
                btn = gr.Button("Mesurer", variant="primary")
            with gr.Column():
                out_img = gr.Image(label="Contour prédit (vert)")
                out_txt = gr.Markdown()
        btn.click(run, [img, px], [out_img, out_txt])
        if examples:
            sizes = pixel_sizes(pixel_csv)
            gr.Examples([[e, round(sizes.get(Path(e).name, 0.15), 4)] for e in examples], [img, px])
    return demo


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--examples", nargs="*")
    p.add_argument("--pixel-csv", help="CSV HC18 donnant la taille de pixel des images d'exemple")
    p.add_argument("--share", action="store_true", help="lien public temporaire (Colab, Kaggle)")
    a = p.parse_args()
    build_demo(a.checkpoints, a.examples, a.pixel_csv).launch(share=a.share)
