"""Prédictions sur le jeu de test HC18 au format de soumission du challenge.

    python -m fetalseg.submit --checkpoints runs/unet_fold*/best.pt --out submission.csv

Les annotations du jeu de test ne sont pas publiques : seul le site du challenge
(hc18.grand-challenge.org) peut calculer le score. C'est le seul chiffre vraiment indépendant
du projet. Vérifiez sur le site le format exact attendu avant d'envoyer le fichier.

Une image sans région détectée reçoit l'ellipse moyenne des autres prédictions, et elle est
listée à part : on ne cache pas un échec.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .data import load_index, read_gray
from .inference import Predictor


def submit(checkpoints: list[str], data_root: str, out: str, tta: bool = True) -> pd.DataFrame:
    predictor = Predictor(checkpoints, tta=tta)
    rows, failed = [], []
    for s in load_index(data_root, "test"):
        pred = predictor(read_gray(s.image_path))
        if pred.ellipse is None:
            failed.append(s.name)
            rows.append({"filename": s.name, "_px": s.pixel_size_mm})
            continue
        rows.append({"filename": s.name, **pred.ellipse.to_mm(s.pixel_size_mm), "_px": s.pixel_size_mm})
    cols = ["center_x_mm", "center_y_mm", "semi_axes_a_mm", "semi_axes_b_mm", "angle_rad"]
    df = pd.DataFrame(rows).reindex(columns=["filename", *cols, "_px"])
    if len(failed) == len(df):
        raise RuntimeError("Aucune tête détectée sur le jeu de test : le modèle n'est pas exploitable.")
    if failed:
        df[cols] = df[cols].fillna(df[cols].mean())
        print(f"{len(failed)} image(s) sans détection, remplacées par l'ellipse moyenne : {failed}")
    df = df.drop(columns="_px")
    df.to_csv(out, index=False)
    print(f"{len(df)} prédictions -> {out}")
    return df


def main(argv=None):
    p = argparse.ArgumentParser(description="Fichier de soumission HC18 (jeu de test)")
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--data-root", default="data/hc18")
    p.add_argument("--out", default="submission.csv")
    p.add_argument("--no-tta", action="store_true")
    a = p.parse_args(argv)
    submit([str(Path(c)) for c in a.checkpoints], a.data_root, a.out, tta=not a.no_tta)


if __name__ == "__main__":
    main()
