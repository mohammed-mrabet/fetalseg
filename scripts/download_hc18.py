"""Télécharge le jeu HC18 depuis Zenodo et vérifie l'intégrité des fichiers (MD5).

    python scripts/download_hc18.py --out data/hc18

Source : van den Heuvel et al., « Automated measurement of fetal head circumference using 2D
ultrasound images », PLoS ONE 13(8): e0200412, 2018. DOI des données : 10.5281/zenodo.1327317.
Licence : Creative Commons Attribution 4.0 (CC BY 4.0) – citez les auteurs si vous publiez.
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://zenodo.org/records/1327317/files/{name}?download=1"
FILES = {
    "training_set.zip": "00eb8198b9a505b2b3a6dfc740382497",
    "training_set_pixel_size_and_HC.csv": "c0761518fece2bd2d2ad4218f2cd9777",
    "test_set.zip": "8402af5d137ef40a2888c1011ef3fe7e",
    "test_set_pixel_size.csv": "8476dc198cc6542f26c57e87faeee033",
}


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        dest = out / name
        if not dest.is_file() or md5(dest) != expected:
            print(f"Téléchargement de {name}…")
            urllib.request.urlretrieve(BASE.format(name=name), dest)
        got = md5(dest)
        if got != expected:
            raise RuntimeError(f"{name} : MD5 {got} au lieu de {expected} (fichier corrompu ou modifié)")
        print(f"{name} : intégrité vérifiée")
        if name.endswith(".zip"):
            folder = out / name[:-4]
            if not folder.is_dir():
                with zipfile.ZipFile(dest) as z:
                    z.extractall(out)
    for split in ("training_set", "test_set"):
        if not (out / split).is_dir():  # archive sans dossier racine : on cherche où sont les images
            found = next((p.parent for p in out.rglob("*HC.png") if split.split("_")[0] in str(p.parent)), None)
            raise RuntimeError(f"Dossier {split}/ absent après extraction (images trouvées dans : {found})")
    n_train = len(list((out / "training_set").glob("*HC.png")))
    n_test = len(list((out / "test_set").glob("*HC.png")))
    print(f"Prêt : {n_train} images d'entraînement, {n_test} images de test dans {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/hc18")
    download(Path(p.parse_args().out))
