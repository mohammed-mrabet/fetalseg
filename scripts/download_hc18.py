"""Télécharge le jeu HC18 depuis Zenodo et vérifie l'intégrité des fichiers (MD5).

    python scripts/download_hc18.py --out data/hc18

Source : van den Heuvel et al., « Automated measurement of fetal head circumference using 2D
ultrasound images », PLoS ONE 13(8): e0200412, 2018. DOI des données : 10.5281/zenodo.1327317.
Licence : Creative Commons Attribution 4.0 (CC BY 4.0) – citez les auteurs si vous publiez.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

# Zenodo répond parfois 504 (serveur surchargé) : plusieurs adresses et plusieurs essais.
URLS = (
    "https://zenodo.org/records/1327317/files/{name}?download=1",
    "https://zenodo.org/api/records/1327317/files/{name}/content",
)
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


def fetch(name: str, dest: Path, attempts: int = 6) -> None:
    last = None
    for i in range(attempts):
        url = URLS[i % len(URLS)].format(name=name)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fetalseg-downloader/0.1"})
            with urllib.request.urlopen(req, timeout=180) as r, dest.open("wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            return
        except Exception as e:  # 504, coupure réseau...
            last = e
            wait = min(60, 5 * 2**i)
            print(f"  essai {i + 1}/{attempts} échoué ({e}) ; nouvel essai dans {wait} s")
            time.sleep(wait)
    raise RuntimeError(f"Impossible de télécharger {name} : {last}. Téléchargez les fichiers à la main "
                       "depuis https://zenodo.org/records/1327317 puis utilisez --from-dir.")


def download(out: Path, from_dir: Path | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        dest = out / name
        if from_dir is not None and not dest.is_file():
            found = next(iter(from_dir.rglob(name)), None)
            if found is None:
                raise FileNotFoundError(f"{name} introuvable dans {from_dir}")
            shutil.copy(found, dest)
        if not dest.is_file() or md5(dest) != expected:
            print(f"Téléchargement de {name}…")
            fetch(name, dest)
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
    p.add_argument("--from-dir", help="dossier contenant les 4 fichiers déjà téléchargés (ex. un dataset Kaggle)")
    a = p.parse_args()
    download(Path(a.out), Path(a.from_dir) if a.from_dir else None)
