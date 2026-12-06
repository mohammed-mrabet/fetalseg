"""Chargement du jeu HC18, découpage sans fuite et Dataset PyTorch.

Structure attendue (archive Zenodo 10.5281/zenodo.1327317, licence CC BY 4.0) :

    data/hc18/
        training_set/000_HC.png, 000_HC_Annotation.png, 010_2HC.png, ...
        training_set_pixel_size_and_HC.csv   (filename, pixel size(mm), head circumference (mm))
        test_set/...                         (sans annotation : évaluation par le challenge)
        test_set_pixel_size.csv

Point important : certains numéros apparaissent plusieurs fois (010_HC.png, 010_2HC.png...). Ce
sont des images proches, prises lors du même examen. Elles doivent rester du même côté du
découpage, sinon le score de validation est trop optimiste. On groupe donc par numéro.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .augment import Augmenter
from .ellipse import draw_filled, ellipse_from_annotation

cv2.setNumThreads(0)  # évite la sursouscription des threads OpenCV dans les workers du DataLoader

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_GROUP_RE = re.compile(r"^(\d+)_")


@dataclass
class Sample:
    image_path: Path
    annotation_path: Path | None
    pixel_size_mm: float
    hc_mm: float | None
    group: str

    @property
    def name(self) -> str:
        return self.image_path.name


def subject_group(filename: str) -> str:
    """Numéro d'examen tiré du nom de fichier : « 010_2HC.png » -> « 010 »."""
    m = _GROUP_RE.match(Path(filename).name)
    return m.group(1) if m else Path(filename).stem


def _find_column(df: pd.DataFrame, *keywords: str) -> str:
    for col in df.columns:
        low = col.lower()
        if all(k in low for k in keywords):
            return col
    raise KeyError(f"Colonne introuvable ({keywords}) parmi {list(df.columns)}")


def load_index(root: str | Path, split: str = "training") -> list[Sample]:
    """Liste les images d'un sous-ensemble HC18 avec taille de pixel, HC de référence et groupe."""
    root = Path(root)
    folder = root / f"{split}_set"
    csv = root / ("training_set_pixel_size_and_HC.csv" if split == "training" else "test_set_pixel_size.csv")
    if not folder.is_dir() or not csv.is_file():
        raise FileNotFoundError(f"HC18 introuvable dans {root} (attendu : {folder.name}/ et {csv.name})")
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    fcol = _find_column(df, "filename")
    pcol = _find_column(df, "pixel")
    hcol = None
    if split == "training":
        hcol = _find_column(df, "circumference")

    samples = []
    for values in df.to_dict("records"):
        fname = str(values[fcol]).strip()
        img = folder / fname
        ann = folder / fname.replace(".png", "_Annotation.png") if split == "training" else None
        if not img.is_file():
            raise FileNotFoundError(img)
        if ann is not None and not ann.is_file():
            raise FileNotFoundError(ann)
        samples.append(
            Sample(
                image_path=img,
                annotation_path=ann,
                pixel_size_mm=float(values[pcol]),
                hc_mm=float(values[hcol]) if hcol else None,
                group=subject_group(fname),
            )
        )
    return samples


def grouped_folds(samples: list[Sample], n_folds: int = 5, seed: int = 42) -> list[int]:
    """Attribue un pli (0..n_folds-1) à chaque image, tous les clichés d'un examen dans le même pli.

    Les groupes sont mélangés puis répartis pour équilibrer le nombre d'images par pli.
    """
    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(samples):
        groups.setdefault(s.group, []).append(i)
    keys = list(groups)
    rng.shuffle(keys)
    keys.sort(key=lambda k: -len(groups[k]))  # les gros groupes d'abord, ordre stable sinon
    sizes = [0] * n_folds
    fold_of = [0] * len(samples)
    for k in keys:
        f = int(np.argmin(sizes))
        for i in groups[k]:
            fold_of[i] = f
        sizes[f] += len(groups[k])
    return fold_of


def split_samples(samples: list[Sample], fold: int, n_folds: int = 5, seed: int = 42):
    folds = grouped_folds(samples, n_folds, seed)
    train = [s for s, f in zip(samples, folds, strict=False) if f != fold]
    val = [s for s, f in zip(samples, folds, strict=False) if f == fold]
    return train, val


def read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise OSError(f"Image illisible : {path}")
    return img


def annotation_mask(sample: Sample, shape: tuple[int, int]) -> np.ndarray:
    """Masque plein de la tête à partir du tracé d'ellipse de l'échographiste."""
    outline = read_gray(sample.annotation_path)
    ell = ellipse_from_annotation(outline)
    if ell is None:
        raise ValueError(f"Annotation vide : {sample.annotation_path}")
    return draw_filled(ell, shape)


@dataclass
class Letterbox:
    """Redimensionnement qui conserve les proportions, puis remplissage jusqu'à la taille du modèle.

    Les proportions sont gardées pour ne pas déformer l'ellipse : la mesure en millimètres
    reste exacte une fois ramenée à l'image d'origine.
    """

    scale: float
    pad_x: int
    pad_y: int
    new_w: int
    new_h: int
    orig_w: int
    orig_h: int

    @classmethod
    def fit(cls, orig_w: int, orig_h: int, out_w: int, out_h: int) -> Letterbox:
        scale = min(out_w / orig_w, out_h / orig_h)
        new_w, new_h = int(round(orig_w * scale)), int(round(orig_h * scale))
        return cls(scale, (out_w - new_w) // 2, (out_h - new_h) // 2, new_w, new_h, orig_w, orig_h)

    def apply(self, img: np.ndarray, out_w: int, out_h: int, interp=cv2.INTER_LINEAR) -> np.ndarray:
        resized = cv2.resize(img, (self.new_w, self.new_h), interpolation=interp)
        out = np.zeros((out_h, out_w), dtype=img.dtype)
        out[self.pad_y : self.pad_y + self.new_h, self.pad_x : self.pad_x + self.new_w] = resized
        return out

    def invert(self, arr: np.ndarray, interp=cv2.INTER_LINEAR) -> np.ndarray:
        """Ramène une carte (H, W) de la taille du modèle à la taille de l'image d'origine."""
        crop = arr[self.pad_y : self.pad_y + self.new_h, self.pad_x : self.pad_x + self.new_w]
        return cv2.resize(crop, (self.orig_w, self.orig_h), interpolation=interp)

    def as_tensor(self) -> torch.Tensor:
        return torch.tensor(
            [self.scale, self.pad_x, self.pad_y, self.new_w, self.new_h, self.orig_w, self.orig_h],
            dtype=torch.float32,
        )

    @classmethod
    def from_tensor(cls, t: torch.Tensor) -> Letterbox:
        v = t.tolist()
        return cls(float(v[0]), *[int(round(x)) for x in v[1:]])


def to_model_input(gray: np.ndarray) -> torch.Tensor:
    """Image en niveaux de gris (H, W) uint8 -> tenseur (3, H, W) normalisé ImageNet.

    Trois canaux identiques : les encodeurs pré-entraînés (SegFormer, DINOv2) attendent du RGB.
    """
    x = gray.astype(np.float32) / 255.0
    x = np.repeat(x[None], 3, axis=0)
    x = (x - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
    return torch.from_numpy(x)


class HC18Dataset(Dataset):
    """Renvoie l'image d'entrée, le masque, la taille de pixel et la transformation letterbox."""

    def __init__(self, samples: list[Sample], size: tuple[int, int], augment: Augmenter | None = None):
        self.samples = samples
        self.out_w, self.out_h = size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        img = read_gray(s.image_path)
        h, w = img.shape
        mask = annotation_mask(s, (h, w)) if s.annotation_path else np.zeros((h, w), np.uint8)
        lb = Letterbox.fit(w, h, self.out_w, self.out_h)
        img_r = lb.apply(img, self.out_w, self.out_h, cv2.INTER_LINEAR)
        mask_r = lb.apply(mask, self.out_w, self.out_h, cv2.INTER_NEAREST)
        if self.augment is not None:
            img_r, mask_r = self.augment(img_r, mask_r)
        return {
            "image": to_model_input(img_r),
            "mask": torch.from_numpy(mask_r.astype(np.float32))[None],
            "pixel_size_mm": torch.tensor(s.pixel_size_mm, dtype=torch.float32),
            "hc_mm": torch.tensor(s.hc_mm if s.hc_mm is not None else float("nan"), dtype=torch.float32),
            "letterbox": lb.as_tensor(),
            "index": idx,
        }
