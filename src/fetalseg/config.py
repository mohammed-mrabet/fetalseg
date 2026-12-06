"""Configuration d'une expérience, lue depuis un fichier YAML (configs/*.yaml)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    name: str = "unet"
    model: str = "unet"
    model_kwargs: dict = field(default_factory=dict)
    data_root: str = "data/hc18"
    input_size: tuple[int, int] = (512, 352)  # (largeur, hauteur) ; proportions proches de 800 x 540
    fold: int = 0
    n_folds: int = 5
    seed: int = 42
    epochs: int = 80
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    grad_clip: float = 1.0
    amp: bool = True
    num_workers: int = 2
    patience: int = 15
    augment: bool = True
    output_dir: str = "runs"
    mlflow: bool = True
    mlflow_uri: str | None = None  # ex. "sqlite:///mlflow.db" ; par défaut, celui de MLflow
    max_train_batches: int | None = None  # pour les tests rapides

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> Config:
        data = yaml.safe_load(Path(path).read_text()) or {}
        data.update({k: v for k, v in overrides.items() if v is not None})
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Clés inconnues dans {path} : {sorted(unknown)}")
        if "input_size" in data:
            data["input_size"] = tuple(data["input_size"])
        return cls(**data)

    def run_dir(self) -> Path:
        return Path(self.output_dir) / f"{self.name}_fold{self.fold}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["input_size"] = list(self.input_size)
        return d
