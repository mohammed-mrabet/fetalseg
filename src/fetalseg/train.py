"""Entraînement d'un modèle sur un pli de validation croisée.

    python -m fetalseg.train --config configs/unet.yaml --fold 0

À chaque époque, la validation mesure le Dice ET l'erreur de périmètre en millimètres
(ADF) : c'est l'ADF, la métrique clinique, qui choisit le meilleur modèle et arrête
l'entraînement s'il ne progresse plus.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .augment import Augmenter
from .config import Config
from .data import HC18Dataset, Letterbox, load_index, split_samples
from .ellipse import fit_ellipse_to_mask
from .losses import BCEDiceLoss
from .metrics import dice
from .models import build_model, count_parameters, param_groups


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id: int) -> None:
    """Chaque processus de chargement reçoit sa propre graine : sinon tous les workers
    produiraient exactement les mêmes augmentations."""
    info = torch.utils.data.get_worker_info()
    aug = getattr(info.dataset, "augment", None)
    if aug is not None:
        aug.rng = np.random.default_rng(info.seed % 2**32)


def cosine_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


class Tracker:
    """MLflow si disponible, sinon un simple fichier JSON lines : l'entraînement ne dépend pas de MLflow."""

    def __init__(self, cfg: Config, run_dir: Path):
        self.file = (run_dir / "metrics.jsonl").open("a")
        self.mlflow = None
        if cfg.mlflow:
            try:
                import mlflow

                if cfg.mlflow_uri:
                    mlflow.set_tracking_uri(cfg.mlflow_uri)
                mlflow.set_experiment("fetalseg-hc18")
                mlflow.start_run(run_name=f"{cfg.name}_fold{cfg.fold}")
                mlflow.log_params({k: str(v) for k, v in cfg.to_dict().items()})
                self.mlflow = mlflow
            except ImportError:
                print("MLflow non installé : métriques écrites dans metrics.jsonl uniquement.")
            except Exception as e:  # MLflow mal configuré : l'entraînement continue sans lui
                print(f"MLflow indisponible ({type(e).__name__}: {e}) : métriques dans metrics.jsonl uniquement.")

    def log(self, step: int, **metrics):
        self.file.write(json.dumps({"epoch": step, **metrics}) + "\n")
        self.file.flush()
        if self.mlflow:
            self.mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None}, step=step)

    def artifact(self, path: Path):
        if self.mlflow:
            self.mlflow.log_artifact(str(path))

    def close(self):
        self.file.close()
        if self.mlflow:
            self.mlflow.end_run()


@torch.no_grad()
def validate(model, loader, device, amp: bool) -> dict:
    """Dice et erreur de périmètre (mm) mesurés à la résolution du modèle (rapide, pour suivre l'entraînement)."""
    model.eval()
    dices, adfs, failures = [], [], 0
    for batch in loader:
        x = batch["image"].to(device)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits = model(x)
        prob = torch.sigmoid(logits.float()).cpu().numpy()[:, 0]
        for i in range(prob.shape[0]):
            pred = (prob[i] > 0.5).astype(np.uint8)
            gt = batch["mask"][i, 0].numpy()
            dices.append(dice(pred, gt))
            lb = Letterbox.from_tensor(batch["letterbox"][i])
            ell = fit_ellipse_to_mask(pred)
            if ell is None:
                failures += 1
                continue
            # un pixel du modèle vaut 1/scale pixel d'origine
            hc = ell.perimeter_px() / lb.scale * float(batch["pixel_size_mm"][i])
            adfs.append(abs(hc - float(batch["hc_mm"][i])))
    return {
        "val_dice": float(np.mean(dices)),
        "val_adf_mm": float(np.mean(adfs)) if adfs else float("inf"),
        "val_failures": failures,
    }


def train(cfg: Config) -> dict:
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = cfg.run_dir()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    samples = load_index(cfg.data_root, "training")
    train_s, val_s = split_samples(samples, cfg.fold, cfg.n_folds, cfg.seed)
    assert not {s.group for s in train_s} & {s.group for s in val_s}, "fuite : un examen dans les deux ensembles"
    print(f"{len(train_s)} images d'entraînement, {len(val_s)} de validation (pli {cfg.fold}/{cfg.n_folds})")

    aug = Augmenter(seed=cfg.seed) if cfg.augment else None
    train_ds = HC18Dataset(train_s, cfg.input_size, aug)
    val_ds = HC18Dataset(val_s, cfg.input_size, None)
    pin = device.type == "cuda"
    train_dl = DataLoader(train_ds, cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                          pin_memory=pin, drop_last=True, persistent_workers=cfg.num_workers > 0,
                          worker_init_fn=_worker_init)
    val_dl = DataLoader(val_ds, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=pin)

    model = build_model(cfg.model, **cfg.model_kwargs).to(device)
    total, trainable = count_parameters(model)
    print(f"Modèle {cfg.model} : {total / 1e6:.1f} M paramètres, dont {trainable / 1e6:.1f} M entraînables")

    optimizer = torch.optim.AdamW(param_groups(model, cfg.lr), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = len(train_dl) if cfg.max_train_batches is None else min(len(train_dl), cfg.max_train_batches)
    scheduler = cosine_with_warmup(optimizer, cfg.warmup_epochs * steps_per_epoch, cfg.epochs * steps_per_epoch)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = BCEDiceLoss()
    tracker = Tracker(cfg, run_dir)

    best = {"val_adf_mm": float("inf"), "val_dice": -1.0}
    # critère : d'abord l'erreur clinique (ADF), puis le Dice pour départager (et tant qu'aucune
    # mesure n'est possible en début d'entraînement) ; le premier modèle est toujours sauvegardé
    key = lambda v: (v["val_adf_mm"], -v["val_dice"])  # noqa: E731
    epochs_without_progress = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for b, batch in enumerate(train_dl):
            if cfg.max_train_batches is not None and b >= cfg.max_train_batches:
                break
            x, y = batch["image"].to(device, non_blocking=True), batch["mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            ctx = torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
            with ctx:
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())

        val = validate(model, val_dl, device, cfg.amp)
        lr = optimizer.param_groups[0]["lr"]
        tracker.log(epoch, train_loss=float(np.mean(losses)), lr=lr, **val)
        improved = key(val) < key(best)
        mark = " *" if improved else ""
        print(f"époque {epoch:3d} | perte {np.mean(losses):.4f} | Dice {val['val_dice']:.4f} | "
              f"ADF {val['val_adf_mm']:.2f} mm | échecs {val['val_failures']} | {time.time() - t0:.0f} s{mark}")
        if improved:
            best = {"epoch": epoch, **val}
            torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "epoch": epoch, "val": val},
                       run_dir / "best.pt")
            epochs_without_progress = 0
        else:
            epochs_without_progress += 1
            if epochs_without_progress >= cfg.patience:
                print(f"Arrêt anticipé : pas de progrès depuis {cfg.patience} époques.")
                break

    (run_dir / "best.json").write_text(json.dumps(best, indent=2))
    tracker.artifact(run_dir / "best.json")
    tracker.close()
    print(f"Meilleure époque {best.get('epoch')} : ADF {best['val_adf_mm']:.2f} mm -> {run_dir / 'best.pt'}")
    return best


def main(argv=None):
    p = argparse.ArgumentParser(description="Entraîner un modèle FetalSeg sur HC18")
    p.add_argument("--config", required=True)
    p.add_argument("--fold", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--data-root")
    p.add_argument("--output-dir")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--no-mlflow", action="store_true")
    a = p.parse_args(argv)
    cfg = Config.from_yaml(a.config, fold=a.fold, epochs=a.epochs, data_root=a.data_root,
                           output_dir=a.output_dir, batch_size=a.batch_size)
    if a.no_mlflow:
        cfg.mlflow = False
    train(cfg)


if __name__ == "__main__":
    main()
