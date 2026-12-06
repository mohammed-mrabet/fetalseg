PY ?= python
export PYTHONPATH := src

.PHONY: data synthetic test lint smoke train-all evaluate-all compare

data:            ## télécharge HC18 depuis Zenodo (vérification MD5)
	$(PY) scripts/download_hc18.py --out data/hc18

synthetic:       ## jeu synthétique au format HC18 (tests, CI)
	$(PY) -m fetalseg.synthetic --out data/synthetic --n 60

test:
	$(PY) -m pytest -q

lint:
	ruff check src tests scripts app.py

smoke: synthetic ## entraînement + évaluation rapides sur CPU
	$(PY) -m fetalseg.train --config configs/smoke.yaml
	$(PY) -m fetalseg.evaluate --checkpoint runs/smoke_fold0/best.pt

train-all:       ## les 4 modèles sur le pli 0 (GPU conseillé)
	for c in unet segformer dinov2_frozen dinov2_finetune; do $(PY) -m fetalseg.train --config configs/$$c.yaml; done

evaluate-all:
	for r in runs/*_fold0; do $(PY) -m fetalseg.evaluate --checkpoint $$r/best.pt; done

compare:
	$(PY) -m fetalseg.compare runs/*_fold0 --out results/comparison.md
