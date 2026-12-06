# FetalSeg – Segmentation de la tête fœtale et mesure du périmètre crânien

![CI](https://github.com/mohammed-mrabet/fetalseg/actions/workflows/ci.yml/badge.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-SegFormer%20%7C%20DINOv2-FFD21E) ![Licence](https://img.shields.io/badge/licence-MIT-475569)

> **EN** — Fetal head segmentation on 2D ultrasound (HC18 challenge) and head circumference measurement in millimetres. A hand-written PyTorch U-Net is compared with a pre-trained SegFormer and the DINOv2 foundation model (frozen and fine-tuned), under an evaluation protocol designed like a regulatory submission: exam-level splits, clinical metric (mm), bootstrap confidence intervals, worst-case and Bland-Altman analysis.

En échographie prénatale, le **périmètre crânien** (HC, *head circumference*) sert à estimer l'âge de la grossesse et à suivre la croissance du fœtus. L'échographiste pose une ellipse sur le crâne, à la main, dans un plan de coupe standard. FetalSeg automatise cette mesure : un réseau segmente la tête, une ellipse est ajustée sur le contour, et son périmètre est converti en millimètres.

> ⚠️ Projet de recherche et d'apprentissage. **Ce n'est pas un dispositif médical** : aucune mesure ne doit servir à une décision clinique.

## Résultats

> Les chiffres ci-dessous sont à compléter après l'entraînement sur GPU (notebook Kaggle). Aucun résultat n'est inventé : tant que la ligne est vide, le modèle n'a pas encore été évalué sur HC18.

Validation sur le pli 0 (≈ 200 images, examens jamais vus à l'entraînement), pleine résolution, test-time augmentation. Entre parenthèses : intervalle de confiance à 95 % (bootstrap par examen).

| Modèle | Paramètres entraînés | ADF (mm) ↓ | Dice ↑ | HD (mm) ↓ | Mesures à ±2 mm |
|---|---|---|---|---|---|
| U-Net (écrit à la main) | 7,6 M | – | – | – | – |
| SegFormer-B2 pré-entraîné | 27,3 M | – | – | – | – |
| DINOv2-small figé | 0,8 M (sur 22,4 M) | – | – | – | – |
| DINOv2-small affiné | 22,4 M | – | – | – | – |

**ADF** : erreur absolue de périmètre, la métrique de classement du challenge HC18. Point de comparaison : la méthode de l'article qui a publié le jeu de données (forêt aléatoire, transformée de Hough, ajustement d'ellipse) obtient sur le jeu de test une ADF de 2,8 ± 3,3 mm, un Dice de 97,0 % et une distance de Hausdorff de 2,0 mm ([van den Heuvel et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6107118), tableau 7). Attention : ce chiffre porte sur le jeu de test, les nôtres sur un pli de validation.

**Score officiel sur le jeu de test** (annotations non publiques, calculé par le site du challenge) : – à compléter après soumission de `results/submission.csv` sur [hc18.grand-challenge.org](https://hc18.grand-challenge.org/).

## Ce qui fait la différence dans ce projet

1. **Aucune fuite entre entraînement et validation.** Certains examens ont plusieurs clichés (`010_HC.png`, `010_2HC.png`). Ils restent toujours dans le même pli ; un test le vérifie pour les 5 plis.
2. **La sélection du modèle se fait sur la métrique clinique.** À chaque époque, la validation mesure l'erreur de périmètre en millimètres, pas seulement le Dice. Un bon Dice peut cacher une mauvaise mesure quand l'erreur se concentre sur le contour.
3. **Une tête qui sort de l'image est mesurée correctement.** Quand le crâne dépasse du secteur de la sonde, le masque est coupé net et une ellipse ajustée sur ce bord est trop petite. FetalSeg détecte le secteur imagé et ignore les points du contour situés sur son bord. L'ellipse est alors extrapolée à partir du crâne visible. Sur les données synthétiques, l'erreur moyenne passe de 2,04 mm à 1,25 mm ; le gain sur HC18 est mesuré dans le notebook (ablation `--no-fov`).
4. **Une évaluation de niveau réglementaire.** Intervalles de confiance par bootstrap sur les examens (les clichés d'un même examen ne sont pas indépendants), analyse par taille de tête, cinq pires cas illustrés, graphique de Bland-Altman, et échecs comptés comme hors tolérance au lieu d'être écartés.
5. **Un foundation model évalué correctement.** DINOv2 est testé figé (qualité des features telles quelles) puis affiné, avec un taux d'apprentissage 10 fois plus petit pour l'encodeur.

## Architecture

```mermaid
flowchart LR
    A[Échographie 800 x 540<br/>taille de pixel en mm] --> B[Letterbox<br/>proportions conservées]
    B --> C{Modèle}
    C --> C1[U-Net résiduel<br/>PyTorch]
    C --> C2[SegFormer-B2]
    C --> C3[DINOv2 + décodeur]
    C1 & C2 & C3 --> D[Probabilités<br/>+ miroir TTA]
    D --> E[Retour à la taille<br/>d'origine]
    E --> F[Plus grande région<br/>points hors bord du secteur]
    F --> G[Ellipse<br/>moindres carrés]
    G --> H[Périmètre de Ramanujan<br/>x taille de pixel = HC en mm]
```

| Étape | Choix | Pourquoi |
|---|---|---|
| Annotation | ellipse ajustée sur le tracé de l'échographiste, puis remplie | le remplissage simple échoue quand le tracé sort de l'image |
| Entrée | letterbox 512 x 352 (518 x 350 pour DINOv2) | aucune déformation : la mesure en mm reste exacte |
| Augmentations | rotation, échelle, miroir, gain, gamma, **speckle multiplicatif**, **ombre acoustique** | reproduire la variabilité propre à l'échographie |
| Perte | BCE + Dice, supervision profonde pour le U-Net | gradients stables et recouvrement de la région |
| Optimisation | AdamW, montée progressive puis cosinus, précision mixte, gradient borné | entraînement stable sur un GPU T4 |
| Mesure | plus grande composante, ellipse OpenCV, Ramanujan II | erreur de la formule < 1e-7 (testée par intégration numérique) |
| Suivi | MLflow (paramètres, métriques par époque, artefacts) | expériences comparables et reproductibles |

## Démarrage

### Sur Google Colab (GPU T4 gratuit)

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mohammed-mrabet/fetalseg/blob/main/notebooks/FetalSeg_Colab.ipynb)

*Exécution → Modifier le type d'exécution → GPU T4*, puis lancez les cellules. Les modèles sont enregistrés dans Google Drive : une session interrompue ne fait rien perdre, et un modèle déjà entraîné n'est pas relancé.

### Sur Kaggle (GPU gratuit)

1. Importez [`notebooks/FetalSeg_Kaggle.ipynb`](notebooks/FetalSeg_Kaggle.ipynb) dans Kaggle.
2. Activez *GPU T4* et *Internet* dans les paramètres du notebook.
3. *Run All* : téléchargement de HC18 (avec vérification MD5), entraînement des 4 modèles, évaluation, ablations, validation croisée du meilleur, soumission au challenge et démo.

### En local

```bash
git clone https://github.com/mohammed-mrabet/fetalseg.git && cd fetalseg
pip install -e ".[pretrained,tracking,demo,dev]"

make data                      # HC18 depuis Zenodo -> data/hc18
make test                      # 34 tests
python -m fetalseg.train --config configs/unet.yaml --fold 0
python -m fetalseg.evaluate --checkpoint runs/unet_fold0/best.pt
python -m fetalseg.compare runs/*_fold0 --out results/comparison.md
python -m fetalseg.submit --checkpoints runs/unet_fold*/best.pt --out results/submission.csv
python app.py --checkpoints runs/unet_fold0/best.pt     # démo web
mlflow ui                                               # suivi des expériences
```

Sans GPU ni téléchargement, `make smoke` génère un petit jeu **synthétique** au format HC18 et fait tourner tout le pipeline sur CPU en quelques minutes. C'est aussi ce que fait l'intégration continue.

## Rapport d'évaluation

`python -m fetalseg.evaluate` écrit, dans le dossier du modèle :

| Fichier | Contenu |
|---|---|
| `report.md` | tableau des métriques avec IC 95 %, analyse par taille de tête, 5 pires cas |
| `summary.json` | les mêmes chiffres, lisibles par un programme |
| `predictions.csv` | une ligne par image : HC prédit et de référence, DF, ADF, Dice, HD, confiance |
| `worst_cases.png` | les 8 images les plus mal mesurées (référence en rouge, modèle en vert) |
| `bland_altman.png` | accord entre la mesure automatique et celle de l'échographiste |

## Structure

```
src/fetalseg/
  data.py        lecture HC18, plis groupés par examen, letterbox, Dataset
  augment.py     augmentations propres à l'échographie (speckle, ombre acoustique)
  models/        unet.py (écrit à la main) · pretrained.py (SegFormer, DINOv2)
  losses.py      BCE + Dice, supervision profonde
  train.py       boucle d'entraînement, précision mixte, MLflow, arrêt anticipé
  ellipse.py     ajustement d'ellipse, secteur imagé, périmètre de Ramanujan
  metrics.py     ADF, DF, Dice, Hausdorff, bootstrap par examen
  inference.py   pleine résolution, ensemble de plis, TTA
  evaluate.py    rapport, pires cas, Bland-Altman
  compare.py     tableau comparatif des modèles
  submit.py      fichier de soumission du challenge
  synthetic.py   échographies synthétiques pour les tests
configs/         une configuration YAML par modèle
notebooks/       notebook Kaggle de bout en bout
tests/           34 tests (géométrie, données, métriques, modèles, pipeline complet)
```

## Limites

- Un seul jeu de données, un seul centre (Radboud UMC) : la généralisation à d'autres échographes n'est pas évaluée.
- HC18 ne contient que des images déjà dans le bon plan de coupe. Choisir ce plan est une autre tâche, non traitée ici.
- La référence est l'ellipse d'**un** échographiste : elle contient elle-même une variabilité.
- La validation se fait sur un pli du jeu d'entraînement. Le seul score indépendant est celui du site du challenge sur le jeu de test.

## Suite

- Classification des plans de coupe sur [FETAL_PLANES_DB](https://zenodo.org/records/3904280) (environ 12 000 images).
- Calibration de la confiance pour signaler automatiquement les mesures à faire vérifier.
- Export ONNX et démo dans le navigateur.

## Références

- T. L. A. van den Heuvel et al., *Automated measurement of fetal head circumference using 2D ultrasound images*, PLoS ONE 13(8), 2018 – [article](https://doi.org/10.1371/journal.pone.0200412) · [données (CC BY 4.0)](https://zenodo.org/records/1327317)
- O. Ronneberger et al., *U-Net*, MICCAI 2015 – [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
- E. Xie et al., *SegFormer*, NeurIPS 2021 – [arXiv:2105.15203](https://arxiv.org/abs/2105.15203)
- M. Oquab et al., *DINOv2*, 2023 – [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)

---

Projet réalisé par **Mohammed MRABET** (Master Ingénierie Informatique, FS Oujda), avec l'aide d'un assistant IA (Claude) pour l'architecture, le code, les tests et la documentation. J'ai relu le code et je peux expliquer chaque choix technique.
