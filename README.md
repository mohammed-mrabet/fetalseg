# FetalSeg – Segmentation de la tête fœtale et mesure du périmètre crânien
![Démo FetalSeg : contour prédit et périmètre crânien](docs/demo.png)

![CI](https://github.com/mohammed-mrabet/fetalseg/actions/workflows/ci.yml/badge.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-SegFormer%20%7C%20DINOv2-FFD21E) ![Licence](https://img.shields.io/badge/licence-MIT-475569)

> **EN** — Fetal head segmentation on 2D ultrasound (HC18 challenge) and head circumference measurement in millimetres. A hand-written PyTorch U-Net is compared with a pre-trained SegFormer and the DINOv2 foundation model (frozen and fine-tuned), under an evaluation protocol designed like a regulatory submission: exam-level splits, clinical metric (mm), bootstrap confidence intervals, worst-case and Bland-Altman analysis.

En échographie prénatale, le **périmètre crânien** (HC, *head circumference*) sert à estimer l'âge de la grossesse et à suivre la croissance du fœtus. L'échographiste pose une ellipse sur le crâne, à la main, dans un plan de coupe standard. FetalSeg automatise cette mesure : un réseau segmente la tête, une ellipse est ajustée sur le contour, et son périmètre est converti en millimètres.

> ⚠️ Projet de recherche et d'apprentissage. **Ce n'est pas un dispositif médical** : aucune mesure ne doit servir à une décision clinique.

## Résultats

**Erreur moyenne de périmètre : 1,76 mm (IC 95 % : 1,65 – 1,87) en validation croisée sur les 999 images, soit 1,1 % du périmètre, aucune image sans mesure.** Le meilleur modèle est DINOv2 affiné, mais l'écart avec SegFormer et le U-Net reste dans les intervalles de confiance.

Validation sur le pli 0 (200 images, examens jamais vus à l'entraînement), pleine résolution, test-time augmentation. Entre parenthèses : intervalle de confiance à 95 % (bootstrap par examen). Entraînement sur un GPU T4 (Kaggle).

| Modèle | Paramètres entraînés | ADF (mm) ↓ | Biais DF (mm) | Dice ↑ | HD (mm) ↓ | Mesures à ±2 mm | Durée (meilleure époque) |
|---|---|---|---|---|---|---|---|
| **DINOv2-small affiné** | 22,4 M | **1,83** (1,60–2,07) | +0,10 | **0,9815** | **1,18** | 65,0 % | 26 min (38/50) |
| SegFormer-B2 pré-entraîné | 27,3 M | 1,85 (1,60–2,12) | −0,07 | 0,9809 | 1,24 | 66,5 % | 19 min (18/30, arrêt anticipé) |
| U-Net (écrit à la main) | 7,6 M | 1,93 (1,64–2,24) | +0,38 | 0,9802 | 1,28 | 63,5 % | 60 min (77/80) |
| DINOv2-small figé | 0,8 M (sur 22,4 M) | 2,17 (1,84–2,56) | +0,63 | 0,9771 | 1,47 | 59,0 % | 15 min (47/50) |

**Validation croisée du meilleur modèle (DINOv2 affiné, 5 plis)** : chaque image est prédite par le modèle qui ne l'a pas vue à l'entraînement, ce qui donne une évaluation sur les 999 images ([prédictions](results/cv_dinov2_finetune_predictions.csv)).

| Métrique (999 images) | Valeur |
|---|---|
| ADF : erreur absolue de périmètre | **1,76 mm** (IC 95 % : 1,65 – 1,87), médiane 1,26 mm |
| Erreur relative | 1,09 % du périmètre en moyenne |
| Biais DF | +0,10 mm (IC 95 % : −0,06 – +0,26), non significatif |
| Dice | 0,980 (IC 95 % : 0,979 – 0,981) |
| Distance de Hausdorff | 1,15 mm (IC 95 % : 1,11 – 1,20) |
| Mesures à ±2 / ±3 / ±5 mm | 66,7 % / 82,6 % / 95,0 % |
| Limites d'accord de Bland-Altman | ±4,7 mm |
| ADF par pli | 1,83 · 1,66 · 1,79 · 1,68 · 1,82 mm |

| Taille de tête (terciles, 999 images) | Images | Périmètre (mm) | ADF (mm) | Erreur relative | Dice |
|---|---|---|---|---|---|
| petites | 333 | 44 – 166 | 1,37 | 1,42 % | 0,975 |
| moyennes | 333 | 166 – 182 | 1,50 | 0,86 % | 0,983 |
| grandes | 333 | 182 – 346 | 2,40 | 0,98 % | 0,982 |

**Ablations (DINOv2 affiné, pli 0)**

| Variante | ADF (mm) | Dice |
|---|---|---|
| complète | 1,83 | 0,9815 |
| sans test-time augmentation | 1,89 | 0,9811 |
| sans l'ajustement qui ignore les bords du secteur | 1,83 | 0,9814 |

**Ce que montrent ces chiffres**

- **Le pré-entraînement accélère surtout l'apprentissage.** SegFormer atteint 2,15 mm dès la 4e époque ; le U-Net, parti de zéro, a besoin d'environ 35 époques pour y arriver. À la fin, les trois meilleurs modèles sont statistiquement équivalents : leurs intervalles de confiance se recouvrent largement.
- **Un foundation model figé ne suffit pas.** DINOv2 figé est nettement moins bon (2,17 mm, biais de +0,63 mm) : ses features, apprises sur des photos, perdent la précision du contour. Affiné avec un taux d'apprentissage réduit pour l'encodeur, il devient le meilleur modèle.
- **En millimètres, les grandes têtes sont les plus difficiles ; en proportion, ce sont les petites.** L'erreur absolue passe de 1,37 mm (petites têtes) à 2,40 mm (grandes), mais l'erreur relative est la plus forte pour les petites têtes : 1,42 % contre 0,98 %. Une tolérance clinique fixée en millimètres pénalise donc les fins de grossesse, une tolérance en pourcentage les débuts.
- **La confiance du modèle n'est pas un signal d'alerte.** Sur les 999 images, elle n'est pas corrélée à l'erreur (corrélation de Spearman −0,01, p = 0,66) : les pires cas ont une confiance de 0,99. 50 images (5 %) dépassent 5 mm d'erreur, jusqu'à 13 mm. Il faudrait un vrai estimateur d'incertitude avant de s'en servir pour signaler les mesures à vérifier.
- **L'ajustement qui ignore les bords du secteur n'apporte rien sur HC18.** Il corrigeait l'erreur sur des données synthétiques (2,04 → 1,25 mm), mais dans HC18 la tête sort très rarement du champ : 1,83 mm avec ou sans. Il est conservé car il ne dégrade rien et protège contre ce cas.
- **Point de comparaison** : la méthode de l'article qui a publié HC18 (forêt aléatoire, transformée de Hough, ajustement d'ellipse) obtient une ADF de 2,8 ± 3,3 mm sur le **jeu de test** ([van den Heuvel et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6107118), tableau 7). Nos chiffres portent sur la validation : la comparaison directe se fera avec le score officiel ci-dessous.

**Score officiel sur le jeu de test** (335 images, annotations non publiques) : `results/submission.csv` est prêt (ensemble des 5 plis). Score à compléter après dépôt sur [hc18.grand-challenge.org](https://hc18.grand-challenge.org/).

![Pires cas du meilleur modèle : référence en rouge, prédiction en vert](docs/worst_cases.png)

![Bland-Altman du meilleur modèle](docs/bland_altman.png)

## Ce qui fait la différence dans ce projet

1. **Aucune fuite entre entraînement et validation.** Certains examens ont plusieurs clichés (`010_HC.png`, `010_2HC.png`). Ils restent toujours dans le même pli ; un test le vérifie pour les 5 plis.
2. **La sélection du modèle se fait sur la métrique clinique.** À chaque époque, la validation mesure l'erreur de périmètre en millimètres, pas seulement le Dice. Un bon Dice peut cacher une mauvaise mesure quand l'erreur se concentre sur le contour.
3. **Chaque idée est mesurée, y compris quand elle ne sert à rien.** Exemple : quand le crâne dépasse du secteur de la sonde, une ellipse ajustée sur le bord coupé est trop petite. FetalSeg détecte le secteur imagé et ignore ces points. Sur des données synthétiques, l'erreur passe de 2,04 à 1,25 mm ; sur HC18, l'ablation montre **aucun gain** (1,83 mm dans les deux cas), car la tête sort rarement du champ. Le résultat est publié tel quel.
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
