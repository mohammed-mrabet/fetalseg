# Fiche du modèle – FetalSeg

Cette fiche suit le modèle des *model cards* (Mitchell et al., 2019). Modèle retenu : **DINOv2-small affiné** (5 plis), entraîné sur un GPU T4.

## Usage prévu

- **Tâche** : segmenter la tête fœtale sur une échographie 2D déjà acquise dans le plan standard du périmètre crânien, puis mesurer ce périmètre en millimètres.
- **Utilisateurs visés** : chercheurs et étudiants, pour l'apprentissage et la comparaison de méthodes.
- **Hors périmètre** : tout usage clinique, diagnostic ou décision médicale ; images hors du plan standard ; autres structures anatomiques ; échographies 3D.

## Données

- **Entraînement et validation** : HC18, 999 images annotées (Radboud UMC, Pays-Bas), tous trimestres, 800 x 540 pixels, taille de pixel de 0,052 à 0,326 mm. Licence CC BY 4.0.
- **Découpage** : 5 plis groupés par numéro d'examen (aucun examen dans deux plis à la fois).
- **Référence** : ellipse posée par un échographiste expérimenté ; le périmètre officiel vient du fichier CSV du jeu de données.
- **Test** : 335 images dont les annotations ne sont pas publiques (score calculé par le site du challenge).

## Métriques

| Métrique | Définition | Pourquoi |
|---|---|---|
| ADF (mm) | \|HC prédit − HC de référence\| | métrique clinique et de classement du challenge |
| DF (mm) | HC prédit − HC de référence | détecte un biais systématique |
| Dice | recouvrement des ellipses pleines | qualité de la segmentation |
| HD (mm) | distance de Hausdorff entre les contours | pire écart local |
| ±2 / ±3 / ±5 mm | part des mesures dans la tolérance | lecture directe pour un clinicien |

Intervalles de confiance à 95 % : bootstrap sur les examens (2 000 tirages). Une image sans tête détectée est comptée comme hors tolérance, jamais retirée.

## Résultats

Pli 0 (200 images de validation), pleine résolution, test-time augmentation, IC 95 % par bootstrap sur les examens :

| Modèle | ADF (mm) | Biais DF (mm) | Dice | HD (mm) | Échecs |
|---|---|---|---|---|---|
| DINOv2-small affiné | 1,83 (1,60–2,07) | +0,10 | 0,9815 | 1,18 | 0/200 |
| SegFormer-B2 | 1,85 (1,60–2,12) | −0,07 | 0,9809 | 1,24 | 0/200 |
| U-Net | 1,93 (1,64–2,24) | +0,38 | 0,9802 | 1,28 | 0/200 |
| DINOv2-small figé | 2,17 (1,84–2,56) | +0,63 | 0,9771 | 1,47 | 0/200 |

Validation croisée du modèle retenu (5 plis, 999 images prédites hors entraînement) : **ADF 1,76 mm (IC 95 % : 1,65 – 1,87)**, erreur relative 1,09 %, Dice 0,980, 95,0 % des mesures à ±5 mm, aucune image sans mesure. Score sur le jeu de test officiel : à compléter après soumission.

Analyse par taille de tête (terciles du périmètre) et pires cas : voir `report.md` dans le dossier de chaque modèle.

## Limites et risques connus

- **Un seul centre** : les performances sur d'autres échographes, réglages ou populations ne sont pas connues.
- **Plan de coupe supposé correct** : sur une image hors plan, le modèle peut renvoyer une ellipse plausible mais fausse. La confiance moyenne affichée par la démo n'est pas calibrée.
- **Têtes partiellement hors champ** : l'ellipse est extrapolée à partir du crâne visible ; l'erreur augmente avec la part cachée.
- **Taille de tête** : erreur absolue plus élevée pour les grandes têtes (2,40 mm contre 1,37 mm), erreur relative plus élevée pour les petites (1,42 % contre 0,98 %).
- **Erreurs rares mais importantes** : 5 % des images dépassent 5 mm d'erreur (maximum 13 mm).
- **Confiance non calibrée** : aucune corrélation avec l'erreur (Spearman −0,01). Elle ne doit pas servir à trier les mesures à vérifier.
- **Variabilité de la référence** : un seul annotateur par image.

## Reproductibilité

- Graines fixées (Python, NumPy, PyTorch, workers de chargement), plis déterministes.
- Configuration complète enregistrée avec chaque point de contrôle (`config.json`) et dans MLflow.
- Intégrité des données vérifiée par MD5 au téléchargement.
