# Fiche du modèle – FetalSeg

Cette fiche suit le modèle des *model cards* (Mitchell et al., 2019). Les cases « à compléter » le restent tant que l'entraînement sur HC18 n'a pas été lancé.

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

| Modèle | ADF (mm) | Dice | HD (mm) | Échecs |
|---|---|---|---|---|
| à compléter | | | | |

Analyse par taille de tête (terciles du périmètre) et pires cas : voir `report.md` dans le dossier de chaque modèle.

## Limites et risques connus

- **Un seul centre** : les performances sur d'autres échographes, réglages ou populations ne sont pas connues.
- **Plan de coupe supposé correct** : sur une image hors plan, le modèle peut renvoyer une ellipse plausible mais fausse. La confiance moyenne affichée par la démo n'est pas calibrée.
- **Têtes partiellement hors champ** : l'ellipse est extrapolée à partir du crâne visible ; l'erreur augmente avec la part cachée.
- **Petites têtes** (début de grossesse) : en général plus difficiles, à vérifier dans l'analyse par tranche.
- **Variabilité de la référence** : un seul annotateur par image.

## Reproductibilité

- Graines fixées (Python, NumPy, PyTorch, workers de chargement), plis déterministes.
- Configuration complète enregistrée avec chaque point de contrôle (`config.json`) et dans MLflow.
- Intégrité des données vérifiée par MD5 au téléchargement.
