# Évaluation – dinov2_frozen

200 images de validation (examens jamais vus à l'entraînement), 0 sans mesure possible. Test-time augmentation : oui ; ellipse ajustée hors bords du secteur : oui.

| Métrique | Valeur |
|---|---|
| ADF : erreur absolue de périmètre | 2.17 mm [IC 95 % : 1.84 – 2.56] |
| DF : biais de périmètre | 0.63 mm [IC 95 % : 0.18 – 1.15] |
| Dice | 0.9771 [IC 95 % : 0.9742 – 0.9795] |
| Distance de Hausdorff | 1.47 mm [IC 95 % : 1.29 – 1.67] |
| Mesures à ±2 mm / ±3 mm / ±5 mm | 59.0% / 74.5% / 93.0% |

## Par taille de tête

| Tranche | Images | Périmètre (mm) | ADF (mm) | Dice |
|---|---|---|---|---|
| petites | 67 | 66 – 169 | 1.91 | 0.9704 |
| moyennes | 66 | 169 – 189 | 1.69 | 0.9819 |
| grandes | 67 | 191 – 328 | 2.90 | 0.9790 |

## Cinq pires cas

| Image | ADF (mm) | Dice | Confiance |
|---|---|---|---|
| 141_2HC.png | 31.03 | 0.763 | 0.96 |
| 800_HC.png | 8.31 | 0.969 | 0.98 |
| 755_HC.png | 7.44 | 0.974 | 0.98 |
| 758_HC.png | 6.96 | 0.981 | 0.99 |
| 790_HC.png | 6.59 | 0.975 | 0.98 |


