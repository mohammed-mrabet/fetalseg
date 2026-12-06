# Évaluation – dinov2_finetune

200 images de validation (examens jamais vus à l'entraînement), 0 sans mesure possible. Test-time augmentation : oui ; ellipse ajustée hors bords du secteur : oui.

| Métrique | Valeur |
|---|---|
| ADF : erreur absolue de périmètre | 1.83 mm [IC 95 % : 1.60 – 2.07] |
| DF : biais de périmètre | 0.10 mm [IC 95 % : -0.28 – 0.46] |
| Dice | 0.9815 [IC 95 % : 0.9802 – 0.9826] |
| Distance de Hausdorff | 1.18 mm [IC 95 % : 1.07 – 1.29] |
| Mesures à ±2 mm / ±3 mm / ±5 mm | 65.0% / 81.0% / 93.5% |

## Par taille de tête

| Tranche | Images | Périmètre (mm) | ADF (mm) | Dice |
|---|---|---|---|---|
| petites | 67 | 66 – 169 | 1.21 | 0.9790 |
| moyennes | 66 | 169 – 189 | 1.46 | 0.9839 |
| grandes | 67 | 191 – 328 | 2.82 | 0.9815 |

## Cinq pires cas

| Image | ADF (mm) | Dice | Confiance |
|---|---|---|---|
| 800_HC.png | 8.27 | 0.975 | 0.99 |
| 783_2HC.png | 7.40 | 0.973 | 0.99 |
| 544_2HC.png | 7.19 | 0.965 | 0.99 |
| 784_HC.png | 6.87 | 0.979 | 0.99 |
| 743_HC.png | 6.85 | 0.969 | 0.99 |


