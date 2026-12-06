# Évaluation – unet

200 images de validation (examens jamais vus à l'entraînement), 0 sans mesure possible. Test-time augmentation : oui ; ellipse ajustée hors bords du secteur : oui.

| Métrique | Valeur |
|---|---|
| ADF : erreur absolue de périmètre | 1.93 mm [IC 95 % : 1.64 – 2.24] |
| DF : biais de périmètre | 0.38 mm [IC 95 % : -0.02 – 0.77] |
| Dice | 0.9802 [IC 95 % : 0.9788 – 0.9815] |
| Distance de Hausdorff | 1.28 mm [IC 95 % : 1.15 – 1.42] |
| Mesures à ±2 mm / ±3 mm / ±5 mm | 63.5% / 80.5% / 92.5% |

## Par taille de tête

| Tranche | Images | Périmètre (mm) | ADF (mm) | Dice |
|---|---|---|---|---|
| petites | 67 | 66 – 169 | 1.39 | 0.9771 |
| moyennes | 66 | 169 – 189 | 1.44 | 0.9834 |
| grandes | 67 | 191 – 328 | 2.95 | 0.9802 |

## Cinq pires cas

| Image | ADF (mm) | Dice | Confiance |
|---|---|---|---|
| 192_HC.png | 9.83 | 0.944 | 0.98 |
| 800_HC.png | 9.66 | 0.966 | 0.98 |
| 783_4HC.png | 8.53 | 0.976 | 0.98 |
| 784_HC.png | 7.91 | 0.972 | 0.99 |
| 783_HC.png | 7.73 | 0.977 | 0.98 |


