# Évaluation – segformer_b2

200 images de validation (examens jamais vus à l'entraînement), 0 sans mesure possible. Test-time augmentation : oui ; ellipse ajustée hors bords du secteur : oui.

| Métrique | Valeur |
|---|---|
| ADF : erreur absolue de périmètre | 1.85 mm [IC 95 % : 1.60 – 2.12] |
| DF : biais de périmètre | -0.07 mm [IC 95 % : -0.45 – 0.30] |
| Dice | 0.9809 [IC 95 % : 0.9796 – 0.9822] |
| Distance de Hausdorff | 1.24 mm [IC 95 % : 1.12 – 1.36] |
| Mesures à ±2 mm / ±3 mm / ±5 mm | 66.5% / 82.0% / 93.0% |

## Par taille de tête

| Tranche | Images | Périmètre (mm) | ADF (mm) | Dice |
|---|---|---|---|---|
| petites | 67 | 66 – 169 | 1.28 | 0.9780 |
| moyennes | 66 | 169 – 189 | 1.44 | 0.9837 |
| grandes | 67 | 191 – 328 | 2.83 | 0.9809 |

## Cinq pires cas

| Image | ADF (mm) | Dice | Confiance |
|---|---|---|---|
| 800_HC.png | 12.37 | 0.959 | 0.98 |
| 654_HC.png | 7.27 | 0.962 | 0.99 |
| 720_HC.png | 7.04 | 0.970 | 0.99 |
| 784_HC.png | 6.93 | 0.974 | 0.99 |
| 720_2HC.png | 6.91 | 0.971 | 0.99 |


