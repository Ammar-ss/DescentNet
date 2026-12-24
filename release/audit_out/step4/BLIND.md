# DescentNet without the dataset label, and with one spacing for all datasets

"No label" = the routing gates are averaged instead of picked by the dataset label (the code path the model has for this). "Spacing 0.5" = PSFHS images get the same spacing input as every other dataset instead of 1.0. Normal = step 3 (AoP, same Mac) or the stored results (Dice).

| setting | test set | images | measure | normal (true label, dataset spacing) | this setting | Wilcoxon p |
|---|---|---|---|---|---|---|
| no label: IUGC Testing landmarks | IUGC Testing | 501 | AoP error, mean abs (deg) | 5.106 | 5.075 | <0.001 |
| no label: IUGC Testing landmarks | IUGC Testing | 501 | landmark error (px) | 6.260 | 6.258 | 0.12 |
| no label: segmentation | JNU-IFM | 96 | Dice | 0.9700 | 0.9706 | 0.059 |
| no label: segmentation | MF-Video | 40 | Dice | 0.9051 | 0.9041 | 0.88 |
| no label: segmentation | PSFHS | 127 | Dice | 0.9612 | 0.9612 | 0.23 |
| spacing 0.5, label kept: PSFHS | PSFHS | 127 | Dice | 0.9612 | 0.9527 | <0.001 |
| spacing 0.5, no label: PSFHS | PSFHS | 127 | Dice | 0.9612 | 0.9504 | <0.001 |
