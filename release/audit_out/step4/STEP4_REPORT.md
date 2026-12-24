# DescentNet step 4 on the Mac

2026-12-02 20:52, step4.py 2026-12-02, Python 3.14.7, arm64

| part | result | minutes | note |
|---|---|---|---|
| twins | done | 0.0 | 1,358 test images matched against the whole training split |
| blind | done | 0.7 | 4 of 4 settings done |
| coverage | done | 57.3 | 2 of 2 models done |
| seeds | done | 36.2 | 2 other-split models scored |

## Closest training image of every test image

| set | dataset | images | closest training image 0.95 or more | twin (0.99 or more) | twin that has labels | twins from the same dataset | twins from another dataset | the image itself is in training without labels |
|---|---|---|---|---|---|---|---|---|
| in-split test | IUGC2024 | 94 | 27 (28.7%) | 26 (27.7%) | 26 (27.7%) | 0 | 26 | 0 |
| in-split test | JNU-IFM | 596 | 458 (76.8%) | 378 (63.4%) | 378 (63.4%) | 0 | 378 | 0 |
| in-split test | MF-Video | 40 | 29 (72.5%) | 28 (70.0%) | 28 (70.0%) | 1 | 27 | 0 |
| in-split test | PSFHS | 127 | 90 (70.9%) | 23 (18.1%) | 23 (18.1%) | 10 | 13 | 0 |
| in-split test | all | 857 | 604 (70.5%) | 455 (53.1%) | 455 (53.1%) | 11 | 444 | 0 |
| IUGC Testing (held out) | IUGC2024 | 501 | 25 (5.0%) | 16 (3.2%) | 0 (0.0%) | 16 | 0 | 388 |
| IUGC Testing (held out) | all | 501 | 25 (5.0%) | 16 (3.2%) | 0 (0.0%) | 16 | 0 | 388 |

## DescentNet without the dataset label / with one spacing

| setting | test set | images | measure | normal (true label, dataset spacing) | this setting | Wilcoxon p |
|---|---|---|---|---|---|---|
| no label: IUGC Testing landmarks | IUGC Testing | 501 | AoP error, mean abs (deg) | 5.106 | 5.075 | <0.001 |
| no label: IUGC Testing landmarks | IUGC Testing | 501 | landmark error (px) | 6.260 | 6.258 | 0.12 |
| no label: segmentation | JNU-IFM | 96 | Dice | 0.9700 | 0.9706 | 0.059 |
| no label: segmentation | MF-Video | 40 | Dice | 0.9051 | 0.9041 | 0.88 |
| no label: segmentation | PSFHS | 127 | Dice | 0.9612 | 0.9612 | 0.23 |
| spacing 0.5, label kept: PSFHS | PSFHS | 127 | Dice | 0.9612 | 0.9527 | <0.001 |
| spacing 0.5, no label: PSFHS | PSFHS | 127 | Dice | 0.9612 | 0.9504 | <0.001 |

## What the predicted masks cover

| model | dataset | images | Dice (recomputed) | largest diff vs stored Dice | symphysis covered, mean | median | images with under half the symphysis covered | head covered, mean | share of the predicted mask outside the true mask | HD95 on outlines (px) | HD95 old way, stored (px) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| main | JNU-IFM | 596 | 0.9627 | 0.00006 | 0.893 | 0.976 | 38 of 492 | 0.968 | 0.035 | 7.44 | 1.72 |
| main | MF-Video | 40 | 0.9051 | 0.00000 | 0.838 | 0.892 | 1 of 40 | 0.890 | 0.065 | 12.05 | 3.76 |
| main | PSFHS | 127 | 0.9612 | 0.00000 | 0.940 | 0.961 | 0 of 127 | 0.966 | 0.039 | 5.72 | 0.65 |
| main | all | 763 | 0.9594 | 0.00006 | 0.898 | 0.972 | 39 of 659 | 0.964 | 0.038 | 7.39 | 1.65 |
| abl_A4 | JNU-IFM | 596 | 0.9625 | 0.00007 | 0.950 | 0.974 | 10 of 492 | 0.969 | 0.040 | 6.60 | 1.84 |
| abl_A4 | MF-Video | 40 | 0.9032 | 0.00000 | 0.831 | 0.911 | 2 of 40 | 0.895 | 0.074 | 13.12 | 4.46 |
| abl_A4 | PSFHS | 127 | 0.9559 | 0.00000 | 0.919 | 0.952 | 1 of 127 | 0.960 | 0.042 | 6.34 | 1.05 |
| abl_A4 | all | 763 | 0.9583 | 0.00007 | 0.937 | 0.971 | 13 of 659 | 0.963 | 0.042 | 6.90 | 1.84 |

| measure | paired images | DescentNet | A4 (CNN only) | Wilcoxon p |
|---|---|---|---|---|
| dice | 763 | 0.9594 | 0.9583 | 0.24 |
| ps_covered | 659 | 0.8984 | 0.9369 | 0.35 |
| fh_covered | 763 | 0.9639 | 0.9633 | 0.028 |
| hd95_outline_px | 763 | 7.3940 | 6.8994 | 0.26 |

## AoP across three training splits

| model | images | AoP error, mean abs (deg) | median abs (deg) | mean signed (deg) | landmark error (px) | Wilcoxon p vs seed42 |
|---|---|---|---|---|---|---|
| DescentNet split seed1 | 501 | 63.75 | 60.42 | -63.75 | 51.10 | <0.001 |
| DescentNet split seed2 | 501 | 62.12 | 59.23 | -62.08 | 51.18 | <0.001 |
| DescentNet split seed42 (the main model) | 501 | 5.11 | 3.57 | -1.99 | 6.26 |  |

