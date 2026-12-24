# What the predicted masks cover

The true mask is split back into symphysis and head; "covered" = share of that structure's true pixels inside the predicted mask.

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

## DescentNet vs A4, same images

| measure | paired images | DescentNet | A4 (CNN only) | Wilcoxon p |
|---|---|---|---|---|
| dice | 763 | 0.9594 | 0.9583 | 0.24 |
| ps_covered | 659 | 0.8984 | 0.9369 | 0.35 |
| fh_covered | 763 | 0.9639 | 0.9633 | 0.028 |
| hd95_outline_px | 763 | 7.3940 | 6.8994 | 0.26 |
