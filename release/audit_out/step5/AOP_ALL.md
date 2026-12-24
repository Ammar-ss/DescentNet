# AoP of every landmark model

Held out: 501 IUGC 2025 test images. In-split: IUGC 37, MF-Video 40. AoP at PS2 between PS1 and FH2 on the 256 grid; CI: percentile bootstrap, 5,000 resamples; p: paired Wilcoxon on absolute AoP error against DescentNet, Holm-corrected. LODO models are run without the dataset label.

| model | held-out images | AoP error, mean abs [95% CI] (deg) | median | signed | landmark px | p vs DescentNet (Holm) | in-split IUGC AoP | in-split MF-Video AoP |
|---|---|---|---|---|---|---|---|---|
| abl_A4 | 501 | 4.79 [4.36, 5.25] | 3.56 | -2.29 | 6.24 | 0.54 | 2.80 | 5.73 |
| joint_dtnet | 501 | 4.97 [4.58, 5.37] | 3.84 | -1.37 | 6.61 | 0.54 | 3.23 | 7.66 |
| main | 501 | 5.11 [4.56, 5.69] | 3.57 | -1.99 | 6.26 |  | 2.92 | 5.92 |
| lmk_phdnet | 501 | 5.45 [5.02, 5.93] | 4.22 | -2.30 | 6.64 | <0.001 | 2.48 | 6.04 |
