# AoP and landmark error of the 4 trained models

2026-12-01 13:44. AoP at PS2 between PS2->PS1 and PS2->FH2 (as the earlier code). Error = AoP from the predicted landmarks minus AoP from the true landmarks of the same image. Landmark error in pixels of the 256-pixel grid, and in mm* (pixels times the pixel size the earlier code assumes). "Same model as stored?" compares every image's landmark error with the stored result (yes = median difference under 0.01 mm* and largest under 0.1 mm*).

| set | model | images | with AoP | AoP error, mean abs (deg) | median abs (deg) | mean signed (deg) | landmark error (px) | landmark error (mm*) | stored (mm*) | max diff vs stored (mm*) | same model as stored? |
|---|---|---|---|---|---|---|---|---|---|---|---|
| IUGC Testing (held out) | abl_A4 | 501 | 501 | 4.79 | 3.56 | -2.29 | 6.24 | 3.118 | 3.118 | 0.0000 | yes |
| IUGC Testing (held out) | joint_dtnet | 501 | 501 | 4.97 | 3.84 | -1.37 | 6.61 | 3.306 | 3.306 | 0.0000 | yes |
| IUGC Testing (held out) | lmk_phdnet | 501 | 501 | 5.45 | 4.22 | -2.30 | 6.64 | 3.318 | 3.318 | 0.0001 | yes |
| IUGC Testing (held out) | main | 501 | 501 | 5.11 | 3.57 | -1.99 | 6.26 | 3.130 | 3.130 | 0.0000 | yes |
| in-split test | abl_A4 | 77 | 77 | 4.32 | 2.25 | 2.46 | 4.02 | 2.012 | 2.012 | 0.0000 | yes |
| in-split test | joint_dtnet | 77 | 77 | 5.53 | 2.83 | 3.63 | 5.52 | 2.760 | 2.760 | 0.0000 | yes |
| in-split test | lmk_phdnet | 77 | 77 | 4.33 | 2.52 | 2.44 | 4.59 | 2.294 | 2.294 | 0.0000 | yes |
| in-split test | main | 77 | 77 | 4.48 | 2.95 | 2.92 | 4.38 | 2.188 | 2.188 | 0.0000 | yes |

