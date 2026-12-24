# DescentNet step 3 on the Mac

2026-12-01 15:07, step3.py 2026-12-01b, Python 3.14.7, arm64

| part | result | minutes | note |
|---|---|---|---|
| models | done | 0.1 | 4 of 4 in place |
| check | done | 0.7 | same test images as the stored results; split of 9,100 images written |
| aop | done | 33.8 | 4 models scored |
| masks | done | 57.0 | 8,199 masks read (0 unreadable) |
| bn | done | 25.9 | 17 checkpoints, both copies on 96 test images |

## Checkpoints in place

| model | file | MB | md5 | epoch | M parameters |
|---|---|---|---|---|---|
| main | main_best.pth | 107.8 | 338e35b8e2bc2ca6e1455a82e5ec29f5 | 94 | 13.44 |
| joint_dtnet | dtnet_best.pth | 212.4 | d70fad62c31d76327d06b33ac540ce74 | 99 | 26.51 |
| lmk_phdnet | phdnet_best.pth | 148.3 | 7c6b55f9824c47b56a3b306c09297e5b | 99 | 18.5 |
| abl_A4 | abl_A4_best.pth | 105.1 | 7ce891fc361fb3d2c001e22fedace388 | 100 | 13.12 |

## AoP and landmark error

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

## Mask values

| dataset | mask folder | masks read | non-zero value | masks with it | median share of the non-zero pixels |
|---|---|---|---|---|---|
| JNU-IFM | mask | 3932 | 8 | 3932 | 0.895 |
| JNU-IFM | mask | 3932 | 7 | 2962 | 0.113 |
| JNU-IFM | used | 3932 | 0/255/0 | 3932 | 0.895 |
| JNU-IFM | used | 3932 | 255/0/0 | 2962 | 0.113 |
| MF-Video | mask_enhance | 2569 | 0/255/0 | 2569 | 0.886 |
| MF-Video | mask_enhance | 2569 | 255/0/0 | 2569 | 0.114 |
| MF-Video | used | 2909 | 7 | 2569 | 0.114 |
| MF-Video | used | 2909 | 8 | 2569 | 0.886 |
| MF-Video | used | 2909 | 127 | 340 | 0.107 |
| MF-Video | used | 2909 | 255 | 340 | 0.893 |
| PSFHS | used | 1358 | 1 | 1358 | 0.107 |
| PSFHS | used | 1358 | 2 | 1358 | 0.893 |

## BatchNorm bug, same weights

| model | epoch saved | BN at start, EMA copy | BN at start, raw copy | Dice stored (bug, whole test) | Dice EMA copy | Dice raw copy | Dice retrained after fix | MRE stored (bug, whole test) | MRE EMA copy | MRE raw copy | MRE retrained after fix |
|---|---|---|---|---|---|---|---|---|---|---|---|
| joint_dann | 21 | 42 of 42 | 0 of 42 | 0.5908 | 0.6880 | 0.9453 | 0.9520 | 37.35 | 38.73 | 4.19 | 2.66 |
| joint_dtnet | 10 | 34 of 34 | 0 of 34 | 0.2525 | 0.2889 | 0.9152 | 0.9434 | 27.02 | 26.91 | 7.78 | 2.89 |
| joint_hardshare | 13 | 40 of 40 | 0 of 40 | 0.2663 | 0.3297 | 0.9273 | 0.9486 | 37.03 | 38.66 | 9.04 | 2.99 |
| joint_skullengine | 23 | 50 of 50 | 0 of 50 | 0.0000 | 0.0000 | 0.9329 | 0.9454 | 36.28 | 36.46 | 5.84 | 2.92 |
| joint_swinmt | 6 | 1 of 1 | 0 of 1 | 0.8829 | 0.8792 | 0.9022 | 0.9391 | 16.14 | 12.53 | 7.79 | 3.07 |
| lmk_hrnet_w32 | 66 | 166 of 166 | 0 of 166 |  |  |  |  | 36.48 | 36.63 | 5.72 | 2.81 |
| lmk_lunet_lmk | 11 | 33 of 33 | 0 of 33 |  |  |  |  | 36.81 | 36.72 | 7.73 | 4.15 |
| lmk_phdnet | 100 | 34 of 34 | 0 of 34 |  |  |  |  | 36.46 | 36.43 | 6.43 | 2.48 |
| lmk_simcc | 15 | 9 of 9 | 0 of 9 |  |  |  |  | 36.81 | 36.67 | 38.48 | 2.80 |
| lmk_tokenpose | 22 | 9 of 9 | 0 of 9 |  |  |  |  | 36.01 | 46.51 | 46.99 | 2.96 |
| lmk_unet_hm | 53 | 16 of 16 | 0 of 16 |  |  |  |  | 36.81 | 36.71 | 4.59 | 3.17 |
| seg_attn_unet | 9 | 18 of 18 | 0 of 18 | 0.0000 | 0.0000 | 0.9422 | 0.9495 |  |  |  |  |
| seg_psfhsnet | 23 | 2 of 2 | 0 of 2 | 0.6113 | 0.6185 | 0.9404 | 0.9499 |  |  |  |  |
| seg_segformer | 23 | 2 of 2 | 0 of 2 | 0.6714 | 0.6858 | 0.9369 | 0.9478 |  |  |  |  |
| seg_transunet | 14 | 16 of 16 | 0 of 16 | 0.5640 | 0.6214 | 0.9400 | 0.9520 |  |  |  |  |
| seg_uctransnet | 14 | 18 of 18 | 0 of 18 | 0.0000 | 0.0000 | 0.9429 | 0.9503 |  |  |  |  |
| seg_unet | 12 | 18 of 18 | 0 of 18 | 0.0000 | 0.0000 | 0.9441 | 0.9490 |  |  |  |  |

## Check

2026-12-01 13:11

9100 images loaded; train 7768, val 475, test 857

| dataset | test images now | test images in the stored results |
|---|---|---|
| IUGC2024 | 94 | 94 |
| JNU-IFM | 596 | 596 |
| MF-Video | 40 | 40 |
| PSFHS | 127 | 127 |

- same image at the same position: 857 of 857
- in both (any position): 857; only now: 0; only stored: 0
- IUGC Testing images now: 501; stored: 501; same at the same position: 501

**SAME TEST IMAGES AS BEFORE.**

