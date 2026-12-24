# EMA BatchNorm bug: two copies of the same training run

Both copies of each runs_stale_batchnorm checkpoint scored with the earlier evaluate.py (flip TTA for masks) on the same 96 test images. "Retrained after fix" = stored result of the retrained baseline on the same images. MRE in mm* as the earlier code reports it.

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
