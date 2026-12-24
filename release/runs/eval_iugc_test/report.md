# Evaluation report

Same test images for every model (split seed 42); TTA (mask flip): on; landmarks without TTA. Reference for the tests: `main`.
p-values: paired two-sided Wilcoxon signed-rank on per-image values, Holm-corrected across all models in this table. ✓ = significantly different from the reference (adjusted p < 0.05).

## Test network

| Model | Dice | HD95 (px) | IoU | MRE (mm) | SDR@2mm | SDR@4mm | p Dice | p MRE |
|---|---|---|---|---|---|---|---|---|
| main (3 seeds, mean ± std over seeds) | n/a | n/a | n/a | 3.12 ± 0.01 | 0.451 | 0.773 |  |  |
| main@1 | n/a | n/a | n/a | 3.11 ± 1.75 | 0.453 | 0.770 |  | 1 |
| main@2 | n/a | n/a | n/a | 3.11 ± 1.81 | 0.454 | 0.778 |  | 1 |
| main | n/a | n/a | n/a | 3.13 ± 1.88 | 0.446 | 0.771 |  |  |

## Ablations

| Model | Dice | HD95 (px) | IoU | MRE (mm) | SDR@2mm | SDR@4mm | p Dice | p MRE |
|---|---|---|---|---|---|---|---|---|
| abl_A1@1 | n/a | n/a | n/a | 3.27 ± 2.06 | 0.436 | 0.747 |  | 0.021 ✓ |
| abl_A1@2 | n/a | n/a | n/a | 3.14 ± 1.90 | 0.441 | 0.769 |  | 1 |
| abl_A1 | n/a | n/a | n/a | 3.16 ± 1.93 | 0.434 | 0.768 |  | 1 |
| abl_A2 | n/a | n/a | n/a | 3.09 ± 1.65 | 0.445 | 0.769 |  | 1 |
| abl_A3 | n/a | n/a | n/a | 3.15 ± 1.87 | 0.452 | 0.756 |  | 1 |
| abl_A3b | n/a | n/a | n/a | 3.08 ± 1.68 | 0.444 | 0.772 |  | 1 |
| abl_A4 | n/a | n/a | n/a | 3.12 ± 1.58 | 0.426 | 0.758 |  | 1 |
| abl_A5 | n/a | n/a | n/a | 3.21 ± 1.93 | 0.436 | 0.756 |  | 1 |
| abl_A6 | n/a | n/a | n/a | 3.14 ± 1.88 | 0.446 | 0.762 |  | 1 |
| abl_A7 | n/a | n/a | n/a | 3.03 ± 1.86 | 0.468 | 0.772 |  | 1 |
| abl_A8 | n/a | n/a | n/a | 3.12 ± 1.72 | 0.441 | 0.762 |  | 1 |
| abl_A8b | n/a | n/a | n/a | 3.09 ± 1.70 | 0.442 | 0.764 |  | 1 |
| abl_B1 | n/a | n/a | n/a | 4.79 ± 2.55 | 0.176 | 0.536 |  | 1.2e-59 ✓ |
| abl_B2 | n/a | n/a | n/a | 3.16 ± 1.83 | 0.440 | 0.764 |  | 1 |
| abl_B3 | n/a | n/a | n/a | 3.22 ± 1.96 | 0.424 | 0.754 |  | 0.31 |
| abl_B4 | n/a | n/a | n/a | 3.17 ± 1.86 | 0.441 | 0.763 |  | 0.31 |
| abl_C1 | n/a | n/a | n/a | 3.12 ± 1.73 | 0.442 | 0.769 |  | 1 |
| abl_C2 | n/a | n/a | n/a | 3.16 ± 1.81 | 0.445 | 0.764 |  | 1 |
| abl_C3 | n/a | n/a | n/a | 3.21 ± 2.01 | 0.443 | 0.752 |  | 1 |
| abl_C4 | n/a | n/a | n/a | 3.48 ± 1.66 | 0.373 | 0.726 |  | 7.5e-13 ✓ |
| abl_D1 | n/a | n/a | n/a | 39.45 ± 3.61 | 0.002 | 0.005 |  | 3.2e-82 ✓ |
| abl_D2 | n/a | n/a | n/a | 3.55 ± 1.95 | 0.357 | 0.699 |  | 7.7e-23 ✓ |
| abl_D3 | n/a | n/a | n/a | 3.15 ± 1.84 | 0.466 | 0.763 |  | 1 |

## Segmentation baselines

| Model | Dice | HD95 (px) | IoU | MRE (mm) | SDR@2mm | SDR@4mm | p Dice | p MRE |
|---|---|---|---|---|---|---|---|---|
| seg_attn_unet | n/a | n/a | n/a | n/a | nan | nan |  |  |
| seg_hvmunet | n/a | n/a | n/a | n/a | nan | nan |  |  |
| seg_mcssm | n/a | n/a | n/a | n/a | nan | nan |  |  |
| seg_nnunet | n/a | n/a | n/a | n/a | nan | nan |  |  |
| seg_psfhsnet | n/a | n/a | n/a | n/a | nan | nan |  |  |
| seg_segformer | n/a | n/a | n/a | n/a | nan | nan |  |  |
| seg_swinunet | n/a | n/a | n/a | n/a | nan | nan |  |  |
| seg_swinunetr | n/a | n/a | n/a | n/a | nan | nan |  |  |
| seg_transunet | n/a | n/a | n/a | n/a | nan | nan |  |  |
| seg_uctransnet | n/a | n/a | n/a | n/a | nan | nan |  |  |
| seg_unet | n/a | n/a | n/a | n/a | nan | nan |  |  |
| seg_vmunet | n/a | n/a | n/a | n/a | nan | nan |  |  |

## Landmark baselines

| Model | Dice | HD95 (px) | IoU | MRE (mm) | SDR@2mm | SDR@4mm | p Dice | p MRE |
|---|---|---|---|---|---|---|---|---|
| lmk_hrnet_w32 | n/a | n/a | n/a | 3.85 ± 2.39 | 0.293 | 0.661 |  | 8.6e-23 ✓ |
| lmk_lunet_lmk | n/a | n/a | n/a | 6.08 ± 3.27 | 0.147 | 0.413 |  | 5e-73 ✓ |
| lmk_phdnet | n/a | n/a | n/a | 3.32 ± 1.94 | 0.389 | 0.723 |  | 0.00021 ✓ |
| lmk_simcc | n/a | n/a | n/a | 3.94 ± 2.03 | 0.260 | 0.631 |  | 6.2e-31 ✓ |
| lmk_tokenpose | n/a | n/a | n/a | 4.06 ± 1.84 | 0.226 | 0.582 |  | 2.8e-38 ✓ |
| lmk_unet_hm | n/a | n/a | n/a | 3.96 ± 2.31 | 0.279 | 0.626 |  | 6.8e-34 ✓ |
| lmk_vitpose | n/a | n/a | n/a | 6.81 ± 3.86 | 0.089 | 0.315 |  | 3.2e-76 ✓ |

## Joint baselines

| Model | Dice | HD95 (px) | IoU | MRE (mm) | SDR@2mm | SDR@4mm | p Dice | p MRE |
|---|---|---|---|---|---|---|---|---|
| joint_dann | n/a | n/a | n/a | 3.36 ± 1.64 | 0.346 | 0.717 |  | 7.9e-09 ✓ |
| joint_dtnet | n/a | n/a | n/a | 3.31 ± 1.60 | 0.399 | 0.735 |  | 3.6e-06 ✓ |
| joint_hardshare | n/a | n/a | n/a | 3.87 ± 2.04 | 0.261 | 0.652 |  | 1e-33 ✓ |
| joint_skullengine | n/a | n/a | n/a | 3.97 ± 2.03 | 0.244 | 0.607 |  | 1.5e-32 ✓ |
| joint_swinmt | n/a | n/a | n/a | 4.30 ± 2.26 | 0.220 | 0.584 |  | 4.7e-42 ✓ |
