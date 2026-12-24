# HD95 by model

HD95 = 95th percentile of boundary-to-boundary distances (lower is better); mean +- SD over test images (for DescentNet: mean over seeds, SD over seeds). mm assumes 0.5 mm/px except PSFHS.

| Model | Group | n | Dice | HD95 (px) | HD95 (mm) | Old HD95 (px) |
|---|---|---|---|---|---|---|
| main (3 seeds) | Test network | 763 | 0.9594 | 7.73 +- 0.29 | 4.35 +- 0.16 | 1.78 |
| main | Test network | 763 | 0.9594 | 7.39 +- 11.21 | 4.17 +- 5.83 | 1.65 |
| main@2 | Test network | 763 | 0.9604 | 7.86 +- 11.96 | 4.43 +- 6.24 | 1.62 |
| main@1 | Test network | 763 | 0.9584 | 7.93 +- 12.01 | 4.45 +- 6.26 | 2.08 |
| abl_A3 | Ablation | 763 | 0.9606 | 6.70 +- 10.33 | 3.84 +- 5.48 | 1.47 |
| abl_A1@2 | Ablation | 763 | 0.9603 | 6.79 +- 10.70 | 3.88 +- 5.63 | 1.80 |
| abl_A4 | Ablation | 763 | 0.9583 | 6.90 +- 10.65 | 3.98 +- 5.83 | 1.84 |
| abl_B1 | Ablation | 763 | 0.9577 | 6.91 +- 10.40 | 3.93 +- 5.56 | 1.81 |
| abl_A2 | Ablation | 763 | 0.9595 | 6.97 +- 10.57 | 3.97 +- 5.61 | 1.52 |
| abl_A8 | Ablation | 763 | 0.9582 | 6.98 +- 10.39 | 3.98 +- 5.51 | 1.87 |
| abl_A1 | Ablation | 763 | 0.9596 | 7.04 +- 11.10 | 4.03 +- 5.85 | 1.94 |
| abl_A7 | Ablation | 763 | 0.9590 | 7.14 +- 10.56 | 4.06 +- 5.60 | 1.58 |
| abl_B3 | Ablation | 763 | 0.9586 | 7.16 +- 10.77 | 4.07 +- 5.64 | 1.78 |
| abl_A1@1 | Ablation | 763 | 0.9584 | 7.18 +- 11.26 | 4.08 +- 5.93 | 2.15 |
| abl_A6 | Ablation | 763 | 0.9593 | 7.27 +- 11.17 | 4.15 +- 6.35 | 1.76 |
| abl_B4 | Ablation | 763 | 0.9601 | 7.31 +- 11.12 | 4.13 +- 5.78 | 1.58 |
| abl_A8b | Ablation | 763 | 0.9594 | 7.35 +- 11.37 | 4.18 +- 6.05 | 1.63 |
| abl_C3 | Ablation | 763 | 0.9598 | 7.49 +- 11.38 | 4.23 +- 5.96 | 1.73 |
| abl_C1 | Ablation | 763 | 0.9585 | 7.53 +- 11.40 | 4.27 +- 6.11 | 1.82 |
| abl_A5 | Ablation | 763 | 0.9591 | 7.55 +- 11.40 | 4.26 +- 5.96 | 1.70 |
| abl_A3b | Ablation | 763 | 0.9597 | 7.60 +- 11.59 | 4.30 +- 6.06 | 1.62 |
| abl_C2 | Ablation | 763 | 0.9591 | 7.94 +- 11.99 | 4.45 +- 6.22 | 1.59 |
| abl_B2 | Ablation | 763 | 0.9582 | 8.24 +- 12.31 | 4.60 +- 6.35 | 1.85 |
| abl_D2 | Ablation | 763 | 0.9553 | 8.31 +- 11.95 | 4.66 +- 6.26 | 1.92 |
| abl_D1 | Ablation | 763 | 0.9376 | 10.11 +- 11.48 | 5.52 +- 5.89 | 2.35 |
| abl_D3 | Ablation | 763 | 0.9363 | 10.58 +- 11.61 | 5.76 +- 5.91 | 2.48 |
| abl_C4 | Ablation | 763 | 0.9043 | 22.14 +- 26.02 | 12.28 +- 13.66 | 10.27 |
| seg_vmunet | Segmentation baseline | 763 | 0.9579 | 6.78 +- 10.33 | 3.94 +- 5.83 | 1.70 |
| seg_nnunet | Segmentation baseline | 763 | 0.9586 | 6.97 +- 10.59 | 3.97 +- 5.64 | 1.72 |
| seg_transunet | Segmentation baseline | 763 | 0.9587 | 7.04 +- 10.73 | 4.01 +- 5.72 | 1.56 |
| seg_hvmunet | Segmentation baseline | 763 | 0.9586 | 7.06 +- 10.42 | 4.04 +- 5.58 | 1.42 |
| seg_unet | Segmentation baseline | 763 | 0.9574 | 7.12 +- 10.88 | 4.09 +- 6.14 | 1.88 |
| seg_swinunetr | Segmentation baseline | 763 | 0.9567 | 7.14 +- 10.28 | 4.09 +- 5.41 | 1.35 |
| seg_psfhsnet | Segmentation baseline | 763 | 0.9554 | 7.20 +- 10.71 | 4.13 +- 6.11 | 1.50 |
| seg_attn_unet | Segmentation baseline | 763 | 0.9567 | 7.29 +- 11.07 | 4.17 +- 6.20 | 2.17 |
| seg_uctransnet | Segmentation baseline | 763 | 0.9578 | 7.29 +- 11.18 | 4.14 +- 5.96 | 1.94 |
| seg_segformer | Segmentation baseline | 763 | 0.9527 | 7.37 +- 10.46 | 4.20 +- 5.69 | 1.46 |
| seg_swinunet | Segmentation baseline | 763 | 0.9541 | 7.38 +- 10.53 | 4.22 +- 5.52 | 1.40 |
| seg_mcssm | Segmentation baseline | 763 | 0.9092 | 14.19 +- 16.57 | 8.16 +- 8.98 | 4.66 |
| joint_hardshare | Joint baseline | 763 | 0.9575 | 7.14 +- 10.91 | 4.10 +- 6.06 | 1.98 |
| joint_dann | Joint baseline | 763 | 0.9582 | 7.18 +- 11.12 | 4.12 +- 6.03 | 1.97 |
| joint_skullengine | Joint baseline | 763 | 0.9503 | 8.00 +- 10.93 | 4.64 +- 6.07 | 2.10 |
| joint_swinmt | Joint baseline | 763 | 0.9454 | 8.29 +- 9.83 | 4.93 +- 6.04 | 1.55 |
| joint_dtnet | Joint baseline | 763 | 0.9487 | 9.07 +- 11.63 | 5.26 +- 6.68 | 1.82 |
