# DescentNet step 5 on the Mac

2026-12-06 20:46, step5.py 2026-12-05, Python 3.14.7, arm64

| part | result | minutes | note |
|---|---|---|---|
| inventory | done | 1.6 | 4 of 40 usable; 36 missing |
| size | done | 0.0 | 501 images; 1 size(s) |
| aop | done | 0.0 | 4 models scored; 36 without checkpoint |
| probes | done | 178.3 | 12 of 12 settings done |

## Checkpoints

| model | status | file | md5 |
|---|---|---|---|
| main | matches stored results | runs/seed42/main/main_best.pth | 338e35b8e2bc2ca6e1455a82e5ec29f5 |
| abl_A1 | missing | runs/seed42/abl_A1/abl_A1_best.pth |  |
| abl_A2 | missing | runs/seed42/abl_A2/abl_A2_best.pth |  |
| abl_A3 | missing | runs/seed42/abl_A3/abl_A3_best.pth |  |
| abl_A3b | missing | runs/seed42/abl_A3b/abl_A3b_best.pth |  |
| abl_A4 | matches stored results | runs/seed42/abl_A4/abl_A4_best.pth | 7ce891fc361fb3d2c001e22fedace388 |
| abl_A5 | missing | runs/seed42/abl_A5/abl_A5_best.pth |  |
| abl_A6 | missing | runs/seed42/abl_A6/abl_A6_best.pth |  |
| abl_A7 | missing | runs/seed42/abl_A7/abl_A7_best.pth |  |
| abl_A8 | missing | runs/seed42/abl_A8/abl_A8_best.pth |  |
| abl_A8b | missing | runs/seed42/abl_A8b/abl_A8b_best.pth |  |
| abl_B1 | missing | runs/seed42/abl_B1/abl_B1_best.pth |  |
| abl_B2 | missing | runs/seed42/abl_B2/abl_B2_best.pth |  |
| abl_B3 | missing | runs/seed42/abl_B3/abl_B3_best.pth |  |
| abl_B4 | missing | runs/seed42/abl_B4/abl_B4_best.pth |  |
| abl_C1 | missing | runs/seed42/abl_C1/abl_C1_best.pth |  |
| abl_C2 | missing | runs/seed42/abl_C2/abl_C2_best.pth |  |
| abl_C3 | missing | runs/seed42/abl_C3/abl_C3_best.pth |  |
| abl_C4 | missing | runs/seed42/abl_C4/abl_C4_best.pth |  |
| abl_D1 | missing | runs/seed42/abl_D1/abl_D1_best.pth |  |
| abl_D2 | missing | runs/seed42/abl_D2/abl_D2_best.pth |  |
| abl_D3 | missing | runs/seed42/abl_D3/abl_D3_best.pth |  |
| joint_dtnet | matches stored results | runs/seed42/joint_dtnet/dtnet_best.pth | d70fad62c31d76327d06b33ac540ce74 |
| joint_skullengine | missing | runs/seed42/joint_skullengine/skullengine_best.pth |  |
| joint_dann | missing | runs/seed42/joint_dann/dann_best.pth |  |
| joint_hardshare | missing | runs/seed42/joint_hardshare/hardshare_best.pth |  |
| joint_swinmt | missing | runs/seed42/joint_swinmt/swinmt_best.pth |  |
| lmk_unet_hm | missing | runs/seed42/lmk_unet_hm/unet_hm_best.pth |  |
| lmk_phdnet | matches stored results | runs/seed42/lmk_phdnet/phdnet_best.pth | 7c6b55f9824c47b56a3b306c09297e5b |
| lmk_hrnet_w32 | missing | runs/seed42/lmk_hrnet_w32/hrnet_w32_best.pth |  |
| lmk_lunet_lmk | missing | runs/seed42/lmk_lunet_lmk/lunet_lmk_best.pth |  |
| lmk_simcc | missing | runs/seed42/lmk_simcc/simcc_best.pth |  |
| lmk_vitpose | missing | runs/seed42/lmk_vitpose/vitpose_best.pth |  |
| lmk_tokenpose | missing | runs/seed42/lmk_tokenpose/tokenpose_best.pth |  |
| main@1 | no candidate matches the stored results | runs/seed1/main/main_best.pth |  |
| main@2 | no candidate matches the stored results | runs/seed2/main/main_best.pth |  |
| abl_A1@1 | missing | runs/seed1/abl_A1/abl_A1_best.pth |  |
| abl_A1@2 | missing | runs/seed2/abl_A1/abl_A1_best.pth |  |
| lodo_IUGC2024 | missing | runs/seed42/lodo_IUGC2024/lodo_iugc2024_best.pth |  |
| lodo_MF-Video | missing | runs/seed42/lodo_MF-Video/lodo_mf_video_best.pth |  |

## IUGC 2025 image sizes

| width x height | images |
|---|---|
| 512 x 512 | 501 |

AoP from the ground-truth points on the 256 grid vs the AoP in the IUGC file: 501 images, mean absolute difference 0.000 deg, largest 0.000 deg.

## AoP of every landmark model

| model | held-out images | AoP error, mean abs [95% CI] (deg) | median | signed | landmark px | p vs DescentNet (Holm) | in-split IUGC AoP | in-split MF-Video AoP |
|---|---|---|---|---|---|---|---|---|
| abl_A4 | 501 | 4.79 [4.36, 5.25] | 3.56 | -2.29 | 6.24 | 0.54 | 2.80 | 5.73 |
| joint_dtnet | 501 | 4.97 [4.58, 5.37] | 3.84 | -1.37 | 6.61 | 0.54 | 3.23 | 7.66 |
| main | 501 | 5.11 [4.56, 5.69] | 3.57 | -1.99 | 6.26 |  | 2.92 | 5.92 |
| lmk_phdnet | 501 | 5.45 [5.02, 5.93] | 4.22 | -2.30 | 6.64 | <0.001 | 2.48 | 6.04 |

## DescentNet parts switched off

| setting | what is switched off | held-out AoP error (deg) | p | held-out landmark px | p | Dice JNU-IFM (96) | p | Dice PSFHS (127) | p | Dice MF-Video (40) | p | HD95 outline px |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | DescentNet as tested (true dataset label), single pass | 5.11 |  | 6.26 |  | 0.9686 |  | 0.9597 |  | 0.9029 |  | 6.36 |
| no_label | no dataset label: CDFR gates averaged | 5.07 | <0.001 | 6.26 | 0.12 | 0.9696 | 0.014 | 0.9600 | 0.97 | 0.9024 | 0.4 | 6.37 |
| cdfr_gate_off | CDFR gate removed: bottleneck output = refined features | 5.04 | <0.001 | 6.28 | 1 | 0.9690 | 0.69 | 0.9599 | 0.81 | 0.9019 | 0.62 | 6.45 |
| dras_off | D-RAS off in all four encoder stages (no spacing input) | 5.20 | 0.025 | 6.31 | 0.0049 | 0.9662 | <0.001 | 0.9538 | <0.001 | 0.9043 | 0.012 | 6.86 |
| dras_gates_off | D-RAS direction gates fixed at 1 (scale and shift kept) | 5.13 | 0.51 | 6.26 | 0.044 | 0.9686 | 0.9 | 0.9596 | 0.32 | 0.9030 | 0.97 | 6.36 |
| dras_affine_off | D-RAS scale and shift off (direction gates kept) | 5.20 | 0.025 | 6.31 | 0.0079 | 0.9663 | <0.001 | 0.9539 | <0.001 | 0.9045 | 0.0064 | 6.80 |
| dras_content_off | D-RAS content part of the code set to zero | 5.11 | 0.097 | 6.26 | 0.17 | 0.9687 | 0.75 | 0.9596 | 0.17 | 0.9030 | 0.92 | 6.42 |
| spacing_05_all | spacing 0.5 for every image (PSFHS normally gets 1.0) | 5.11 |  | 6.26 |  | 0.9686 |  | 0.9514 | <0.001 | 0.9029 |  | 6.87 |
| enc_mamba_off_12 | encoder Mamba branch off in stages 1 and 2 | 5.22 | 0.019 | 6.34 | 0.0082 | 0.9681 | 0.05 | 0.9587 | 0.0048 | 0.9017 | 0.9 | 6.47 |
| enc_mamba_off_34 | encoder Mamba branch off in stages 3 and 4 | 5.21 | 0.41 | 6.45 | <0.001 | 0.9681 | 0.028 | 0.9561 | 0.0026 | 0.9041 | 0.93 | 6.72 |
| dec_mamba_off | Mamba residuals off in both decoders and in DPAF | 5.19 | 0.094 | 6.31 | 0.45 | 0.8576 | <0.001 | 0.9285 | <0.001 | 0.8530 | <0.001 | 23.45 |
| dpaf_attention_off | DPAF channel and spatial attention off (weights = 1) | 5.11 |  | 6.26 |  | 0.8682 | <0.001 | 0.9401 | <0.001 | 0.8769 | 0.037 | 31.43 |

