# De-duplicated split and results

This page has the de-duplicated split and the results of the paper, converted from its LaTeX tables. Every number
here is in the paper, and every per-image score behind it is in [`release/`](../release).

## The de-duplicated split

The split is a test for leakage. It shows how far shared images inflate a score, and it should not serve as a general benchmark or as a clinical cohort. In the code and the file names it is called `benchmark`.

<p align="center"><img src="../assets/benchmark.png" width="900" alt="How the de-duplicated split was built"></p>

The de-duplicated split, in images. The test part exceeds 20% because all 556 images in groups with an official IUGC 2025 test image are assigned to it.

| Subset | Images | Train | Val | Test |
|---|---:|---:|---:|---:|
| PSFHS | 1,358 | 958 | 132 | 268 |
| JNU-IFM | 6,224 | 3,845 | 839 | 1,540 |
| MF-Video, train folder | 2,569 | 2,070 | 126 | 373 |
| MF-Video, validation folder | 40 | 33 | 0 | 7 |
| MF-Video, test folder | 300 | 167 | 47 | 86 |
| IUGC 2025, labelled training | 300 | 300 | 0 | 0 |
| IUGC 2025, validation | 100 | 45 | 0 | 55 |
| IUGC 2025, test | 501 | 0 | 0 | 501 |
| Total | 11,392 | 7,418 | 1,144 | 2,830 |

The split is [`release/split/benchmark_split.csv`](../release/split/benchmark_split.csv), one row per image with its
release, folder, file, recording group, merged group and split. [`audit/step6.py`](../audit/step6.py) built it, and
[`BENCHMARK_SPLIT.md`](../release/split/BENCHMARK_SPLIT.md) has the counts and the check that no test image has a
near-copy in train or validation. To train on it with this code, set `split: benchmark` in
[`configs/config.yaml`](../configs/config.yaml).

The networks of this repository load only the JNU-IFM frames that show the head (`jnu_frame_label` 5 and 6). They skip 683
of the 3,845 JNU-IFM training frames and train on 6,735 images in all. The search for near-copies used every frame.

How to use it. We suggest training a method on this split in addition to its usual split and reporting the difference.

1. Train on `train`, choose settings on `val`, and score `test` once at the end.
2. If you use the unlabelled IUGC 2025 pool, drop the 4,327 near-copies of test images listed in
   [`unlabelled_pool_near_copies_of_test.csv`](../release/split/unlabelled_pool_near_copies_of_test.csv).
3. Read the landmarks in the order of [`LANDMARK_CONVENTION.md`](../release/LANDMARK_CONVENTION.md).
4. Report distances in pixels and give the image size they refer to. No release states a physical pixel spacing.
5. Go through the ten checks below.

[`scripts/score_benchmark.py`](../scripts/score_benchmark.py) scores a CSV of predicted points and a folder of
predicted masks on the test split, with the metrics of the paper and the ground truth read from your copies of the
releases. Any model of this repository trains on the split with `split: benchmark`, or `DN_SPLIT=benchmark`.

### Ten checks for studies on these datasets

The checks are grouped by the origin of the problem, which is the datasets, a choice that every evaluation has to make, or our own code. Each row gives a problem that we found, the recommended check, its effect on the results in this study, and the matching CLAIM 2024 reporting item. MR marks items that Metrics Reloaded also covers.

| Problem | Recommended check | Effect in this audit | CLAIM item |
|---|---|---|---|
| **In the datasets** | | | |
| 1. Copies of test images in training | Search all releases for near-copies of each test image, also when a whole release is left out, keep each patient in one part where the release identifies them, and report an independent test set first | 53.1% of the test images had a near-identical copy in training, and Dice on them was 0.034 higher. Trained on the de-duplicated split, networks scored 0.016 to 0.025 lower Dice and 1.3 to 2.5 px higher landmark error on the same images | Data partitions |
| 2. Landmarks stored in different orders | Check how each file is read against the dataset's own AoP values | For models not told the dataset, landmark error fell from 30.6 to 5.7 px once the files were read in one order | Reference standard |
| 3. No real pixel size | Report pixels and degrees, and vary any pixel-size input to examine how the model uses it | Giving DescentNet a different pixel size for the same images changed Dice by 0.0085, which no real calibration can explain | Preprocessing (MR) |
| **In choices that the evaluation leaves open** | | | |
| 4. One Dice for head and symphysis together | Report the Dice of a mask that holds only the head, and count missed symphyses | A head-only mask already scores 0.949. DescentNet missed the symphysis 39 times and A4 13 times, with the same Dice. Most of the misses were linked to one component | Metrics (MR) |
| 5. Hausdorff code | Compute HD95 on the outlines of the masks and name the code used | The common all-pixel code gave values 2.2 to 5.4 times too small and changed the ranking (Spearman 0.34) | Metrics, code (MR) |
| 6. Domain label given at test time | Score the model with the true label, no label, its own prediction and a wrong label | Dice changed by at most 0.0005, and DescentNet can be scored without the label | Model inputs |
| 7. AoP judged by its mean error | Report the bias, limits of agreement, slope, ICC and agreement at 120° | All 27 training runs underestimated wide angles, by 4.2 to 11.2° in the widest third, which the mean error hides | Statistics (MR) |
| 8. Unreported heatmap reading | State how points are read from the heatmaps, keep the reading used in training, flag wide heatmaps, and compare the head point with the outline of the predicted head | Reading the same heatmaps from their peak more than doubled the AoP error of two of the four networks. The 5% of images with the widest heatmaps held 41% of the errors above 20° | Failure analysis |
| 9. Unchecked explanation maps | Check that maps change when the weights are randomised, and run deletion, pointing and overlay checks | Integrated Gradients maps barely changed with random weights (ρ = 0.92) and reveal little about the model | Explainability |
| **In our own pipeline** | | | |
| 10. Averaged weights with stale BatchNorm statistics | Copy the BatchNorm statistics into the averaged weights, and test both copies of a checkpoint | With stale statistics, the Dice of the same weights was 0.00 to 0.88 instead of 0.90 to 0.95 | Model selection |

## Results of the paper

The models were trained on the earlier split, which was made before the audit. The paper therefore scores them
on clean test views: segmentation on the in-split test images without a duplicate in training, and landmarks and the AoP on
the 501 held-out IUGC 2025 test images, which are all in the test part of the de-duplicated split.

### The networks in the audit (Table V)

DescentNet against 24 re-implemented methods. Dice on the in-split test images without a duplicate in training (JNU-IFM 218, PSFHS 104), and on all 40 MF-Video test images, as only 12 have no duplicate. Outline HD95 on all 763 in-split images. Landmark error, share of landmarks within 4 px and AoP error on the 501 held-out images, the AoP for the four models with final checkpoints. No best score is marked, because the table shows how close the networks lie and ranks none of them.

| Method | Dice JNU-IFM | Dice PSFHS | Dice MF-Video | HD95 (px) | Error (px) | Within 4 px | AoP error (°) | Params (M) | GMACs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DescentNet (test network) | 0.9307 | 0.9627 | 0.9051 | 7.39 | 6.26 | 0.446 | 5.11 | 13.44 | 18.14 |
| *Segmentation* | | | | | | | | | |
| U-Net | 0.9294 | 0.9559 | 0.8985 | 7.12 | - | - | - | 31.04 | 48.16 |
| Attention U-Net | 0.9278 | 0.9556 | 0.9021 | 7.29 | - | - | - | 31.39 | 49.26 |
| SegFormer-B0 | 0.9283 | 0.9538 | 0.9010 | 7.37 | - | - | - | 3.72 | 1.82 |
| nnU-Net-style U-Net | 0.9320 | 0.9592 | 0.9053 | 6.97 | - | - | - | 11.20 | 13.13 |
| TransUNet-style | 0.9314 | 0.9607 | 0.9026 | 7.04 | - | - | - | 47.09 | 35.14 |
| Swin-Unet-style | 0.9244 | 0.9554 | 0.8961 | 7.38 | - | - | - | 48.83 | 13.31 |
| Swin UNETR-style | 0.9306 | 0.9553 | 0.8986 | 7.14 | - | - | - | 7.96 | 5.36 |
| UCTransNet-style | 0.9287 | 0.9584 | 0.8969 | 7.29 | - | - | - | 34.69 | 57.33 |
| VM-UNet-style | 0.9299 | 0.9577 | 0.9034 | 6.78 | - | - | - | 13.35 | 4.82 |
| H-vmunet-style | 0.9328 | 0.9587 | 0.9018 | 7.06 | - | - | - | 4.58 | 4.32 |
| MC-SSM-style | 0.8630 | 0.9150 | 0.8631 | 14.19 | - | - | - | 3.43 | 3.59 |
| SegFormer-B2 + boundary | 0.9297 | 0.9530 | 0.9036 | 7.20 | - | - | - | 24.83 | 6.16 |
| *Segmentation and landmarks* | | | | | | | | | |
| DANN | 0.9278 | 0.9555 | 0.9043 | 7.18 | 6.71 | 0.346 | - | 47.91 | 25.79 |
| DTNet-style | 0.9239 | 0.9459 | 0.9023 | 9.07 | 6.61 | 0.399 | 4.97 | 26.51 | 98.70 |
| SkullEngine-style | 0.9246 | 0.9455 | 0.9100 | 8.00 | 7.93 | 0.244 | - | 15.18 | 30.91 |
| Hard-sharing multi-task | 0.9276 | 0.9563 | 0.9012 | 7.14 | 7.74 | 0.261 | - | 66.14 | 101.78 |
| Swin multi-task | 0.9251 | 0.9384 | 0.8962 | 8.29 | 8.60 | 0.220 | - | 10.04 | 6.26 |
| *Landmarks* | | | | | | | | | |
| HRNet-style | - | - | - | - | 7.70 | 0.293 | - | 12.12 | 5.70 |
| SimCC-style | - | - | - | - | 7.88 | 0.260 | - | 38.28 | 1.07 |
| TokenPose-style | - | - | - | - | 8.12 | 0.226 | - | 8.05 | 1.09 |
| ViTPose-style | - | - | - | - | 13.63 | 0.089 | - | 3.26 | 0.82 |
| PHD-Net-style | - | - | - | - | 6.64 | 0.389 | 5.45 | 18.50 | 10.45 |
| Separable U-Net + prior | - | - | - | - | 12.15 | 0.147 | - | 1.18 | 1.53 |
| U-Net heatmap regression | - | - | - | - | 7.93 | 0.279 | - | 31.01 | 37.61 |

### Ablations (Table VII)

All 21 ablations. Each row removes the listed part(s) and retrains in the same way. Dice on the 334 in-split images without a duplicate in training and its difference from the full model, outline HD95 on all 763 in-split images, the change in held-out landmark error (501 images) with 95% bootstrap interval and Holm-corrected Wilcoxon p, and parameters. The full DescentNet has Dice 0.9399, HD95 7.39 px, held-out error 6.26 px, 13.44 M parameters. A positive Δpx means the ablation is worse. All ten architecture ablations are equivalent to DescentNet on held-out landmarks within ±0.5 px (the supplement).

| Tag | Removed | Dice | ΔDice | HD95 | Δpx held out [95% CI] | Holm p | Params (M) |
|---|---|---:|---:|---:|---:|---:|---:|
| *Architecture* | | | | | | | |
| A1 | CDFR and its domain loss | 0.9374 | -0.0025 | 7.04 | +0.06 [-0.11, +0.23] | 1.00 | 13.33 |
| A2 | DPAF and decoder Mamba (plain concatenation) | 0.9412 | +0.0013 | 6.97 | -0.08 [-0.29, +0.10] | 1.00 | 12.01 |
| A3 | four-direction scans (one direction everywhere) | 0.9420 | +0.0021 | 6.70 | +0.04 [-0.10, +0.19] | 1.00 | 12.99 |
| A3b | two-stage scan design (four directions in every stage) | 0.9409 | +0.0010 | 7.60 | -0.10 [-0.29, +0.09] | 1.00 | 16.78 |
| A4 | all Mamba blocks, D-RAS, CDFR and DPAF (fully convolutional) | 0.9358 | -0.0041 | 6.90 | -0.02 [-0.21, +0.15] | 0.94 | 13.12 |
| A5 | squeeze-and-excitation | 0.9392 | -0.0007 | 7.55 | +0.16 [-0.04, +0.38] | 1.00 | 13.30 |
| A6 | auxiliary deep-supervision heads | 0.9396 | -0.0003 | 7.27 | +0.02 [-0.16, +0.21] | 1.00 | 13.44 |
| A7 | separate landmark decoder (one shared decoder) | 0.9403 | +0.0004 | 7.14 | -0.21 [-0.45, +0.04] | 1.00 | 13.51 |
| A8 | D-RAS | 0.9386 | -0.0013 | 6.98 | -0.01 [-0.21, +0.16] | 1.00 | 13.30 |
| A8b | dynamic D-RAS (static spacing-only modulation) | 0.9405 | +0.0006 | 7.35 | -0.07 [-0.28, +0.14] | 1.00 | 13.35 |
| *Losses* | | | | | | | |
| B1 | Wing loss | 0.9399 | 0.0000 | 6.91 | +3.32 [+2.96, +3.68] | <0.001 | 13.44 |
| B2 | focal and boundary terms (Dice only) | 0.9381 | -0.0018 | 8.24 | +0.07 [-0.11, +0.24] | 1.00 | 13.44 |
| B3 | domain-classification loss | 0.9383 | -0.0016 | 7.16 | +0.17 [+0.01, +0.33] | 0.26 | 13.44 |
| B4 | auxiliary loss | 0.9411 | +0.0012 | 7.31 | +0.07 [-0.12, +0.27] | 0.26 | 13.44 |
| *Training* | | | | | | | |
| C1 | weight averaging (EMA) | 0.9369 | -0.0030 | 7.53 | -0.03 [-0.21, +0.15] | 1.00 | 13.44 |
| C2 | flip TTA in validation during training | 0.9395 | -0.0004 | 7.94 | +0.05 [-0.12, +0.21] | 1.00 | 13.44 |
| C3 | landmark-weight ramp | 0.9409 | +0.0010 | 7.49 | +0.16 [-0.06, +0.38] | 1.00 | 13.44 |
| C4 | augmentation | 0.8978 | -0.0421 | 22.14 | +0.70 [+0.44, +0.96] | <0.001 | 13.44 |
| *Training data* | | | | | | | |
| D1 | IUGC and MF-Video training data | 0.9340 | -0.0059 | 10.11 | +72.63 [+71.89, +73.37] | <0.001 | 13.44 |
| D2 | IUGC training data | 0.9363 | -0.0036 | 8.31 | +0.83 [+0.61, +1.05] | <0.001 | 13.44 |
| D3 | MF-Video training data | 0.9329 | -0.0070 | 10.58 | +0.04 [-0.18, +0.25] | 1.00 | 13.44 |

### Every model (supplement)

Every model. Dice and HD95 on the 763 in-split images with masks, HD95 from all mask pixels (the earlier code) and from outlines, each with its rank among 39 models (1 = best), and landmark error on the 37 in-split IUGC 2025 images and on the 501 held-out images. Pixels of the 256×256 grid. A dash means not applicable.

| Model | Group | Dice | HD95 all pixels px | HD95 all pixels rank | HD95 outline px | HD95 outline rank | Landmark error (px) in-split | Landmark error (px) held out |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DescentNet | Testbed | 0.9594 | 1.65 | 15 | 7.39 | 25 | 3.34 | 6.26 |
| U-Net | Segmentation | 0.9574 | 1.88 | 28 | 7.12 | 11 | - | - |
| Attention U-Net | Segmentation | 0.9567 | 2.17 | 35 | 7.29 | 19 | - | - |
| nnU-Net-style U-Net | Segmentation | 0.9586 | 1.72 | 18 | 6.97 | 6 | - | - |
| TransUNet-style | Segmentation | 0.9587 | 1.56 | 9 | 7.04 | 9 | - | - |
| Swin-Unet-style | Segmentation | 0.9541 | 1.40 | 2 | 7.38 | 24 | - | - |
| Swin UNETR-style | Segmentation | 0.9567 | 1.35 | 1 | 7.14 | 13 | - | - |
| SegFormer-B0 | Segmentation | 0.9527 | 1.46 | 4 | 7.37 | 23 | - | - |
| UCTransNet-style | Segmentation | 0.9578 | 1.94 | 30 | 7.29 | 20 | - | - |
| VM-UNet-style | Segmentation | 0.9579 | 1.70 | 17 | 6.78 | 2 | - | - |
| H-vmunet-style | Segmentation | 0.9586 | 1.42 | 3 | 7.06 | 10 | - | - |
| MC-SSM-style | Segmentation | 0.9092 | 4.66 | 38 | 14.19 | 38 | - | - |
| SegFormer-B2 + boundary | Segmentation | 0.9554 | 1.50 | 6 | 7.20 | 17 | - | - |
| DANN | Joint | 0.9582 | 1.97 | 32 | 7.18 | 16 | 3.70 | 6.71 |
| DTNet-style | Joint | 0.9487 | 1.82 | 24 | 9.07 | 35 | 4.38 | 6.61 |
| SkullEngine-style | Joint | 0.9503 | 2.10 | 34 | 8.00 | 31 | 4.73 | 7.93 |
| Hard-sharing multi-task | Joint | 0.9575 | 1.98 | 33 | 7.14 | 12 | 4.45 | 7.74 |
| Swin multi-task | Joint | 0.9454 | 1.55 | 8 | 8.29 | 33 | 5.73 | 8.60 |
| HRNet-style | Landmark | - | - | - | - | - | 4.36 | 7.70 |
| SimCC-style | Landmark | - | - | - | - | - | 4.34 | 7.88 |
| TokenPose-style | Landmark | - | - | - | - | - | 4.34 | 8.12 |
| ViTPose-style | Landmark | - | - | - | - | - | 8.24 | 13.63 |
| PHD-Net-style | Landmark | - | - | - | - | - | 3.37 | 6.64 |
| Separable U-Net + prior | Landmark | - | - | - | - | - | 7.54 | 12.15 |
| U-Net heatmap regression | Landmark | - | - | - | - | - | 4.83 | 7.93 |
| A1 (no CDFR or its domain loss) | Ablation | 0.9596 | 1.94 | 31 | 7.04 | 8 | 3.15 | 6.32 |
| A2 (no DPAF or decoder Mamba) | Ablation | 0.9595 | 1.52 | 7 | 6.97 | 5 | 3.52 | 6.18 |
| A3 (one-direction scan everywhere) | Ablation | 0.9606 | 1.47 | 5 | 6.70 | 1 | 3.57 | 6.30 |
| A3b (four-direction scan everywhere) | Ablation | 0.9597 | 1.62 | 13 | 7.60 | 29 | 3.46 | 6.16 |
| A4 (no Mamba, D-RAS, CDFR or DPAF) | Ablation | 0.9583 | 1.84 | 25 | 6.90 | 3 | 2.97 | 6.24 |
| A5 (no squeeze-and-excitation) | Ablation | 0.9591 | 1.70 | 16 | 7.55 | 28 | 3.33 | 6.42 |
| A6 (no auxiliary heads) | Ablation | 0.9593 | 1.76 | 20 | 7.27 | 18 | 3.25 | 6.28 |
| A7 (one shared decoder) | Ablation | 0.9590 | 1.58 | 10 | 7.14 | 14 | 3.01 | 6.05 |
| A8 (no D-RAS) | Ablation | 0.9582 | 1.87 | 27 | 6.98 | 7 | 3.31 | 6.25 |
| A8b (static RAS, spacing only) | Ablation | 0.9594 | 1.63 | 14 | 7.35 | 22 | 3.04 | 6.19 |
| B1 (no Wing loss) | Ablation | 0.9577 | 1.81 | 22 | 6.91 | 4 | 6.79 | 9.58 |
| B2 (Dice-only mask loss) | Ablation | 0.9582 | 1.85 | 26 | 8.24 | 32 | 3.33 | 6.33 |
| B3 (no domain-classification loss) | Ablation | 0.9586 | 1.78 | 21 | 7.16 | 15 | 3.19 | 6.43 |
| B4 (no auxiliary mask loss) | Ablation | 0.9601 | 1.58 | 11 | 7.31 | 21 | 3.46 | 6.33 |
| C1 (no weight averaging (EMA)) | Ablation | 0.9585 | 1.82 | 23 | 7.53 | 27 | 3.27 | 6.23 |
| C2 (flip TTA in validation during training) | Ablation | 0.9591 | 1.59 | 12 | 7.94 | 30 | 3.31 | 6.31 |
| C3 (no landmark-weight ramp) | Ablation | 0.9598 | 1.73 | 19 | 7.49 | 26 | 3.43 | 6.42 |
| C4 (no augmentation) | Ablation | 0.9043 | 10.27 | 39 | 22.14 | 39 | 2.56 | 6.96 |
| D1 (train on PSFHS and JNU-IFM only) | Ablation | 0.9376 | 2.35 | 36 | 10.11 | 36 | 75.65 | 78.89 |
| D2 (train without IUGC) | Ablation | 0.9553 | 1.92 | 29 | 8.31 | 34 | 4.55 | 7.09 |
| D3 (train without MF-Video) | Ablation | 0.9363 | 2.48 | 37 | 10.58 | 37 | 5.59 | 6.30 |

### Cost (supplement)

Cost of all models, measured as in Table V of the main paper (CPU latency as the median of 10 batch-1 passes after 2 warm-up passes, 2-vCPU Xeon at 2.3 GHz, plain PyTorch Mamba scan). Ablations B1 to D3 change only the loss, the training or the data, so they share the architecture and cost of DescentNet and are not listed. Timing the same architecture 12 times gave 5808 to 6609 ms, so CPU latencies differ by chance by up to 14%.

| Model | Params (M) | GMACs | CPU ms |
|---|---:|---:|---:|
| DescentNet (test network) | 13.44 | 18.14 | 6609 |
| A1 | 13.33 | 18.14 | 6433 |
| A2 | 12.01 | 16.69 | 4289 |
| A3 | 12.99 | 15.69 | 3515 |
| A3b | 16.78 | 19.83 | 7481 |
| A4 | 13.12 | 16.52 | 240 |
| A5 | 13.30 | 18.14 | 6602 |
| A6 | 13.44 | 18.14 | 6002 |
| A7 | 13.51 | 18.10 | 6885 |
| A8 | 13.30 | 18.14 | 7128 |
| A8b | 13.35 | 18.14 | 5899 |
| U-Net | 31.04 | 48.16 | 406 |
| Attention U-Net | 31.39 | 49.26 | 462 |
| nnU-Net-style U-Net | 11.20 | 13.13 | 172 |
| TransUNet-style | 47.09 | 35.14 | 482 |
| Swin-Unet-style | 48.83 | 13.31 | 327 |
| Swin UNETR-style | 7.96 | 5.36 | 115 |
| SegFormer-B0 | 3.72 | 1.82 | 70 |
| UCTransNet-style | 34.69 | 57.33 | 1844 |
| VM-UNet-style | 13.35 | 4.82 | 3303 |
| H-vmunet-style | 4.58 | 4.32 | 2486 |
| MC-SSM-style | 3.43 | 3.59 | 1241 |
| SegFormer-B2 + boundary | 24.83 | 6.16 | 175 |
| DANN | 47.91 | 25.79 | 297 |
| DTNet-style | 26.51 | 98.70 | 2043 |
| SkullEngine-style | 15.18 | 30.91 | 364 |
| Hard-sharing multi-task | 66.14 | 101.78 | 1138 |
| Swin multi-task | 10.04 | 6.26 | 144 |
| HRNet-style | 12.12 | 5.70 | 121 |
| SimCC-style | 38.28 | 1.07 | 27 |
| TokenPose-style | 8.05 | 1.09 | 24 |
| ViTPose-style | 3.26 | 0.82 | 15 |
| PHD-Net-style | 18.50 | 10.45 | 154 |
| Separable U-Net + prior | 1.18 | 1.53 | 123 |
| U-Net heatmap regression | 31.01 | 37.61 | 576 |

## Per-image results

| What | File |
|---|---|
| every model on every in-split test image | [`release/runs/eval/per_image.csv`](../release/runs/eval/per_image.csv) |
| every landmark model on the 501 held-out images | [`release/runs/eval_iugc_test/per_image.csv`](../release/runs/eval_iugc_test/per_image.csv) |
| AoP of the landmark models | [`release/audit_out/step5/aop/`](../release/audit_out/step5/aop) |
| outline HD95 per model and release | [`release/tables_out/`](../release/tables_out) |
| duplicates of every test image | [`release/overlap/twins_exact.csv`](../release/overlap/twins_exact.csv) |

[`release/README.md`](../release/README.md) describes every file and column.
