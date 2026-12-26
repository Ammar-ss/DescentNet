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
4. Report distances in pixels and give the image size they refer to. No release gives a pixel size that is valid for all of its images.
5. Go through the ten checks below.

[`scripts/score_benchmark.py`](../scripts/score_benchmark.py) scores a CSV of predicted points and a folder of
predicted masks on the test split, with the metrics of the paper and the ground truth read from your copies of the
releases. Any model of this repository trains on the split with `split: benchmark`, or `DN_SPLIT=benchmark`.

### Ten checks for studies on these datasets

Table VIII of the paper. The checks are grouped by the origin of the problem, which is the datasets, a choice that every evaluation has to make, or our own code. Each row gives a problem that we found with its finding or section in the paper, the recommended check, its effect on the results in this study, and the matching item of the CLAIM 2024 checklist. MR marks items that Metrics Reloaded also covers.

| # | Problem | Recommended check | Effect in this audit | CLAIM item |
|---:|---|---|---|---|
| | **In the datasets** | | | |
| 1 | Copies of test images in training (1, 2) | Search all releases for near-copies of each test image, also when a whole release is left out, keep each patient in one part where the release identifies them, and report a separate test set first | 53.1% of the test images had a near-identical copy in training, and Dice on them was 0.034 higher. Trained on the de-duplicated split, networks scored 0.016 to 0.025 lower Dice (33 recordings) and 1.27 to 2.46 px higher landmark error (501 images) on the same images | Data partitions (19, 20) |
| 2 | Landmarks stored in different orders (3) | Check how each file is read against the dataset's own AoP values | For models not told the dataset, landmark error fell from 30.6 to 5.7 px once the files were read in one order | Reference standard (14) |
| 3 | No real pixel size (4) | Report pixels and degrees, and vary any pixel-size input to examine how the model uses it | Giving DescentNet a different pixel size for the same images changed Dice by 0.0085, which no real calibration can explain | Preprocessing (9, MR) |
| | **In choices that the evaluation leaves open** | | | |
| 4 | One Dice for head and symphysis together (5) | Report the Dice of a mask that holds only the head, and count missed symphyses | A head-only mask already scores 0.949. DescentNet missed the symphysis 39 times and A4 13 times, with the same Dice. One video held 29 of the 39 | Metrics (28, MR) |
| 5 | Hausdorff code (6) | Compute HD95 on the outlines of the masks and name the code used | The common all-pixel code gave values 2.2 to 5.4 times too small and changed the ranking (Spearman 0.34) | Metrics, code (28, 43, MR) |
| 6 | Domain label given at test time (Section VI-E) | Score the model with the true label, no label, its own prediction and a wrong label | Dice changed by at most 0.0005, and DescentNet can be scored without the label | Model (22) |
| 7 | AoP judged by its mean error (7) | Report the bias, limits of agreement, slope, ICC and agreement at 120° | All 27 training runs underestimated wide angles, by 4.2 to 11.2° in the widest third, which the mean error hides | Statistics (29, MR) |
| 8 | Unreported heatmap reading (8) | State how points are read from the heatmaps, keep the reading used in training, flag wide heatmaps, and compare the head point with the outline of the predicted head | Reading the same heatmaps from their peak more than doubled the AoP error of two of the four networks. The 5% of images with the widest heatmaps held 41% of the errors above 20° | Failure analysis (39) |
| 9 | Unchecked explanation maps (Section S4.G) | Check that maps change when the weights are randomised, and run deletion, pointing and overlay checks | Integrated Gradients maps barely changed with random weights (ρ = 0.92) and reveal little about the model | Explainability (31) |
| | **In our own pipeline** | | | |
| 10 | Averaged weights with stale BatchNorm statistics (Section VI-D) | Copy the BatchNorm statistics into the averaged weights, and test both copies of a checkpoint | With stale statistics, the Dice of the same weights was 0.00 to 0.88 instead of 0.90 to 0.95 | Model selection (26) |

## Results of the paper

The models were trained on the earlier split, which was made before the audit. The paper therefore scores them
on clean test views: segmentation on the in-split test images without a duplicate in training, and landmarks and the AoP on
the 501 held-out IUGC 2025 test images, which are all in the test part of the de-duplicated split.

### The networks in the audit (Table V)

DescentNet, its plain version A4 and the 24 re-implemented methods, as mean ± SD over the test images. The numbers of images are in brackets. Dice on the in-split test images without a duplicate in training (JNU-IFM, PSFHS), and on all 40 MF-Video test images, as only 12 have no duplicate. Outline HD95 on all 763 in-split masks. Missed symphyses (less than half covered, among the 659 images that contain one) were counted for DescentNet and A4 only. Landmark error, share of landmarks within 4 px and AoP error on the 501 held-out images, the AoP for the four models with final checkpoints. No best score is marked, because the table shows how close the networks lie and ranks none of them.

| Method | Dice JNU-IFM (218) | Dice PSFHS (104) | Dice MF-Video (40) | HD95 px (763) | Missed (659) | Error px (501) | Within 4 px | AoP error ° (501) | Params (M) | GMACs | CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DescentNet (test network) | 0.9307 ± 0.0429 | 0.9627 ± 0.0306 | 0.9051 ± 0.0347 | 7.39 ± 11.21 | 39 | 6.26 ± 3.77 | 0.446 | 5.11 ± 6.39 | 13.44 | 18.14 | 6,609 |
| A4 (plain convolutional) | 0.9265 ± 0.0466 | 0.9582 ± 0.0469 | 0.9032 ± 0.0343 | 6.90 ± 10.65 | 13 | 6.24 ± 3.17 | 0.426 | 4.79 ± 5.08 | 13.12 | 16.52 | 240 |
| *Segmentation* | | | | | | | | | | | |
| U-Net | 0.9294 ± 0.0414 | 0.9559 ± 0.0651 | 0.8985 ± 0.0340 | 7.12 ± 10.88 | - | - | - | - | 31.04 | 48.16 | 406 |
| Attention U-Net | 0.9278 ± 0.0406 | 0.9556 ± 0.0684 | 0.9021 ± 0.0302 | 7.29 ± 11.07 | - | - | - | - | 31.39 | 49.26 | 462 |
| SegFormer-B0 | 0.9283 ± 0.0434 | 0.9538 ± 0.0553 | 0.9010 ± 0.0309 | 7.37 ± 10.46 | - | - | - | - | 3.72 | 1.82 | 70 |
| nnU-Net-style U-Net | 0.9320 ± 0.0402 | 0.9592 ± 0.0426 | 0.9053 ± 0.0295 | 6.97 ± 10.59 | - | - | - | - | 11.20 | 13.13 | 172 |
| TransUNet-style | 0.9314 ± 0.0412 | 0.9607 ± 0.0405 | 0.9026 ± 0.0284 | 7.04 ± 10.73 | - | - | - | - | 47.09 | 35.14 | 482 |
| Swin-Unet-style | 0.9244 ± 0.0432 | 0.9554 ± 0.0289 | 0.8961 ± 0.0379 | 7.38 ± 10.53 | - | - | - | - | 48.83 | 13.31 | 327 |
| Swin UNETR-style | 0.9306 ± 0.0386 | 0.9553 ± 0.0379 | 0.8986 ± 0.0349 | 7.14 ± 10.28 | - | - | - | - | 7.96 | 5.36 | 115 |
| UCTransNet-style | 0.9287 ± 0.0419 | 0.9584 ± 0.0601 | 0.8969 ± 0.0361 | 7.29 ± 11.18 | - | - | - | - | 34.69 | 57.33 | 1,844 |
| VM-UNet-style | 0.9299 ± 0.0389 | 0.9577 ± 0.0357 | 0.9034 ± 0.0320 | 6.78 ± 10.33 | - | - | - | - | 13.35 | 4.82 | 3,303 |
| H-vmunet-style | 0.9328 ± 0.0368 | 0.9587 ± 0.0411 | 0.9018 ± 0.0332 | 7.06 ± 10.42 | - | - | - | - | 4.58 | 4.32 | 2,486 |
| MC-SSM-style | 0.8630 ± 0.0870 | 0.9150 ± 0.0504 | 0.8631 ± 0.0608 | 14.19 ± 16.57 | - | - | - | - | 3.43 | 3.59 | 1,241 |
| SegFormer-B2 + boundary | 0.9297 ± 0.0399 | 0.9530 ± 0.0827 | 0.9036 ± 0.0323 | 7.20 ± 10.71 | - | - | - | - | 24.83 | 6.16 | 175 |
| *Segmentation and landmarks* | | | | | | | | | | | |
| DANN | 0.9278 ± 0.0437 | 0.9555 ± 0.0652 | 0.9043 ± 0.0314 | 7.18 ± 11.12 | - | 6.71 ± 3.29 | 0.346 | - | 47.91 | 25.79 | 297 |
| DTNet-style | 0.9239 ± 0.0398 | 0.9459 ± 0.0472 | 0.9023 ± 0.0276 | 9.07 ± 11.63 | - | 6.61 ± 3.20 | 0.399 | 4.97 ± 4.57 | 26.51 | 98.70 | 2,043 |
| SkullEngine-style | 0.9246 ± 0.0421 | 0.9455 ± 0.0717 | 0.9100 ± 0.0308 | 8.00 ± 10.93 | - | 7.93 ± 4.05 | 0.244 | - | 15.18 | 30.91 | 364 |
| Hard-sharing multi-task | 0.9276 ± 0.0416 | 0.9563 ± 0.0604 | 0.9012 ± 0.0309 | 7.14 ± 10.91 | - | 7.74 ± 4.08 | 0.261 | - | 66.14 | 101.78 | 1,138 |
| Swin multi-task | 0.9251 ± 0.0394 | 0.9384 ± 0.0441 | 0.8962 ± 0.0327 | 8.29 ± 9.83 | - | 8.60 ± 4.51 | 0.220 | - | 10.04 | 6.26 | 144 |
| *Landmarks* | | | | | | | | | | | |
| HRNet-style | - | - | - | - | - | 7.70 ± 4.78 | 0.293 | - | 12.12 | 5.70 | 121 |
| SimCC-style | - | - | - | - | - | 7.88 ± 4.07 | 0.260 | - | 38.28 | 1.07 | 27 |
| TokenPose-style | - | - | - | - | - | 8.12 ± 3.69 | 0.226 | - | 8.05 | 1.09 | 24 |
| ViTPose-style | - | - | - | - | - | 13.63 ± 7.72 | 0.089 | - | 3.26 | 0.82 | 15 |
| PHD-Net-style | - | - | - | - | - | 6.64 ± 3.88 | 0.389 | 5.45 ± 5.37 | 18.50 | 10.45 | 154 |
| Separable U-Net + prior | - | - | - | - | - | 12.15 ± 6.53 | 0.147 | - | 1.18 | 1.53 | 123 |
| U-Net heatmap regression | - | - | - | - | - | 7.93 ± 4.63 | 0.279 | - | 31.01 | 37.61 | 576 |

### Ablations (Tables VII and S15)

All 21 ablations. Each row removes the listed parts and retrains in the same way. C2 removes nothing and is a repeat run with the same seed. Dice on the 334 in-split images without a duplicate in training and its difference from the full model, outline HD95 on all 763 in-split masks, held-out landmark error (501 images) and its change with the 95% bootstrap interval and the Holm-corrected Wilcoxon p, and parameters. A positive Δpx means that the network performed worse without the part. All ten architecture ablations are equivalent to DescentNet on held-out landmarks within ±0.5 px (Table S16).

| Tag | Removed | Dice (334) | ΔDice | HD95 (px) | Held-out px | Δpx [95% CI] | Holm p | Params (M) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
|  | nothing (DescentNet) | 0.9399 ± 0.0423 | - | 7.39 ± 11.21 | 6.26 ± 3.77 | - | - | 13.44 |
| *Architecture* | | | | | | | | |
| A1 | CDFR and its domain loss | 0.9374 ± 0.0456 | -0.0025 | 7.04 ± 11.10 | 6.32 ± 3.87 | +0.06 [-0.11, +0.23] | 1.00 | 13.33 |
| A2 | DPAF and Mamba in the mask decoder (plain concatenation) | 0.9412 ± 0.0421 | +0.0013 | 6.97 ± 10.57 | 6.18 ± 3.31 | -0.08 [-0.28, +0.10] | 1.00 | 12.01 |
| A3 | four-direction scans (one direction everywhere) | 0.9420 ± 0.0407 | +0.0021 | 6.70 ± 10.33 | 6.30 ± 3.75 | +0.04 [-0.10, +0.19] | 1.00 | 12.99 |
| A3b | two-stage scan design (four directions in every stage) | 0.9409 ± 0.0414 | +0.0010 | 7.60 ± 11.59 | 6.16 ± 3.35 | -0.10 [-0.29, +0.09] | 1.00 | 16.78 |
| A4 | all Mamba blocks, D-RAS, CDFR and DPAF (fully convolutional) | 0.9358 ± 0.0487 | -0.0041 | 6.90 ± 10.65 | 6.24 ± 3.17 | -0.02 [-0.21, +0.15] | 0.94 | 13.12 |
| A5 | squeeze-and-excitation in the encoder, dynamic D-RAS (static kept) | 0.9392 ± 0.0450 | -0.0007 | 7.55 ± 11.40 | 6.42 ± 3.87 | +0.16 [-0.05, +0.38] | 1.00 | 13.30 |
| A6 | auxiliary deep-supervision heads | 0.9396 ± 0.0452 | -0.0003 | 7.27 ± 11.17 | 6.28 ± 3.77 | +0.02 [-0.16, +0.20] | 1.00 | 13.44 |
| A7 | separate landmark decoder (one shared decoder) | 0.9403 ± 0.0404 | +0.0004 | 7.14 ± 10.56 | 6.05 ± 3.71 | -0.21 [-0.45, +0.05] | 1.00 | 13.51 |
| A8 | D-RAS | 0.9386 ± 0.0441 | -0.0013 | 6.98 ± 10.39 | 6.25 ± 3.44 | -0.01 [-0.20, +0.16] | 1.00 | 13.30 |
| A8b | dynamic D-RAS (static spacing-only modulation) | 0.9405 ± 0.0454 | +0.0006 | 7.35 ± 11.37 | 6.19 ± 3.39 | -0.07 [-0.28, +0.14] | 1.00 | 13.35 |
| *Losses* | | | | | | | | |
| B1 | Wing loss | 0.9399 ± 0.0424 | 0.0000 | 6.91 ± 10.40 | 9.58 ± 5.10 | +3.32 [+2.97, +3.69] | <0.001 | 13.44 |
| B2 | focal and boundary terms (Dice only) | 0.9381 ± 0.0437 | -0.0018 | 8.24 ± 12.31 | 6.33 ± 3.66 | +0.07 [-0.10, +0.24] | 1.00 | 13.44 |
| B3 | domain-classification loss | 0.9383 ± 0.0434 | -0.0016 | 7.16 ± 10.77 | 6.43 ± 3.91 | +0.17 [+0.01, +0.34] | 0.26 | 13.44 |
| B4 | auxiliary loss | 0.9411 ± 0.0404 | +0.0012 | 7.31 ± 11.12 | 6.33 ± 3.71 | +0.07 [-0.12, +0.25] | 0.26 | 13.44 |
| *Training* | | | | | | | | |
| C1 | weight averaging (EMA) | 0.9369 ± 0.0482 | -0.0030 | 7.53 ± 11.40 | 6.23 ± 3.45 | -0.03 [-0.21, +0.15] | 1.00 | 13.44 |
| C2 | nothing (repeat run with the same seed) | 0.9395 ± 0.0434 | -0.0004 | 7.94 ± 11.99 | 6.31 ± 3.63 | +0.05 [-0.11, +0.22] | 1.00 | 13.44 |
| C3 | landmark-weight ramp | 0.9409 ± 0.0427 | +0.0010 | 7.49 ± 11.38 | 6.42 ± 4.02 | +0.16 [-0.06, +0.38] | 1.00 | 13.44 |
| C4 | augmentation | 0.8978 ± 0.0823 | -0.0421 | 22.14 ± 26.02 | 6.96 ± 3.32 | +0.70 [+0.45, +0.96] | <0.001 | 13.44 |
| *Training data* | | | | | | | | |
| D1 | IUGC and MF-Video training data | 0.9340 ± 0.0447 | -0.0059 | 10.11 ± 11.48 | 78.89 ± 7.22 | +72.63 [+71.90, +73.38] | <0.001 | 13.44 |
| D2 | IUGC training data | 0.9363 ± 0.0462 | -0.0036 | 8.31 ± 11.95 | 7.09 ± 3.89 | +0.83 [+0.61, +1.05] | <0.001 | 13.44 |
| D3 | MF-Video training data | 0.9329 ± 0.0448 | -0.0070 | 10.58 ± 11.61 | 6.30 ± 3.68 | +0.04 [-0.18, +0.25] | 1.00 | 13.44 |

### Every model (Table S14)

Every model. Dice on the 763 in-split images with masks and on the 334 of them without a duplicate in training. HD95 from all mask pixels (the earlier code) and from outlines, each with its rank among the 39 mask models (1 = best). Landmark error on the 37 in-split IUGC 2025 images and on the 501 held-out images. Mean ± SD in pixels of the 256 x 256 grid. A dash means not applicable.

| Model | Group | Dice, all (763) | Dice, clean (334) | HD95 all pixels | Rank | HD95 outline | Rank | Error px, in-split (37) | Error px, held out (501) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DescentNet | Test network | 0.9594 ± 0.0386 | 0.9399 ± 0.0423 | 1.65 ± 4.69 | 15 | 7.39 ± 11.21 | 25 | 3.34 ± 3.16 | 6.26 ± 3.77 |
| U-Net | Segmentation | 0.9574 ± 0.0438 | 0.9369 ± 0.0513 | 1.88 ± 5.58 | 28 | 7.12 ± 10.88 | 11 | - | - |
| Attention U-Net | Segmentation | 0.9567 ± 0.0438 | 0.9360 ± 0.0521 | 2.17 ± 6.12 | 35 | 7.29 ± 11.07 | 19 | - | - |
| nnU-Net-style U-Net | Segmentation | 0.9586 ± 0.0378 | 0.9399 ± 0.0425 | 1.72 ± 5.00 | 18 | 6.97 ± 10.59 | 6 | - | - |
| TransUNet-style | Segmentation | 0.9587 ± 0.0380 | 0.9397 ± 0.0430 | 1.56 ± 4.68 | 9 | 7.04 ± 10.73 | 9 | - | - |
| Swin-Unet-style | Segmentation | 0.9541 ± 0.0391 | 0.9334 ± 0.0415 | 1.40 ± 3.59 | 2 | 7.38 ± 10.53 | 24 | - | - |
| Swin UNETR-style | Segmentation | 0.9567 ± 0.0372 | 0.9376 ± 0.0399 | 1.35 ± 3.96 | 1 | 7.14 ± 10.28 | 13 | - | - |
| SegFormer-B0 | Segmentation | 0.9527 ± 0.0398 | 0.9357 ± 0.0485 | 1.46 ± 4.65 | 4 | 7.37 ± 10.46 | 23 | - | - |
| UCTransNet-style | Segmentation | 0.9578 ± 0.0432 | 0.9373 ± 0.0500 | 1.94 ± 5.46 | 30 | 7.29 ± 11.18 | 20 | - | - |
| VM-UNet-style | Segmentation | 0.9579 ± 0.0377 | 0.9381 ± 0.0397 | 1.70 ± 4.91 | 17 | 6.78 ± 10.33 | 2 | - | - |
| H-vmunet-style | Segmentation | 0.9586 ± 0.0372 | 0.9403 ± 0.0398 | 1.42 ± 4.30 | 3 | 7.06 ± 10.42 | 10 | - | - |
| MC-SSM-style | Segmentation | 0.9092 ± 0.0650 | 0.8794 ± 0.0804 | 4.66 ± 9.22 | 38 | 14.19 ± 16.57 | 38 | - | - |
| SegFormer-B2 + boundary | Segmentation | 0.9554 ± 0.0460 | 0.9365 ± 0.0575 | 1.50 ± 4.83 | 6 | 7.20 ± 10.71 | 17 | - | - |
| DANN | Joint | 0.9582 ± 0.0455 | 0.9360 ± 0.0525 | 1.97 ± 5.51 | 32 | 7.18 ± 11.12 | 16 | 3.70 ± 2.85 | 6.71 ± 3.29 |
| DTNet-style | Joint | 0.9487 ± 0.0375 | 0.9302 ± 0.0431 | 1.82 ± 4.84 | 24 | 9.07 ± 11.63 | 35 | 4.38 ± 3.26 | 6.61 ± 3.20 |
| SkullEngine-style | Joint | 0.9503 ± 0.0429 | 0.9309 ± 0.0534 | 2.10 ± 5.85 | 34 | 8.00 ± 10.93 | 31 | 4.73 ± 3.78 | 7.93 ± 4.05 |
| Hard-sharing multi-task | Joint | 0.9575 ± 0.0432 | 0.9358 ± 0.0498 | 1.98 ± 5.75 | 33 | 7.14 ± 10.91 | 12 | 4.45 ± 3.81 | 7.74 ± 4.08 |
| Swin multi-task | Joint | 0.9454 ± 0.0365 | 0.9285 ± 0.0411 | 1.55 ± 3.88 | 8 | 8.29 ± 9.83 | 33 | 5.73 ± 4.43 | 8.60 ± 4.51 |
| HRNet-style | Landmark | - | - | - | - | - | - | 4.36 ± 3.92 | 7.70 ± 4.78 |
| SimCC-style | Landmark | - | - | - | - | - | - | 4.34 ± 4.35 | 7.88 ± 4.07 |
| TokenPose-style | Landmark | - | - | - | - | - | - | 4.34 ± 3.84 | 8.12 ± 3.69 |
| ViTPose-style | Landmark | - | - | - | - | - | - | 8.24 ± 6.14 | 13.63 ± 7.72 |
| PHD-Net-style | Landmark | - | - | - | - | - | - | 3.37 ± 3.09 | 6.64 ± 3.88 |
| Separable U-Net + prior | Landmark | - | - | - | - | - | - | 7.54 ± 4.80 | 12.15 ± 6.53 |
| U-Net heatmap regression | Landmark | - | - | - | - | - | - | 4.83 ± 3.84 | 7.93 ± 4.63 |
| A1 (no CDFR or its domain loss) | Ablation | 0.9596 ± 0.0419 | 0.9374 ± 0.0456 | 1.94 ± 5.42 | 31 | 7.04 ± 11.10 | 8 | 3.15 ± 2.85 | 6.32 ± 3.87 |
| A2 (no DPAF or mask-decoder Mamba) | Ablation | 0.9595 ± 0.0375 | 0.9412 ± 0.0421 | 1.52 ± 4.65 | 7 | 6.97 ± 10.57 | 5 | 3.52 ± 3.40 | 6.18 ± 3.31 |
| A3 (one-direction scan everywhere) | Ablation | 0.9606 ± 0.0376 | 0.9420 ± 0.0407 | 1.47 ± 4.52 | 5 | 6.70 ± 10.33 | 1 | 3.57 ± 3.42 | 6.30 ± 3.75 |
| A3b (four-direction scan everywhere) | Ablation | 0.9597 ± 0.0380 | 0.9409 ± 0.0414 | 1.62 ± 4.78 | 13 | 7.60 ± 11.59 | 29 | 3.46 ± 3.25 | 6.16 ± 3.35 |
| A4 (no Mamba, D-RAS, CDFR or DPAF) | Ablation | 0.9583 ± 0.0433 | 0.9358 ± 0.0487 | 1.84 ± 5.21 | 25 | 6.90 ± 10.65 | 3 | 2.97 ± 3.35 | 6.24 ± 3.17 |
| A5 (no squeeze-and-excitation, static D-RAS) | Ablation | 0.9591 ± 0.0404 | 0.9392 ± 0.0450 | 1.70 ± 4.78 | 16 | 7.55 ± 11.40 | 28 | 3.33 ± 2.97 | 6.42 ± 3.87 |
| A6 (no auxiliary heads) | Ablation | 0.9593 ± 0.0400 | 0.9396 ± 0.0452 | 1.76 ± 5.22 | 20 | 7.27 ± 11.17 | 18 | 3.25 ± 3.08 | 6.28 ± 3.77 |
| A7 (one shared decoder) | Ablation | 0.9590 ± 0.0360 | 0.9403 ± 0.0404 | 1.58 ± 4.81 | 10 | 7.14 ± 10.56 | 14 | 3.01 ± 3.33 | 6.05 ± 3.71 |
| A8 (no D-RAS) | Ablation | 0.9582 ± 0.0400 | 0.9386 ± 0.0441 | 1.87 ± 5.22 | 27 | 6.98 ± 10.39 | 7 | 3.31 ± 3.03 | 6.25 ± 3.44 |
| A8b (static RAS, spacing only) | Ablation | 0.9594 ± 0.0401 | 0.9405 ± 0.0454 | 1.63 ± 4.97 | 14 | 7.35 ± 11.37 | 22 | 3.04 ± 2.76 | 6.19 ± 3.39 |
| B1 (no Wing loss) | Ablation | 0.9577 ± 0.0369 | 0.9399 ± 0.0424 | 1.81 ± 5.41 | 22 | 6.91 ± 10.40 | 4 | 6.79 ± 3.56 | 9.58 ± 5.10 |
| B2 (Dice-only mask loss) | Ablation | 0.9582 ± 0.0388 | 0.9381 ± 0.0437 | 1.85 ± 5.13 | 26 | 8.24 ± 12.31 | 32 | 3.33 ± 3.29 | 6.33 ± 3.66 |
| B3 (no domain-classification loss) | Ablation | 0.9586 ± 0.0393 | 0.9383 ± 0.0434 | 1.78 ± 5.08 | 21 | 7.16 ± 10.77 | 15 | 3.19 ± 2.89 | 6.43 ± 3.91 |
| B4 (no auxiliary mask loss) | Ablation | 0.9601 ± 0.0372 | 0.9411 ± 0.0404 | 1.58 ± 4.73 | 11 | 7.31 ± 11.12 | 21 | 3.46 ± 3.13 | 6.33 ± 3.71 |
| C1 (no weight averaging (EMA)) | Ablation | 0.9585 ± 0.0419 | 0.9369 ± 0.0482 | 1.82 ± 5.12 | 23 | 7.53 ± 11.40 | 27 | 3.27 ± 3.19 | 6.23 ± 3.45 |
| C2 (repeat run of DescentNet) | Ablation | 0.9591 ± 0.0390 | 0.9395 ± 0.0434 | 1.59 ± 4.73 | 12 | 7.94 ± 11.99 | 30 | 3.31 ± 2.93 | 6.31 ± 3.63 |
| C3 (no landmark-weight ramp) | Ablation | 0.9598 ± 0.0385 | 0.9409 ± 0.0427 | 1.73 ± 5.13 | 19 | 7.49 ± 11.38 | 26 | 3.43 ± 3.35 | 6.42 ± 4.02 |
| C4 (no augmentation) | Ablation | 0.9043 ± 0.0816 | 0.8978 ± 0.0823 | 10.27 ± 19.57 | 39 | 22.14 ± 26.02 | 39 | 2.56 ± 3.88 | 6.96 ± 3.32 |
| D1 (train on PSFHS and JNU-IFM only) | Ablation | 0.9376 ± 0.0356 | 0.9340 ± 0.0447 | 2.35 ± 5.35 | 36 | 10.11 ± 11.48 | 36 | 75.65 ± 7.54 | 78.89 ± 7.22 |
| D2 (train without IUGC) | Ablation | 0.9553 ± 0.0395 | 0.9363 ± 0.0462 | 1.92 ± 5.36 | 29 | 8.31 ± 11.95 | 34 | 4.55 ± 2.95 | 7.09 ± 3.89 |
| D3 (train without MF-Video) | Ablation | 0.9363 ± 0.0366 | 0.9329 ± 0.0448 | 2.48 ± 5.34 | 37 | 10.58 ± 11.61 | 37 | 5.59 ± 3.02 | 6.30 ± 3.68 |

### Cost (Table S11)

Cost of all architectures. GMACs are counted with fvcore at 256 x 256 and leave out the selective scan inside each Mamba block. CPU time is the median of 10 batch-1 passes after 2 warm-up passes on a 2-vCPU Xeon at 2.3 GHz with the plain PyTorch Mamba scan. Ablations B1 to D3 change only the loss, the training or the data, so they share the architecture and cost of DescentNet and are not listed. Timing the same architecture 12 times gave 5,808 to 6,609 ms, so CPU times differ by chance by up to 14%.

| Model | Params (M) | GMACs | CPU (ms) |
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
