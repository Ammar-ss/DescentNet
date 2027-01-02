# De-duplicated split and results

This page has the de-duplicated split and the results of the paper, converted from its LaTeX tables. Every number
here is in the paper, and every per-image score behind it is in [`release/`](../release).

## The de-duplicated split

The split is a test for leakage. It shows how far shared images inflate a score, and it should not serve as a general benchmark or as a clinical cohort. In the code and the file names it is called `benchmark`.

<p align="center"><img src="../assets/benchmark.png" width="900" alt="How the de-duplicated split was built"></p>

The de-duplicated split, in images (Table 3 of the paper). The test part exceeds 20% because all 556 images in groups with an official IUGC 2025 test image are assigned to it.

| Subset | Images | Train | Val | Test |
|---|---:|---:|---:|---:|
| PSFHS | 1,347 | 958 | 132 | 257 |
| JNU-IFM | 5,958 | 3,845 | 839 | 1,274 |
| MF-Video, train folder | 2,513 | 2,070 | 126 | 317 |
| MF-Video, validation folder | 40 | 33 | 0 | 7 |
| MF-Video, test folder | 300 | 167 | 47 | 86 |
| IUGC 2025, labelled training | 300 | 300 | 0 | 0 |
| IUGC 2025, validation | 100 | 45 | 0 | 55 |
| IUGC 2025, test | 501 | 0 | 0 | 501 |
| Total | 11,059 | 7,418 | 1,144 | 2,497 |

The split is [`release/split/benchmark_split.csv`](../release/split/benchmark_split.csv), one row per image with its
release, folder, file, recording group, merged group and split. It holds the split as it was drawn, with 2,830 test images. 333
of them were set aside later and are listed in [`test_set_aside.csv`](../release/split/test_set_aside.csv). They show three
patients who also have images in the training part (328, seven of them PSFHS images whose duplicates in JNU-IFM show the patient), or became near-copies of training images once crops, shifts and
mirroring were reversed (5). The table above and the scores in the paper use the 2,497 images that remain. [`audit/step6.py`](../audit/step6.py) built the split, and
[`BENCHMARK_SPLIT.md`](../release/split/BENCHMARK_SPLIT.md) has the counts and the check that no test image has a
near-copy in train or validation. Of the 51 patients of JNU-IFM, 28, 12 and 14 appear in the training, validation and final test part. One is in both
training and validation (9 and 98 images), two are in both validation and test, and none is in both training and test. To train on it with this code, set `split: benchmark` in
[`configs/config.yaml`](../configs/config.yaml).

The networks of this repository load only the JNU-IFM frames that show the head (`jnu_frame_label` 5 and 6). They skip 683
of the 3,845 JNU-IFM training frames and train on 6,735 images in all. The search for near-copies used every frame.

How to use it. We suggest training a method on this split in addition to its usual split and reporting the difference.

1. Train on `train`, choose settings on `val`, and score `test` once at the end.
2. Leave the 333 images of `test_set_aside.csv` out of the test part. `score_benchmark.py` does this by itself.
3. If you use the unlabelled IUGC 2025 pool, drop the 4,327 near-copies of test images listed in
   [`unlabelled_pool_near_copies_of_test.csv`](../release/split/unlabelled_pool_near_copies_of_test.csv).
4. Read the landmarks in the order of [`LANDMARK_CONVENTION.md`](../release/LANDMARK_CONVENTION.md).
5. Restore the width of the squeezed images before training and before an angle is read ([DATA.md](DATA.md#the-shape-of-the-images)).
6. Report distances in pixels and give the image size they refer to. No release gives a pixel size that is valid for all of its images.
7. Go through the checks below.

[`scripts/score_benchmark.py`](../scripts/score_benchmark.py) scores a CSV of predicted points and a folder of
predicted masks on the test split, with the metrics of the paper and the ground truth read from your copies of the
releases. Any model of this repository trains on the split with `split: benchmark`, or `DN_SPLIT=benchmark`.

### Checks for studies on these datasets

Table 13 of the paper, with one check per problem and the matching item of the CLAIM 2024 checklist, or MR where Metrics Reloaded covers it. The number in brackets is the finding of the paper that reports the problem.

| Problem | Recommended check | Effect in this audit | CLAIM item |
|---|---|---|---|
| *In the datasets* |  |  |  |
| Copies of test images in training (1) | Search all releases for near-copies of each test image, also when a whole release is left out, and keep each patient and each batch in one part where the release identifies them | 53.1% of the test images had a near-identical copy in training, and 55.7% do in random splits of the MICCAI 2023 challenge images. Without the release that holds the copies, Dice fell by 0.0395 to 0.0410 on 364 images with a copy and by 0.0056 to 0.0113 on 218 images without (three networks, three runs each). A split of the challenge images by image raised it by 0.0399 and 0.0412 (two networks, three draws) | Data partitions (19, 20) |
| Landmarks stored in different orders (2) | Check how each file is read against the dataset's own AoP values | For models not told the dataset, landmark error fell from 30.6 to 5.7 px once the files were read in one order | Reference standard (14) |
| Frames squeezed into a square (3) | Compare the size of an image with that of the original frame or check that the sector is round, and restore the width before training and before an angle is read | All but 42 of the 3,192 training images with landmarks were squeezed, which shifts angles by up to 13°, but the official test images were not. Networks trained only on squeezed images improved by 0.30 to 1.21 px when the test images were squeezed too, and training on cropped frames in the true shape lowered the error of two networks by 0.61 and 0.79 px | Preprocessing (9) |
| No pixel size that is valid for all images (Section 3) | Report pixels and degrees | Seven of 23 published methods report millimetres | Preprocessing (9) |
| *In choices that the evaluation leaves open* |  |  |  |
| One Dice for head and symphysis together (4) | Report the Dice of each structure next to the merged Dice | Where a symphysis is visible, a mask of the head alone still has a merged Dice of 0.941, and the best of 39 models only 0.027 more. A split of the challenge images by image raised the Dice of the symphysis by 0.068 and 0.072, but that of the head by only 0.037 in both networks | Metrics (28, MR) |
| Hausdorff code (4) | Compute HD95 on the outlines of the masks and name the code used | The all-pixel code gave values 2.2 to 5.4 times too small and changed the ranking (Spearman 0.34) | Metrics, code (28, 43, MR) |
| AoP judged by its mean error (5) | Report the bias, limits of agreement, slope and agreement at 120°, and how many training images show wide angles | All 44 training runs of five networks underestimated wide angles, by 3.5 to 11.2° in the widest third, which the mean error hides | Metrics, statistics (28, 29) |
| *In the training list* |  |  |  |
| Test images read as unlabelled images (Section 6.4) | Search for every test image in the training list, unlabelled images included | 388 of the 501 held-out images had entered our training part, without a measurable effect | Data partitions (19, 20) |

### The shares of copies in the MICCAI 2023 challenge images

Table 9 of the paper. The 5,101 images of the challenge are the 1,358 images of PSFHS and 3,743 frames of JNU-IFM. "Methods" counts the published methods that used each kind of split. [`release/challenge/`](../release/challenge) lists the 1,101 official test images with their closest training image, and the 120 with a duplicate. PSFHS does not state its patients, so they are counted only where an image has a duplicate in JNU-IFM.

| Split | Methods | Test images | Duplicate in training (%) | Near-copy in training (%) | Patient in training (%) |
|---|---:|---:|---:|---:|---:|
| Official | 7 | 1,101 | 10.9 | 12.4 | 12.7 |
| second test set only | 3 | 700 | 14.3 | 16.0 | 16.9 |
| By image, all 5,101 | 4 | 1,020 | 55.7 ± 1.4 | 86.6 ± 1.0 | 76.2 ± 1.2 |
| By image, JNU-IFM | 1 | 523 | 70.3 ± 1.9 | 96.4 ± 0.8 | 100.0 ± 0.1 |
| By image, training set | 1 | 800 | 67.9 ± 1.5 | 95.8 ± 0.7 | 93.6 ± 0.8 |
| JNU-IFM to PSFHS | 1 | 1,358 | 8.8 | 9.7 | 10.3 |

### A split of the challenge images by image (Table 10)

Two networks were trained on three draws of the 5,101 challenge images, once after a split by image and once with all near-copies and known patients of the test images kept out of training ("Apart"). Test images and the number of training images are the same. The scores are means over the three draws, and the numbers in brackets count test images. The split by image also had more JNU-IFM patients in training, 39 to 41 of 42 instead of 13 to 22, which can add to the gain. Every draw is in [`release/random_split/`](../release/random_split).

| Test images | A4, By image | A4, Apart | A4, Change | nnU-Net-style, By image | nnU-Net-style, Apart | nnU-Net-style, Change |
|---|---:|---:|---:|---:|---:|---:|
| *All 2,707 test images* |  |  |  |  |  |  |
| Dice, merged | 0.9710 | 0.9311 | +0.0399 | 0.9690 | 0.9278 | +0.0412 |
| Dice, symphysis | 0.9508 | 0.8829 | +0.0679 | 0.9468 | 0.8749 | +0.0719 |
| Dice, head | 0.9735 | 0.9368 | +0.0367 | 0.9717 | 0.9343 | +0.0374 |
| HD95, px | 3.42 | 8.09 | -4.67 | 3.59 | 8.28 | -4.69 |
| *Merged Dice, JNU-IFM* |  |  |  |  |  |  |
| Duplicate (1,329) | 0.9809 | 0.9274 | +0.0535 | 0.9785 | 0.9242 | +0.0543 |
| Near-copy only (537) | 0.9686 | 0.9178 | +0.0508 | 0.9670 | 0.9146 | +0.0524 |
| Neither (85) | 0.9474 | 0.9022 | +0.0452 | 0.9412 | 0.9001 | +0.0411 |
| *Merged Dice, PSFHS* |  |  |  |  |  |  |
| Duplicate (116) | 0.9523 | 0.9386 | +0.0137 | 0.9509 | 0.9343 | +0.0166 |
| Near-copy only (314) | 0.9666 | 0.9588 | +0.0078 | 0.9650 | 0.9546 | +0.0104 |
| Neither (326) | 0.9511 | 0.9456 | +0.0055 | 0.9501 | 0.9438 | +0.0063 |
| *Merged Dice, images with masks from both releases* |  |  |  |  |  |  |
| Both (110) | 0.9469 | 0.9132 | +0.0337 | 0.9447 | 0.9086 | +0.0361 |

## Results of the paper

Most networks were trained once, on the earlier split, which was made before the audit. The paper therefore scores them
on test images without a copy in training, segmentation on the clean in-split test images, and landmarks and the AoP on
the 501 held-out IUGC 2025 test images, which are all in the test part of the de-duplicated split. "Gain on duplicates" is the Dice on
in-split images with a duplicate in training minus that on the images without one.

### The networks in the audit (Tables 5 and S13)

DescentNet, its plain version A4 and the 24 re-implemented methods, as mean ± SD over the test images, whose numbers are in brackets. No best score is marked, because the table shows how close the networks lie and ranks none of them.

| Method | Dice JNU-IFM (218) | Dice PSFHS (104) | Dice MF-Video (40) | Gain on duplicates | HD95 px (763) | Error px, in-split (37) | Error px, held out (501) | Within 4 px | AoP error ° (501) | Params (M) | GMACs | CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DescentNet (test network) | 0.9307 ± 0.0429 | 0.9627 ± 0.0306 | 0.9051 ± 0.0347 | +0.035 | 7.39 ± 11.21 | 3.34 ± 3.16 | 6.26 ± 3.77 | 0.446 | 5.11 ± 6.39 | 13.44 | 18.14 | 6609 |
| A4 (plain convolutional) | 0.9265 ± 0.0466 | 0.9582 ± 0.0469 | 0.9032 ± 0.0343 | +0.040 | 6.90 ± 10.65 | 2.97 ± 3.35 | 6.24 ± 3.17 | 0.426 | 4.79 ± 5.08 | 13.12 | 16.52 | 240 |
| *Segmentation* |  |  |  |  |  |  |  |  |  |  |  |  |
| U-Net | 0.9294 ± 0.0414 | 0.9559 ± 0.0651 | 0.8985 ± 0.0340 | +0.036 | 7.12 ± 10.88 | - | - | - | - | 31.04 | 48.16 | 406 |
| Attention U-Net | 0.9278 ± 0.0406 | 0.9556 ± 0.0684 | 0.9021 ± 0.0302 | +0.037 | 7.29 ± 11.07 | - | - | - | - | 31.39 | 49.26 | 462 |
| SegFormer-B0 | 0.9283 ± 0.0434 | 0.9538 ± 0.0553 | 0.9010 ± 0.0309 | +0.030 | 7.37 ± 10.46 | - | - | - | - | 3.72 | 1.82 | 70 |
| nnU-Net-style U-Net | 0.9320 ± 0.0402 | 0.9592 ± 0.0426 | 0.9053 ± 0.0295 | +0.033 | 6.97 ± 10.59 | - | - | - | - | 11.20 | 13.13 | 172 |
| TransUNet-style | 0.9314 ± 0.0412 | 0.9607 ± 0.0405 | 0.9026 ± 0.0284 | +0.034 | 7.04 ± 10.73 | - | - | - | - | 47.09 | 35.14 | 482 |
| Swin-Unet-style | 0.9244 ± 0.0432 | 0.9554 ± 0.0289 | 0.8961 ± 0.0379 | +0.037 | 7.38 ± 10.53 | - | - | - | - | 48.83 | 13.31 | 327 |
| Swin UNETR-style | 0.9306 ± 0.0386 | 0.9553 ± 0.0379 | 0.8986 ± 0.0349 | +0.034 | 7.14 ± 10.28 | - | - | - | - | 7.96 | 5.36 | 115 |
| UCTransNet-style | 0.9287 ± 0.0419 | 0.9584 ± 0.0601 | 0.8969 ± 0.0361 | +0.037 | 7.29 ± 11.18 | - | - | - | - | 34.69 | 57.33 | 1844 |
| VM-UNet-style | 0.9299 ± 0.0389 | 0.9577 ± 0.0357 | 0.9034 ± 0.0320 | +0.035 | 6.78 ± 10.33 | - | - | - | - | 13.35 | 4.82 | 3303 |
| H-vmunet-style | 0.9328 ± 0.0368 | 0.9587 ± 0.0411 | 0.9018 ± 0.0332 | +0.033 | 7.06 ± 10.42 | - | - | - | - | 4.58 | 4.32 | 2486 |
| MC-SSM-style | 0.8630 ± 0.0870 | 0.9150 ± 0.0504 | 0.8631 ± 0.0608 | +0.053 | 14.19 ± 16.57 | - | - | - | - | 3.43 | 3.59 | 1241 |
| SegFormer-B2 + boundary | 0.9297 ± 0.0399 | 0.9530 ± 0.0827 | 0.9036 ± 0.0323 | +0.034 | 7.20 ± 10.71 | - | - | - | - | 24.83 | 6.16 | 175 |
| *Segmentation and landmarks* |  |  |  |  |  |  |  |  |  |  |  |  |
| DANN | 0.9278 ± 0.0437 | 0.9555 ± 0.0652 | 0.9043 ± 0.0314 | +0.039 | 7.18 ± 11.12 | 3.70 ± 2.85 | 6.71 ± 3.29 | 0.346 | - | 47.91 | 25.79 | 297 |
| DTNet-style | 0.9239 ± 0.0398 | 0.9459 ± 0.0472 | 0.9023 ± 0.0276 | +0.033 | 9.07 ± 11.63 | 4.38 ± 3.26 | 6.61 ± 3.20 | 0.399 | 4.97 ± 4.57 | 26.51 | 98.70 | 2043 |
| SkullEngine-style | 0.9246 ± 0.0421 | 0.9455 ± 0.0717 | 0.9100 ± 0.0308 | +0.035 | 8.00 ± 10.93 | 4.73 ± 3.78 | 7.93 ± 4.05 | 0.244 | - | 15.18 | 30.91 | 364 |
| Hard-sharing multi-task | 0.9276 ± 0.0416 | 0.9563 ± 0.0604 | 0.9012 ± 0.0309 | +0.039 | 7.14 ± 10.91 | 4.45 ± 3.81 | 7.74 ± 4.08 | 0.261 | - | 66.14 | 101.78 | 1138 |
| Swin multi-task | 0.9251 ± 0.0394 | 0.9384 ± 0.0441 | 0.8962 ± 0.0327 | +0.030 | 8.29 ± 9.83 | 5.73 ± 4.43 | 8.60 ± 4.51 | 0.220 | - | 10.04 | 6.26 | 144 |
| *Landmarks* |  |  |  |  |  |  |  |  |  |  |  |  |
| HRNet-style | - | - | - | - | - | 4.36 ± 3.92 | 7.70 ± 4.78 | 0.293 | - | 12.12 | 5.70 | 121 |
| SimCC-style | - | - | - | - | - | 4.34 ± 4.35 | 7.88 ± 4.07 | 0.260 | - | 38.28 | 1.07 | 27 |
| TokenPose-style | - | - | - | - | - | 4.34 ± 3.84 | 8.12 ± 3.69 | 0.226 | - | 8.05 | 1.09 | 24 |
| ViTPose-style | - | - | - | - | - | 8.24 ± 6.14 | 13.63 ± 7.72 | 0.089 | - | 3.26 | 0.82 | 15 |
| PHD-Net-style | - | - | - | - | - | 3.37 ± 3.09 | 6.64 ± 3.88 | 0.389 | 5.45 ± 5.37 | 18.50 | 10.45 | 154 |
| Separable U-Net + prior | - | - | - | - | - | 7.54 ± 4.80 | 12.15 ± 6.53 | 0.147 | - | 1.18 | 1.53 | 123 |
| U-Net heatmap regression | - | - | - | - | - | 4.83 ± 3.84 | 7.93 ± 4.63 | 0.279 | - | 31.01 | 37.61 | 576 |

### Ablations (Table S17)

All 21 ablations. Each row removes the listed parts and retrains in the same way. C2 removes nothing and is a repeat run with the same seed. ΔDice and Δpx are differences from DescentNet, with the 95% bootstrap interval and the Holm-corrected Wilcoxon p. A positive Δpx means that the network performed worse without the part. All ten architecture ablations are equivalent to DescentNet on held-out landmarks within ±0.5 px (Table S18).

| Tag | Removed | Dice, no duplicate (334) | ΔDice | Gain on duplicates | HD95, px (763) | Held-out error, px (501) | Δpx [95% CI] | Holm p |
|---|---|---:|---:|---:|---:|---:|---:|---:|
|  | nothing (DescentNet) | 0.9399 ± 0.0423 | - | +0.035 | 7.39 ± 11.21 | 6.26 ± 3.77 | - | - |
| *Architecture* |  |  |  |  |  |  |  |  |
| A1 | CDFR and its domain loss | 0.9374 ± 0.0456 | -0.0025 | +0.040 | 7.04 ± 11.10 | 6.32 ± 3.87 | +0.06 [-0.11, +0.23] | 1.00 |
| A2 | DPAF and Mamba in the mask decoder (plain concatenation) | 0.9412 ± 0.0421 | +0.0013 | +0.033 | 6.97 ± 10.57 | 6.18 ± 3.31 | -0.08 [-0.28, +0.10] | 1.00 |
| A3 | four-direction scans (one direction everywhere) | 0.9420 ± 0.0407 | +0.0021 | +0.033 | 6.70 ± 10.33 | 6.30 ± 3.75 | +0.04 [-0.10, +0.19] | 1.00 |
| A3b | two-stage scan design (four directions in every stage) | 0.9409 ± 0.0414 | +0.0010 | +0.033 | 7.60 ± 11.59 | 6.16 ± 3.35 | -0.10 [-0.29, +0.09] | 1.00 |
| A4 | all Mamba blocks, D-RAS, CDFR and DPAF (fully convolutional) | 0.9358 ± 0.0487 | -0.0041 | +0.040 | 6.90 ± 10.65 | 6.24 ± 3.17 | -0.02 [-0.21, +0.15] | 0.94 |
| A5 | squeeze-and-excitation in the encoder, dynamic D-RAS (static kept) | 0.9392 ± 0.0450 | -0.0007 | +0.035 | 7.55 ± 11.40 | 6.42 ± 3.87 | +0.16 [-0.05, +0.38] | 1.00 |
| A6 | auxiliary deep-supervision heads | 0.9396 ± 0.0452 | -0.0003 | +0.035 | 7.27 ± 11.17 | 6.28 ± 3.77 | +0.02 [-0.16, +0.20] | 1.00 |
| A7 | separate landmark decoder (one shared decoder) | 0.9403 ± 0.0404 | +0.0004 | +0.033 | 7.14 ± 10.56 | 6.05 ± 3.71 | -0.21 [-0.45, +0.05] | 1.00 |
| A8 | D-RAS | 0.9386 ± 0.0441 | -0.0013 | +0.035 | 6.98 ± 10.39 | 6.25 ± 3.44 | -0.01 [-0.20, +0.16] | 1.00 |
| A8b | dynamic D-RAS (static spacing-only modulation) | 0.9405 ± 0.0454 | +0.0006 | +0.034 | 7.35 ± 11.37 | 6.19 ± 3.39 | -0.07 [-0.28, +0.14] | 1.00 |
| *Losses* |  |  |  |  |  |  |  |  |
| B1 | Wing loss | 0.9399 ± 0.0424 | 0.0000 | +0.032 | 6.91 ± 10.40 | 9.58 ± 5.10 | +3.32 [+2.97, +3.69] | <0.001 |
| B2 | focal and boundary terms (Dice only) | 0.9381 ± 0.0437 | -0.0018 | +0.036 | 8.24 ± 12.31 | 6.33 ± 3.66 | +0.07 [-0.10, +0.24] | 1.00 |
| B3 | domain-classification loss | 0.9383 ± 0.0434 | -0.0016 | +0.036 | 7.16 ± 10.77 | 6.43 ± 3.91 | +0.17 [+0.01, +0.34] | 0.26 |
| B4 | auxiliary loss | 0.9411 ± 0.0404 | +0.0012 | +0.034 | 7.31 ± 11.12 | 6.33 ± 3.71 | +0.07 [-0.12, +0.25] | 0.26 |
| *Training* |  |  |  |  |  |  |  |  |
| C1 | weight averaging (EMA) | 0.9369 ± 0.0482 | -0.0030 | +0.038 | 7.53 ± 11.40 | 6.23 ± 3.45 | -0.03 [-0.21, +0.15] | 1.00 |
| C2 | nothing (repeat run with the same seed) | 0.9395 ± 0.0434 | -0.0004 | +0.035 | 7.94 ± 11.99 | 6.31 ± 3.63 | +0.05 [-0.11, +0.22] | 1.00 |
| C3 | landmark-weight ramp | 0.9409 ± 0.0427 | +0.0010 | +0.034 | 7.49 ± 11.38 | 6.42 ± 4.02 | +0.16 [-0.06, +0.38] | 1.00 |
| C4 | augmentation | 0.8978 ± 0.0823 | -0.0421 | +0.012 | 22.14 ± 26.02 | 6.96 ± 3.32 | +0.70 [+0.45, +0.96] | <0.001 |
| *Training data* |  |  |  |  |  |  |  |  |
| D1 | IUGC and MF-Video training data | 0.9340 ± 0.0447 | -0.0059 | +0.006 | 10.11 ± 11.48 | 78.89 ± 7.22 | +72.63 [+71.90, +73.38] | <0.001 |
| D2 | IUGC training data | 0.9363 ± 0.0462 | -0.0036 | +0.034 | 8.31 ± 11.95 | 7.09 ± 3.89 | +0.83 [+0.61, +1.05] | <0.001 |
| D3 | MF-Video training data | 0.9329 ± 0.0448 | -0.0070 | +0.006 | 10.58 ± 11.61 | 6.30 ± 3.68 | +0.04 [-0.18, +0.25] | 1.00 |

### Training on both splits (Table 8)

The same network trained on the earlier and on the de-duplicated split and scored on the same images. The interval belongs to the mean of three pairs of runs.

| Network | First run (seed 42), Earlier | First run (seed 42), De-dup. | First run (seed 42), Difference | Mean ± SD of three runs, Earlier | Mean ± SD of three runs, De-dup. | Mean ± SD of three runs, Difference (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| *Dice on the 156 common images (33 groups)* |  |  |  |  |  |  |
| DescentNet | 0.9203 | 0.8973 | -0.023 | 0.9217 ± 0.0050 | 0.9008 ± 0.0045 | -0.021 (-0.038, -0.007) |
| A4 | 0.9157 | 0.9000 | -0.016 | 0.9164 ± 0.0010 | 0.8992 ± 0.0010 | -0.017 (-0.035, -0.003) |
| U-Net | 0.9210 | 0.9054 | -0.016 | 0.9205 ± 0.0016 | 0.9071 ± 0.0016 | -0.013 (-0.030, -0.003) |
| nnU-Net-style | 0.9228 | 0.9036 | -0.019 | 0.9217 ± 0.0015 | 0.9030 ± 0.0020 | -0.019 (-0.039, -0.004) |
| TransUNet-style | 0.9244 | 0.8991 | -0.025 | 0.9200 ± 0.0050 | 0.9030 ± 0.0034 | -0.017 (-0.036, -0.003) |
| VM-UNet-style | 0.9199 | 0.8963 | -0.024 | 0.9202 ± 0.0005 | 0.8973 ± 0.0041 | -0.023 (-0.043, -0.007) |
| *Landmark error on the 501 held-out images (px)* |  |  |  |  |  |  |
| DescentNet | 6.26 | 7.53 | +1.27 | 6.23 ± 0.03 | 7.57 ± 0.07 | +1.34 (+1.14, +1.53) |
| A4 | 6.24 | 7.63 | +1.39 | 6.39 ± 0.16 | 7.71 ± 0.20 | +1.32 (+1.09, +1.54) |
| PHD-Net-style | 6.64 | 8.27 | +1.63 | 6.65 ± 0.38 | 8.19 ± 0.36 | +1.54 (+1.36, +1.73) |
| HRNet-style | 7.70 | 10.16 | +2.46 | 7.67 ± 0.02 | 10.29 ± 0.14 | +2.62 (+2.41, +2.85) |
| *AoP error on the 501 held-out images (°)* |  |  |  |  |  |  |
| DescentNet | 5.11 | 5.85 | +0.74 | - | - | - |
| A4 | 4.79 | 6.14 | +1.35 | 5.01 ± 0.28 | 6.19 ± 0.23 | +1.18 (+0.84, +1.52) |
| PHD-Net-style | 5.45 | 6.64 | +1.19 | 5.33 ± 0.24 | 6.55 ± 0.41 | +1.22 (+0.93, +1.52) |
| HRNet-style (seeds 1 and 2) | - | 7.52 | - | 6.10 ± 0.14 | 8.17 ± 0.27 | +2.07 (+1.69, +2.48) |

### Test images and training images of other shapes (Table 11)

The errors on the 501 held-out images in their true shape and squeezed like most training images. The networks of the third block were trained on frames in their true shape. The last block gives the difference between the two splits for each batch of the held-out images.

| Network | Error (px), seed 42, True shape | Error (px), seed 42, Squeezed | Landmark error (px), mean ± SD of three runs, True shape | Landmark error (px), mean ± SD of three runs, Squeezed | Landmark error (px), mean ± SD of three runs, Difference (95% CI) | AoP error (°), three runs, True shape | AoP error (°), three runs, Squeezed | Bias (°), widest third, three runs, True shape | Bias (°), widest third, three runs, Squeezed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Trained on the earlier split, 42 of 3,192 training images in the true shape* |  |  |  |  |  |  |  |  |  |
| DescentNet (one run) | 6.26 | 6.46 | 6.26 | 6.46 | +0.20 (-0.05, +0.47) | 5.11 | 5.03 | -6.0 | -5.8 |
| A4 | 6.24 | 6.39 | 6.39 ± 0.16 | 6.40 ± 0.08 | +0.01 (-0.19, +0.20) | 5.01 ± 0.28 | 4.53 ± 0.14 | -5.8 | -4.6 |
| DTNet-style (one run) | 6.61 | 6.80 | 6.61 | 6.80 | +0.19 (+0.04, +0.34) | 4.97 | 4.61 | -4.7 | -3.5 |
| PHD-Net-style | 6.64 | 6.94 | 6.65 ± 0.38 | 6.83 ± 0.24 | +0.18 (-0.02, +0.39) | 5.33 ± 0.24 | 5.00 ± 0.17 | -5.6 | -4.5 |
| HRNet-style (seeds 1 and 2) | - | - | 7.66 ± 0.01 | 7.81 ± 0.08 | +0.15 (-0.10, +0.39) | 6.10 ± 0.14 | 5.80 ± 0.08 | -7.0 | -5.9 |
| *Trained on the de-duplicated split, none of 2,615 training images in the true shape* |  |  |  |  |  |  |  |  |  |
| DescentNet | 7.53 | 7.23 | 7.57 ± 0.07 | 7.27 ± 0.04 | -0.30 (-0.49, -0.08) | 5.93 ± 0.21 | 5.87 ± 0.16 | -6.4 | -6.4 |
| A4 | 7.63 | 7.24 | 7.71 ± 0.20 | 7.19 ± 0.06 | -0.52 (-0.71, -0.32) | 6.19 ± 0.23 | 5.73 ± 0.21 | -6.8 | -5.7 |
| PHD-Net-style | 8.27 | 7.67 | 8.19 ± 0.36 | 7.71 ± 0.09 | -0.48 (-0.71, -0.26) | 6.55 ± 0.41 | 6.03 ± 0.19 | -7.5 | -6.3 |
| HRNet-style | 10.16 | 8.90 | 10.29 ± 0.14 | 9.08 ± 0.16 | -1.21 (-1.45, -0.97) | 7.95 ± 0.43 | 6.96 ± 0.37 | -10.3 | -6.9 |
| *Trained on the de-duplicated split with the width of every frame restored, all 2,615 training images in the true shape* |  |  |  |  |  |  |  |  |  |
| A4, cropped | 7.11 | 8.07 | 7.10 ± 0.17 | 8.19 ± 0.19 | +1.09 (+0.83, +1.37) | 5.76 ± 0.24 | 6.46 ± 0.13 | -6.4 | -7.2 |
| A4, padded | 7.05 | 8.61 | 7.23 ± 0.16 | 8.58 ± 0.03 | +1.35 (+1.06, +1.67) | 5.75 ± 0.20 | 6.78 ± 0.17 | -6.2 | -8.0 |
| PHD-Net-style, cropped | 7.26 | 8.95 | 7.40 ± 0.18 | 9.23 ± 0.31 | +1.83 (+1.60, +2.06) | 5.89 ± 0.39 | 6.36 ± 0.18 | -6.1 | -6.4 |
| PHD-Net-style, padded | 7.93 | 9.40 | 8.21 ± 0.31 | 9.72 ± 0.34 | +1.51 (+1.31, +1.73) | 6.40 ± 0.23 | 6.99 ± 0.12 | -7.1 | -7.5 |

De-duplicated minus earlier split, landmark error (px) with its 95% CI, by batch of the held-out images

| Network | Same batch as the 42 images (417), true shape | Same batch (417), squeezed | Other batch (84), true shape | Other batch (84), squeezed |
|---|---:|---:|---:|---:|
| DescentNet | +1.38 (+1.13, +1.63) | +0.91 (+0.69, +1.13) | +0.92 (+0.47, +1.33) | +0.29 (-0.07, +0.68) |
| A4 | +1.42 (+1.17, +1.68) | +0.92 (+0.72, +1.14) | +0.81 (+0.36, +1.23) | +0.17 (-0.18, +0.51) |
| PHD-Net-style | +1.65 (+1.45, +1.86) | +1.06 (+0.87, +1.27) | +1.01 (+0.63, +1.38) | +0.01 (-0.30, +0.30) |
| HRNet-style | +2.93 (+2.68, +3.18) | +1.47 (+1.26, +1.69) | +1.19 (+0.82, +1.56) | +0.30 (-0.19, +1.01) |

### Every model (Table S16)

Dice on the 763 in-split images with masks and on the 334 of them without a duplicate in training. HD95 from all mask pixels (the earlier code) and from outlines, each with its rank among the 39 mask models (1 = best). Landmark error on the 37 in-split IUGC 2025 images and on the 501 held-out ones.

| Model | Group | Dice, all (763) | Dice, clean (334) | HD95 all pixels (763), px | HD95 all pixels (763), rank | HD95 outline (763), px | HD95 outline (763), rank | Landmark error (px), in-split (37) | Landmark error (px), held out (501) |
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

### Cost (Table S13)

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
| the runs trained on both splits | [`release/retraining/`](../release/retraining) |
| the runs trained in the true shape | [`release/shape/true_shape/`](../release/shape/true_shape) |
| duplicates of every test image | [`release/overlap/twins_exact.csv`](../release/overlap/twins_exact.csv) |

[`release/README.md`](../release/README.md) describes every file and column.
