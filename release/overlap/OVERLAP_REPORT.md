# Do the datasets share images or recordings?

Thumbnails 64 x 64, area-averaged (OpenCV), mean removed, unit length: correlation 1 = the same picture. 0.95 is the threshold the final pipeline uses to call a training image a near-copy of a test image. Ultrasound pictures share a dark fan-shaped frame, so different patients can still reach 0.9; look at examples.png before trusting any threshold.

## Datasets read

| dataset | path | image files | read | unreadable | with a time in the name | distinct times (recordings) | times from | left out |
|---|---|---|---|---|---|---|---|---|
| PSFHS | $DESCENTNET_WORK/data/PSFHS_10969427 | 1358 | 1358 | 0 | 0 | 0 |  | 1358 mask or label (skipped) |
| JNU-IFM | $DESCENTNET_WORK/data/JNU_IFM_dataset | 6224 | 6224 | 0 | 6224 | 78 | 2019-08-30 to 2020-01-03 | 12448 mask or label (skipped), 1 not an image (skipped) |
| IUGC25-train-labelled | $DESCENTNET_WORK/data/IUGC_Ultrasound_Dataset/Dataset/Training/Labeled cases | 300 | 300 | 0 | 0 | 0 |  | 1 not an image (skipped) |
| IUGC25-train-unlabelled | $DESCENTNET_WORK/data/IUGC_Ultrasound_Dataset/Dataset/Training/Unlabeled cases | 33466 | 33466 | 0 | 9656 | 35 | 2019-09-09 to 2019-12-18 |  |
| IUGC25-val | $DESCENTNET_WORK/data/IUGC_Ultrasound_Dataset/Dataset/Validation | 100 | 100 | 0 | 0 | 0 |  | 2 not an image (skipped) |
| IUGC25-test | $DESCENTNET_WORK/data/IUGC_Ultrasound_Dataset/Dataset/Testing | 501 | 501 | 0 | 0 | 0 |  | 2 not an image (skipped) |
| MFV-train | $DESCENTNET_WORK/cache/mfv_frames_train | 2569 | 2569 | 0 | 2569 | 56 | 2019-09-09 to 2020-01-03 |  |
| MFV-val | $DESCENTNET_WORK/cache/mfv_frames_val | 40 | 40 | 0 | 0 | 0 |  |  |
| MFV-test | $DESCENTNET_WORK/cache/mfv_frames_test | 300 | 300 | 0 | 294 | 228 | 2020-12-13 to 2024-07-10 |  |

## Pictures: images of one dataset with a near-copy in another

| dataset | compared with | images | closest >= 0.95 | closest >= 0.98 | closest >= 0.99 | median closest |
|---|---|---|---|---|---|---|
| PSFHS | JNU-IFM | 1358 | 159 (11.7%) | 158 (11.6%) | 148 (10.9%) | 0.624 |
| PSFHS | IUGC25-train-labelled | 1358 | 49 (3.6%) | 28 (2.1%) | 13 (1.0%) | 0.690 |
| PSFHS | IUGC25-train-unlabelled | 1358 | 133 (9.8%) | 103 (7.6%) | 98 (7.2%) | 0.729 |
| PSFHS | IUGC25-val | 1358 | 13 (1.0%) | 6 (0.4%) | 2 (0.1%) | 0.638 |
| PSFHS | IUGC25-test | 1358 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.672 |
| PSFHS | MFV-train | 1358 | 106 (7.8%) | 86 (6.3%) | 77 (5.7%) | 0.577 |
| PSFHS | MFV-val | 1358 | 11 (0.8%) | 4 (0.3%) | 3 (0.2%) | 0.546 |
| PSFHS | MFV-test | 1358 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.683 |
| JNU-IFM | PSFHS | 6224 | 1877 (30.2%) | 832 (13.4%) | 399 (6.4%) | 0.889 |
| JNU-IFM | IUGC25-train-labelled | 6224 | 995 (16.0%) | 646 (10.4%) | 415 (6.7%) | 0.793 |
| JNU-IFM | IUGC25-train-unlabelled | 6224 | 3188 (51.2%) | 2894 (46.5%) | 2771 (44.5%) | 0.958 |
| JNU-IFM | IUGC25-val | 6224 | 736 (11.8%) | 398 (6.4%) | 185 (3.0%) | 0.719 |
| JNU-IFM | IUGC25-test | 6224 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.650 |
| JNU-IFM | MFV-train | 6224 | 3131 (50.3%) | 2820 (45.3%) | 2639 (42.4%) | 0.952 |
| JNU-IFM | MFV-val | 6224 | 2 (0.0%) | 1 (0.0%) | 1 (0.0%) | 0.762 |
| JNU-IFM | MFV-test | 6224 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.682 |
| IUGC25-train-labelled | PSFHS | 300 | 69 (23.0%) | 31 (10.3%) | 13 (4.3%) | 0.792 |
| IUGC25-train-labelled | JNU-IFM | 300 | 112 (37.3%) | 112 (37.3%) | 110 (36.7%) | 0.785 |
| IUGC25-train-labelled | IUGC25-train-unlabelled | 300 | 300 (100.0%) | 300 (100.0%) | 300 (100.0%) | 1.000 |
| IUGC25-train-labelled | IUGC25-val | 300 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.682 |
| IUGC25-train-labelled | IUGC25-test | 300 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.686 |
| IUGC25-train-labelled | MFV-train | 300 | 112 (37.3%) | 112 (37.3%) | 112 (37.3%) | 0.749 |
| IUGC25-train-labelled | MFV-val | 300 | 31 (10.3%) | 31 (10.3%) | 31 (10.3%) | 0.709 |
| IUGC25-train-labelled | MFV-test | 300 | 157 (52.3%) | 157 (52.3%) | 157 (52.3%) | 1.000 |
| IUGC25-train-unlabelled | PSFHS | 33466 | 10874 (32.5%) | 5316 (15.9%) | 2345 (7.0%) | 0.905 |
| IUGC25-train-unlabelled | JNU-IFM | 33466 | 24684 (73.8%) | 24367 (72.8%) | 23333 (69.7%) | 0.996 |
| IUGC25-train-unlabelled | IUGC25-train-labelled | 33466 | 12935 (38.7%) | 8756 (26.2%) | 5923 (17.7%) | 0.898 |
| IUGC25-train-unlabelled | IUGC25-val | 33466 | 3642 (10.9%) | 2119 (6.3%) | 1163 (3.5%) | 0.718 |
| IUGC25-train-unlabelled | IUGC25-test | 33466 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.672 |
| IUGC25-train-unlabelled | MFV-train | 33466 | 24601 (73.5%) | 24292 (72.6%) | 23510 (70.3%) | 0.998 |
| IUGC25-train-unlabelled | MFV-val | 33466 | 1207 (3.6%) | 821 (2.5%) | 581 (1.7%) | 0.766 |
| IUGC25-train-unlabelled | MFV-test | 33466 | 2260 (6.8%) | 1317 (3.9%) | 784 (2.3%) | 0.711 |
| IUGC25-val | PSFHS | 100 | 15 (15.0%) | 6 (6.0%) | 2 (2.0%) | 0.760 |
| IUGC25-val | JNU-IFM | 100 | 45 (45.0%) | 45 (45.0%) | 44 (44.0%) | 0.755 |
| IUGC25-val | IUGC25-train-labelled | 100 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.747 |
| IUGC25-val | IUGC25-train-unlabelled | 100 | 45 (45.0%) | 45 (45.0%) | 45 (45.0%) | 0.829 |
| IUGC25-val | IUGC25-test | 100 | 1 (1.0%) | 0 (0.0%) | 0 (0.0%) | 0.775 |
| IUGC25-val | MFV-train | 100 | 45 (45.0%) | 45 (45.0%) | 45 (45.0%) | 0.747 |
| IUGC25-val | MFV-val | 100 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.699 |
| IUGC25-val | MFV-test | 100 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.721 |
| IUGC25-test | PSFHS | 501 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.687 |
| IUGC25-test | JNU-IFM | 501 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.660 |
| IUGC25-test | IUGC25-train-labelled | 501 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.720 |
| IUGC25-test | IUGC25-train-unlabelled | 501 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.758 |
| IUGC25-test | IUGC25-val | 501 | 1 (0.2%) | 0 (0.0%) | 0 (0.0%) | 0.772 |
| IUGC25-test | MFV-train | 501 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.623 |
| IUGC25-test | MFV-val | 501 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.607 |
| IUGC25-test | MFV-test | 501 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.740 |
| MFV-train | PSFHS | 2569 | 1214 (47.3%) | 503 (19.6%) | 197 (7.7%) | 0.944 |
| MFV-train | JNU-IFM | 2569 | 2569 (100.0%) | 2558 (99.6%) | 2502 (97.4%) | 0.998 |
| MFV-train | IUGC25-train-labelled | 2569 | 869 (33.8%) | 600 (23.4%) | 414 (16.1%) | 0.849 |
| MFV-train | IUGC25-train-unlabelled | 2569 | 2569 (100.0%) | 2569 (100.0%) | 2569 (100.0%) | 1.000 |
| MFV-train | IUGC25-val | 2569 | 653 (25.4%) | 382 (14.9%) | 190 (7.4%) | 0.743 |
| MFV-train | IUGC25-test | 2569 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.659 |
| MFV-train | MFV-val | 2569 | 2 (0.1%) | 1 (0.0%) | 1 (0.0%) | 0.774 |
| MFV-train | MFV-test | 2569 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.701 |
| MFV-val | PSFHS | 40 | 10 (25.0%) | 4 (10.0%) | 3 (7.5%) | 0.899 |
| MFV-val | JNU-IFM | 40 | 1 (2.5%) | 1 (2.5%) | 1 (2.5%) | 0.871 |
| MFV-val | IUGC25-train-labelled | 40 | 31 (77.5%) | 31 (77.5%) | 31 (77.5%) | 1.000 |
| MFV-val | IUGC25-train-unlabelled | 40 | 40 (100.0%) | 40 (100.0%) | 40 (100.0%) | 1.000 |
| MFV-val | IUGC25-val | 40 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.747 |
| MFV-val | IUGC25-test | 40 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.695 |
| MFV-val | MFV-train | 40 | 1 (2.5%) | 1 (2.5%) | 1 (2.5%) | 0.844 |
| MFV-val | MFV-test | 40 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.728 |
| MFV-test | PSFHS | 300 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.727 |
| MFV-test | JNU-IFM | 300 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.717 |
| MFV-test | IUGC25-train-labelled | 300 | 161 (53.7%) | 161 (53.7%) | 160 (53.3%) | 1.000 |
| MFV-test | IUGC25-train-unlabelled | 300 | 172 (57.3%) | 172 (57.3%) | 171 (57.0%) | 1.000 |
| MFV-test | IUGC25-val | 300 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.710 |
| MFV-test | IUGC25-test | 300 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.751 |
| MFV-test | MFV-train | 300 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.675 |
| MFV-test | MFV-val | 300 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0.661 |

Every pair of datasets is shown both ways: "PSFHS compared with JNU" counts PSFHS images that have a near-copy somewhere in JNU. image_matches.csv lists the closest image for every image.

## Pictures: near-copies inside each dataset

| dataset | images | another image >= 0.95 | another image >= 0.98 | another image >= 0.99 | an image of another recording >= 0.95 |
|---|---|---|---|---|---|
| PSFHS | 1358 | 61.0% | 33.9% | 13.7% | no times in names |
| JNU-IFM | 6224 | 90.9% | 77.6% | 61.9% | 6.8% |
| IUGC25-train-labelled | 300 | 30.0% | 14.3% | 4.0% | no times in names |
| IUGC25-train-unlabelled | 33466 | 99.3% | 97.7% | 95.8% | 84.1% |
| IUGC25-val | 100 | 27.0% | 6.0% | 2.0% | no times in names |
| IUGC25-test | 501 | 5.4% | 3.4% | 3.4% | no times in names |
| MFV-train | 2569 | 98.5% | 91.6% | 76.8% | 7.8% |
| MFV-val | 40 | 0.0% | 0.0% | 0.0% | no times in names |
| MFV-test | 300 | 16.0% | 4.7% | 2.0% | 10.7% |

This is how much a random per-image split can leak: an image whose near-copy lands in training is not a new test case. "Another recording" leaves out frames whose names carry the same time.

## Recording times in the names

| dataset | compared with | recordings with a time | same second | within 10 minutes | same day |
|---|---|---|---|---|---|
| JNU-IFM | IUGC25-train-unlabelled | 78 | 35 (44.9%) | 47 (60.3%) | 56 (71.8%) |
| JNU-IFM | MFV-train | 78 | 56 (71.8%) | 64 (82.1%) | 69 (88.5%) |
| JNU-IFM | MFV-test | 78 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| IUGC25-train-unlabelled | JNU-IFM | 35 | 35 (100.0%) | 35 (100.0%) | 35 (100.0%) |
| IUGC25-train-unlabelled | MFV-train | 35 | 35 (100.0%) | 35 (100.0%) | 35 (100.0%) |
| IUGC25-train-unlabelled | MFV-test | 35 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| MFV-train | JNU-IFM | 56 | 56 (100.0%) | 56 (100.0%) | 56 (100.0%) |
| MFV-train | IUGC25-train-unlabelled | 56 | 35 (62.5%) | 40 (71.4%) | 46 (82.1%) |
| MFV-train | MFV-test | 56 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| MFV-test | JNU-IFM | 228 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| MFV-test | IUGC25-train-unlabelled | 228 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| MFV-test | MFV-train | 228 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |

Same second = almost certainly the same recording. Within minutes or the same day = very likely the same patient (not certain: JNU-IFM recorded 51 patients on 25 days, see release/split/jnu_ifm_patients.csv). Names only: confirm with the picture tables.

## Examples

`examples.png`: the closest cross-dataset pairs, pairs near 0.98, and pairs just above 0.95, side by side. If the bottom pairs are clearly different scans, raise the threshold.

