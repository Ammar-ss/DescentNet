# Released lists and results

Everything here is text (CSV, JSON, Markdown) derived from the four releases and from the trained models. No image of any release is included. Image paths are relative to the data folder (`data/...`) or to the repository's frame cache (`cache/mfv_frames_*`, the MF-Video frames the loader extracts from the videos).

Some files keep the ground-truth AoP or landmark coordinates of test images next to the predictions (columns such as `aop_true`, `aop_true_deg`, `PS1_true_x`). These values come from the releases.

## split/

| File | Contents |
|---|---|
| `benchmark_split.csv` | the de-duplicated split, one row per labelled image. `release`, `subset` (release folder), `image`, `recording_group` (the recording the image comes from), `merged_unit` (the group after merging recordings that share a near-copy, r >= 0.95, across all releases), `split` (train, val or test), `jnu_frame_label` (the frame class of JNU-IFM images) |
| `BENCHMARK_SPLIT.md` | image counts per release and split, and the check that no test image has a near-copy in train or val |
| `unlabelled_pool_near_copies_of_test.csv` | the 4,327 images of the unlabelled IUGC 2025 pool that are near-copies of a test image (`unlabelled_image`, `correlation`, `test_subset`, `test_image`). Work that trains on the unlabelled pool should drop them |
| `test_set_aside.csv` | the 333 images to leave out of the test part, with the reason. 328 show three patients who also have images in training, and five became near-copies of a training or validation image once crops, shifts and mirroring were reversed. The scores of the paper use the other 2,497 |
| `test_closest_train.csv` | every one of the 2,830 test images of the split as it was drawn with its closest training or validation image (`best_r`, `best_image`, `best_subset`, `best_split`), from `audit/leak_check.py` |
| `test_near_threshold.csv` | the 398 test images whose closest training or validation image lies at 0.90 <= r < 0.95, below the near-copy threshold (none is an official IUGC 2025 test image). Leave them out for the strict test set of the paper (`scripts/compare_protocols.py --strict split/test_closest_train.csv`) |
| `test_same_patient.csv` | the 328 test images (265 JNU-IFM, 56 MF-Video, 7 PSFHS) of the three JNU-IFM patients who also have images in the training part. A PSFHS image counts when its duplicate in JNU-IFM shows one of them. All of them are in `test_set_aside.csv` |
| `jnu_ifm_patients.csv` | which JNU-IFM video shows which patient, from Table 1 of the JNU-IFM corrigendum (Data in Brief 42, 108128, 2022) |

## retraining/

The scores of the 45 runs retrained on Kaggle for Finding 1 of the paper: nine networks on the de-duplicated split (seeds 42, 1 and 2), seven of them on the earlier split (seeds 1 and 2), and the same-size control (U-Net and PHD-Net-style, seeds 1 and 2). One `results_<notebook>.zip` per notebook of `docs/KAGGLE.md`, holding per-image scores (`eval/<job>/per_image.csv`, `per_image_paper_test.csv`, `zoom.csv`, `summary.json`), training logs and `STATUS.md`, without weights or predicted masks. The tables of the paper that compare the two splits come from `analysis/three_run_means.py` (Tables 8 and S34), `analysis/single_run.py` (Tables S15 and S32) and `analysis/final_test_part.py` (Table S33), see `single_run/` below. This command gives another view of the same comparison.

```
python scripts/compare_protocols.py --results release/retraining --strict release/split/test_closest_train.csv --out protocol_comparison
```

## without_mfvideo/

Eight runs that repeat Finding 1 without the release that holds the duplicates (Tables 7 and S35). A4 and the nnU-Net-style network were trained on the earlier split without the 2,869 images of MF-Video, three seeds each, and DescentNet without MF-Video (ablation D3) with seeds 1 and 2. Seed 42 of D3 is in `runs/`.

| File | Contents |
|---|---|
| `results_M1.zip`, `results_M2.zip` | the outputs of the Kaggle notebooks M1 (A4 and nnU-Net-style) and M2 (D3), with the settings, the training log and the scores per image of every run, without the predicted masks |
| `every_run.csv` | Dice on the 364 JNU-IFM test images with a duplicate in MF-Video, on the 218 without a duplicate, and on these 218 divided into the 141 that show a patient of the 364 and the other 77, with and without MF-Video in training, per run and averaged over the three runs, with 95% intervals over videos, and the landmark error on the 501 held-out images. Written by `analysis/without_mfvideo.py` |

## challenge/

Copies of test images in the MICCAI 2023 challenge set, from `audit/challenge_set.py` (Table 9). `test_images.csv` has the 1,101 official test images under their challenge numbers (04001 to 05101) with the official test set they belong to, their closest training image, its release and the correlation. `test_images_with_duplicate.csv` holds the 120 of them that have a duplicate (r >= 0.99) in the official training set, so that scores can be reported without them. `splits.csv` has the share of test images with a duplicate, with a near-copy and from a known patient in training for each kind of split, with the mean and SD of 1,000 random draws. PSFHS names no patients, so the patient of a PSFHS image is known only when it has a duplicate in JNU-IFM, and the shares of patients are lower bounds.

## random_split/

The split by image (Finding 1, Tables 10 and S36). Two networks, A4 and the nnU-Net-style network, were trained on three draws of the 5,101 images of the MICCAI 2023 challenge, each time once after a split by image and once with all near-copies and known patients of the test images kept out of training. Both runs of a pair have equally many training images, the same validation images and the same test images. From `scripts/random_split.py`, without weights.

| File | Contents |
|---|---|
| `splits.csv` | one row per draw and image. `group` (images linked by a near-copy or a JNU-IFM patient), `patient` (JNU-IFM only, -1 if not known), `test`, `val`, `train_random` (training part of the split by image), `train_grouped` (training part without near-copies and known patients), and for test images whether the split by image left a duplicate, a near-copy, the patient or the group in training |
| `split_facts.csv` | the number of images in each part and the shares of test images with a duplicate, a near-copy, a known patient or a member of their group in training, per draw |
| `runs/<network>_draw<1-3>_<random or grouped>/` | `per_image.csv` (Dice and HD95 in pixels of the symphysis, the head and both, and the covered share of the symphysis, for every test image), `metrics.json` (means, best epoch) and `train.log` |
| `mask_agreement.csv` | the Dice between the masks that two releases give for the same picture, 120 pairs of PSFHS and JNU-IFM and 2,472 of MF-Video and JNU-IFM |
| `prepare.log` | the log of the preparation |

`python analysis/split_by_image.py` prints the scores of both tables with their intervals.

## shape/

The shape of the images, the angles with the width restored, and the scores on squeezed images and of the runs trained in the true shape (Finding 3). See [shape/README.md](shape/README.md).

## zoom_range/

DescentNet, A4 and A4 with scale augmentation (three runs each, de-duplicated split) scored on test images zoomed by 0.6, 0.7, 0.8, 1.25, 1.35 and 1.5. `results/` holds the output of the Kaggle notebooks ZA, ZB, ZC and ZE without logs and predicted masks. `zoom_change*.csv` come from `scripts/zoom_change.py`, the other tables from `scripts/zoom_range.py`. `reference.csv` shows that the unzoomed scores equal the first scoring of each run.

## second_measure/

The search for shared images with a perceptual hash and with ResNet-50 features. `summary.csv` has the thresholds and counts, `insplit_test.csv` the closest training image of each of the 857 test images of the earlier split by each measure, `dedup_test.csv` the same for the 2,830 test images of the de-duplicated split against its training and validation images. 333 of these 2,830 images were set aside later, and Table S6 counts the other 2,497. `effect*.csv` give the Dice gain on the twins of each measure (`analysis/second_measure_effect.py`).

## audit_out/leak_check/

`LEAK_CHECK.md`, `thresholds.csv` and `known_pairs.csv` from `audit/leak_check.py`: how many test images would leave the test set at each threshold from 0.90 to 0.95, and the thumbnail correlation on pairs with a known answer (made copies, successive frames of one video, frames of different patients), Table S4 of the paper.

## explain/

From `scripts/explain.py`. `domain_label.csv` has the scores of DescentNet on the 857 in-split test images with the true label, no label, its own predicted label and a wrong one, and `cdfr.csv` how often CDFR recognises the release (Section S4.3 of the paper). `sanity.csv` (randomised weights), `faithfulness.csv` (deletion test) and `pointing.csv` (does the peak of a map lie within 12 pixels of a true landmark, and which share of a mask map lies inside the true mask) hold the checks of the explanation maps on 40 in-split images, which are not in the paper, and `dras.csv` how strongly each D-RAS block changes its features. The randomisation check that was repeated on 40 held-out images is in `audit_out/step9/`.

## altered_copies/

The search for shared images repeated after undoing crops, shifts and mirroring, from `audit/altered_copies.py` (Table S5 of the paper). `summary.csv` has the counts, `earlier_split_test.csv` and `deduplicated_split_test.csv` the closest training image of every test image as it is (`r_as_is`) and over the 30 ways (`r_highest`, `way`).

## left_out_release/

`overlap.csv` from `audit/left_out_release.py`: for each dataset left out of training, the number and share of its images that have a duplicate (r >= 0.99) or near-copy (r >= 0.95) in the training images of the other three (Table S2 of the paper). The scores of the four runs are in `runs/seed42/lodo_*/metrics.json`, where one mm of `test_mre_mean` is 2 pixels of the 256 x 256 grid.

## outline_reading/

The head point read from the predicted mask, from `audit/tangent_from_mask.py`. `main.npz` (DescentNet), `abl_A4.npz` and `joint_dtnet.npz` (DTNet-style) hold the predicted masks (packed bits, 256 x 256) and points of 618 images, in the order of `images.csv` (40 validation, 77 in-split and 501 held-out images with their true points). `per_image.csv` has every reading and its signed AoP error, and `choice.csv` the mean errors per set (Table S25 of the paper). `failures.csv` lists, for each held-out image, whether the head and the symphysis touch in the mask, the size of the second largest piece and the error of each reading (`analysis/outline_failures.py`).

## overlap/

Images are compared as 64 x 64 thumbnails by Pearson correlation (`audit/dataset_overlap_audit.py`). A twin is a pair at r >= 0.99 and a near-copy a pair at r >= 0.95.

| File | Contents |
|---|---|
| `duplicate_share_percent.csv` | Table S1 and Fig. 3a in percent, from the unrounded correlations. The correlations in `image_matches.csv.gz` are rounded to four decimals, so shares counted from it can differ by up to 0.2 points |
| `twins_exact.csv` | every test image of the earlier split (in-split and held-out) with its closest training image over all four releases: `best_corr`, `train_image`, `train_dataset`, and the number of training images at r >= 0.95 and r >= 0.99. The `labelled_` columns repeat this over labelled training images only |
| `image_matches.csv.gz` | for every image of nine image sets, its closest image in each other set and their correlation (gzip, read it with `pandas.read_csv`) |
| `within_matches.csv` | the closest other image inside the same set, and the closest image of another recording |
| `time_matches.csv` | for every recording time in the file names, the closest recording time in each other release and the gap in seconds |
| `OVERLAP_REPORT.md` | the summary of the comparison |

## runs/

The stored results of the training machine, in the layout the scripts write. Model names are the experiment names of `scripts/run.py --list`. `main` is DescentNet, `abl_*` its ablations, `seg_*`, `lmk_*` and `joint_*` the re-implemented methods, `lodo_*` DescentNet trained without one release, and `@1` or `@2` marks a second or third training seed.

| File | Contents |
|---|---|
| `eval/per_image.csv` | every model on every in-split test image of the earlier split: `dice`, `iou`, `bf1`, `hd95_px`, `mre_mm` and the number of valid landmarks |
| `eval/per_landmark.csv` | the error of each landmark |
| `eval/summary*.csv`, `eval/report.md` | means per model and per release, with paired Wilcoxon tests against DescentNet |
| `eval_iugc_test/` | the same for the 501 held-out IUGC 2025 test images (landmarks) |
| `aggregate/` | the metrics written during training, per experiment |
| `seed42/`, `seed1/`, `seed2/` | `metrics.json` of every run |
| `logs/` | the training logs |

HD95 in `release/runs/` (`hd95_px`, `hd95_mm`) was computed from every pixel inside the masks, the definition that Finding 4 compares against. The paper reports HD95 on the mask outlines, which is what `scripts/evaluate.py` computes. The outline values of these runs are in `tables_out/` (per model and per release) and, per image, in `audit_out/step4/coverage_per_image.csv` and `audit_out/step5/probes_per_image.csv` (column `hd95_outline_px`). The mm columns multiply pixels by the spacing the code assumes and are not physical distances (see [docs/DATA.md](../docs/DATA.md)).

Three more folders hold the `metrics.json` of runs the findings compare with. `runs_stale_batchnorm/` holds the 17 baselines whose averaged weights kept stale BatchNorm statistics (Sections 6.4 and S4.4), `runs_original_landmark_order/` the models trained on the landmark files as they come, with the mixed order (Finding 2, with SimCC-style and TokenPose-style in `broken_baselines/`), and `runs_other_splits/` DescentNet trained on two other random splits, also with the landmark files as they come. `scripts/train_paper.py` can repeat each of these runs.

## tables_out/

HD95 on the mask outlines for every model, overall (`hd95_by_model`) and per release (`hd95_by_dataset`), next to the earlier all-pixel value. Written by `scripts/hd95_tables.py`. `seg_clean_subsets.csv` has the Dice of every mask model on the in-split images with and without a duplicate in training, per release, from `analysis/clean_subset.py`.

## audit_out/

What the audit steps wrote (`audit/README.md`), one folder per step. Each folder has a report (`STEPn_REPORT.md` or a Markdown file per part) and the per-image tables.

| Folder | Per-image tables |
|---|---|
| `step3/` | `aop_per_image.csv` (AoP and landmark error of four models), `bn_same_weights_per_image.csv` (averaged against raw copy of the 17 BatchNorm-bug baselines) |
| `step4/` | `coverage_per_image.csv` (symphysis and head coverage, outline HD95), `blind_per_image.csv` (DescentNet without the dataset label), `seeds_aop_per_image.csv` (DescentNet trained on other splits), `twins_exact.csv` |
| `step5/` | `aop/<model>.csv` (AoP and landmark error of the landmark models), `probes_per_image.csv` (DescentNet with one part switched off at test time), `iugc_test_sizes.csv`, `aop_summary.csv` |
| `step6/` | `BENCHMARK_SPLIT.md` (the split itself is in `split/`) |
| `step9/` | `cam_rho_per_image.csv`, `cam_rho_summary.csv` (Grad-CAM against random-weight copies) |
| `step10/` | `A_decoders_per_image.csv`, `A_heatmap_stats.csv`, `B_robustness_per_image.csv`, `C_mask_thresholds_per_image.csv`, `D_gallery_values.csv`, `E_cpu_timing.csv` |

## paper_tables/

The tables of the paper and the supplement as printed, one CSV per table (`table_5.csv`, `table_S16.csv`), with the second parts of Tables 7, S15, S30 and S36 in `table_7b.csv`, `table_S15b.csv`, `table_S30b.csv` and `table_S36b.csv`. `analysis/paper_tables.py` computes the numeric tables from the files above and compares every number with these. Tables 1, 2, 13, S9 and S37 hold text and counts read from papers and are not computed.

## patients_and_cutoff/

Output of `analysis/patients_and_cutoff.py`: `patients.csv` (patients in both parts of each split), `dice_gap_patients.csv` (the Dice gap between the splits with and without patients in training), `own_test_patients.csv`, `cutoff.csv` (sensitivity and specificity at 120 degrees under each split), `spread.csv` and `causes.csv` (spread of the AoP error and what causes the errors above 20 degrees).

## review_checks/

Smaller checks behind single statements of the paper, all rebuilt from released files.

| File | Contents | Script |
|---|---|---|
| `untouched_images.csv` | landmark error of DescentNet and the 12 re-implemented landmark networks on the 501 held-out images, on the 388 that entered the earlier training part without labels and on the 113 that did not | `analysis/evidence_checks.py` |
| `largest_group.csv` | the largest merged group of the de-duplicated split at three thresholds, with the recording groups of the split and with every IUGC 2025 image as a group of its own | `analysis/evidence_checks.py` |
| `gain_by_release.csv` | Dice of the 39 mask models on in-split images with and without a duplicate, per release | `analysis/evidence_checks.py` |
| `symphysis_ends.csv` | share of held-out images with a symphysis end more than a quarter of the symphysis length from the truth, per run | `analysis/evidence_checks.py` |
| `cdfr_label_order.csv` | landmark error of DescentNet with and without CDFR (A1) on the label files as shipped and in one order, three seeds | `analysis/evidence_checks.py` |
| `release_removed.csv` | Dice and landmark error of DescentNet and of the ablations D1 to D3, which leave a release out of training, on test images with and without a duplicate in MF-Video | `analysis/evidence_checks.py` |
| `gpu_time.csv` | minutes per training epoch on one T4 GPU | `analysis/gpu_time.py` |
| `agreement_deduplicated.csv` | agreement of the AoP for the networks trained on the de-duplicated split | `analysis/agreement_deduplicated.py` |
| the other files | recording times, merged groups, zoom and wide-angle checks over all runs | `analysis/review_checks.py` |

## single_run/

The comparisons of the two splits and every training run by itself. The three scripts read `retraining/`, `zoom_range/` and `split/`.

| File | Contents | Script |
|---|---|---|
| `three_run_means.csv` | mean and SD of the three runs of each network under both splits, and their difference with its 95% interval (Table 8) | `analysis/three_run_means.py` |
| `dice_gap_three_runs.csv` | the Dice gap between the splits by release, similarity and patient, averaged over the three runs (Table S34) | `analysis/three_run_means.py` |
| `unseen_three_runs.csv` | the landmark gap on the 113 held-out images that no training part contains | `analysis/three_run_means.py` |
| `final_test_part.csv`, `final_test_part_zoom.csv` | scores on the 2,497 test images that remain, and on the strict set without images at 0.90 <= r < 0.95 (Tables S15, S23 and S33) | `analysis/final_test_part.py` |
| `split_comparison.csv` | the runs with seed 42 under both splits (Table S32) | `analysis/single_run.py` |
| `every_run.csv`, `angle_every_run.csv`, `zoom_every_run.csv` | each training run by itself (Tables S15, S28 and S22). `dice_own` and `px_own` of the de-duplicated split refer to all 2,830 images | `analysis/single_run.py` |
| `split_difference_every_seed.csv` | the 24 pairs of runs with the same seed, which allow 39 comparisons | `analysis/single_run.py` |
| `dice_gap.csv`, `own_test.csv`, `batches.csv`, `cutoff_every_seed.csv`, `zoom_pairs.csv`, `runs_averaged.csv` | the Dice gap and each split's own test (all 2,830 images) in the runs with seed 42, the landmark gap in each batch of the held-out images, the 120 degree cut-off, and averages over runs that the text quotes | `analysis/single_run.py` |
