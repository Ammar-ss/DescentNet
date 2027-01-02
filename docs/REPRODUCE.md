# Reproducing the paper

Every number of the paper comes from the files in `release/`, and every file there comes from a script in this
repository. `reproduce.py` runs these scripts in order. This page says what each stage does and goes from every table,
figure and finding to its script and its file.

## The stages

| Stage | What runs | Needs | Result |
|---|---|---|---|
| `data` | `scripts/get_data.py`, `kaggle/check_data.py` | internet, about 12 GB of disk | `../data/`, `cache/` |
| `train` | `scripts/train_paper.py`, all runs of `configs/paper_runs.csv` | NVIDIA GPU, mamba-ssm | `runs/`, `runs_*/`, `retraining/`, `zoom_range/` |
| `evaluate` | `scripts/aggregate.py`, `scripts/evaluate.py` (in-split test), `scripts/evaluate_iugc_test.py` (the 501 held-out images) | the trained networks | `runs/eval/`, `runs/eval_iugc_test/` |
| `audit` | `audit/step2.py` to `step10.py`, `leak_check.py`, `left_out_release.py`, `altered_copies.py`, `second_measure.py`, `challenge_set.py`, `image_shape.py`, `label_angles.py`, `squeeze_test.py`, `tangent_from_mask.py`, `scripts/explain.py`, `analysis/cost.py` | the images and the trained networks | `../descentnet_work/out/` |
| `collect` | `scripts/collect_results.py`, `scripts/hd95_tables.py` | the four stages above | `rebuilt/release/` |
| `analyse` | `analysis/`, `figures/make_plot_data.py`, `scripts/zoom_range.py`, `scripts/zoom_change.py` | the results only | `rebuilt/release/`, `rebuilt/figures/plot_data/` |
| `tables` | `analysis/paper_tables.py` | the results only | `rebuilt/tables/` |
| `figures` | `figures/` | the results, and the images for the figures that show them | `rebuilt/figures/out/` |

```bash
python3 reproduce.py
```

runs the last three stages on the stored results in `release/`. It then checks 80 files of the analysis against the stored ones
and 5,768 numbers of 45 tables against the printed tables in `release/paper_tables/`.

```bash
python3 reproduce.py --all --gpus 0,1
```

runs all eight. Single stages can be named, for example after a change in the audit:

```bash
python3 reproduce.py --stages audit,collect,analyse,tables,figures
```

If a part could not run, its numbers are missing in the tables. `--fill` takes them from `release/`.

Tables 1, 2 and S9 (published methods and releases) and Tables 13 and S37 (text) hold no computed results and are not rebuilt.

## The training runs

`configs/paper_runs.csv` has one line per run, with the folder it is written to, the network, the seed and the settings. The 12 runs on the MICCAI 2023 challenge images (Finding 1, Tables 10 and S36) are separate, because they predict two masks and use splits of their own. They come from `scripts/random_split.py`, which the Kaggle notebooks S1 and S2 run ([KAGGLE.md](KAGGLE.md#a-split-by-image)), and `reproduce.py --all` does not train them.

| Group | Runs | What it is | Settings that differ from the default |
|---|---:|---|---|
| `main` | 54 | the 25 compared networks, the 21 ablations, four runs that leave one release out, and four further seeds | none |
| `splits` | 45 | both splits, three seeds each, and the same-size control (Finding 1, Tables 8 and S15) | `DN_SPLIT=benchmark` or `paper`, `DN_TRAIN_MATCH` for the control |
| `true_shape` | 12 | A4 and PHD-Net-style on the de-duplicated split with the width of every frame restored, three seeds each on cropped and on padded frames (Finding 3, Tables 11 and S31) | `DN_SPLIT=benchmark`, `DN_SHAPE=crop` or `pad` |
| `without_mfvideo` | 8 | A4 and the nnU-Net-style network without MF-Video, three seeds each, and seeds 1 and 2 of ablation D3 (Finding 1, Tables 7 and S35) | `DN_LEAVE_OUT=mfv` for the first six, none for D3 |
| `shipped_order` | 42 | the same networks on the landmark files as shipped (Finding 2) | `DN_LANDMARK_ORDER=shipped` |
| `other_splits` | 2 | DescentNet on two other splits of the same images | `DN_LANDMARK_ORDER=shipped`, `DN_SPLIT_SEED` |
| `stale_batchnorm` | 17 | averaged weights that kept the BatchNorm statistics of the untrained network (Sections 6.4 and S4.4) | `DN_LANDMARK_ORDER=shipped`, `DN_STALE_BN=1` |
| `second_softmax` | 2 | SimCC-style and TokenPose-style before their output was corrected (Section S4.4) | `DN_LANDMARK_ORDER=shipped`, `DN_PROB_HEATMAPS=1` |

The last four groups repeat earlier states of our own pipeline. The paper reports them because their size matters, except `other_splits`, an earlier check that is not in it. The settings exist for these runs only.

```bash
python scripts/train_paper.py --gpus 0 --groups main
```

trains one group, and `--only main --seeds 42` one network. The networks of the paper were trained with PyTorch 2.4 and mamba-ssm 2.2.4
(`requirements-lock.txt`), the groups `splits`, `true_shape` and `without_mfvideo` on Kaggle with the notebooks of [KAGGLE.md](KAGGLE.md). GPU training is not deterministic, so new runs
differ from the stored ones by about as much as two seeds differ (Table S15).

## With the released weights

`python3 scripts/weights.py get` brings the four networks analysed in detail. More runs are on the Releases page as single files (`get --list`), and the scripts do not train a run again whose weights are in its folder.

| Weights | Command | What they let you repeat without training |
|---|---|---|
| four networks, seed 42 | `python3 scripts/weights.py get` | `python3 reproduce.py --all --released-weights` |
| stale BatchNorm, two other splits | `python3 scripts/weights.py get --groups stale_batchnorm,other_splits` | the parts `bn` of `audit/step3.py` and `seeds` of `audit/step4.py`, which `reproduce.py --released-weights` runs when these files are there |
| both splits (Finding 1) and the true shape (Finding 3) | `python3 scripts/weights.py get --groups splits,true_shape` | `python3 scripts/train_paper.py --groups splits,true_shape --gpus 0`, which then only scores them. Compare `retraining/eval/<run>/per_image.csv` with the same file in `release/retraining/*.zip` and `release/shape/true_shape/*.zip`. `python3 audit/squeeze_test.py --runs . --out OUT` scores the first group on squeezed test images, without a GPU |

A run whose weights are not on the page is trained again by the same command.

## What has been tested

- `python3 reproduce.py` runs from this repository and gives every stored file and every printed number again.
- The tests cover the models, the resume of a stopped run, the settings above, the metrics, the split and the download script with made-up files.
- With the real data, the loader finds every image of both splits, `audit/step6.py` gives the released split again line by line, and the searches of `leak_check.py`, `altered_copies.py` and `left_out_release.py` give the stored results again, up to the last digit of some correlations.
- The released weights give the stored scores again on the test images that were tried (up to 36 per network, largest difference 0.0001 in Dice and 0.00004 pixels in landmark error).
- The stages `train` to `collect` were run on a small set of made-up images with the real label files. This tests that the steps fit together and not the scores. The later searches in the stage `audit` need the full data and were left out there. `challenge_set.py`, `image_shape.py` and `label_angles.py` were run on the full data, whereas `squeeze_test.py --runs` was tested only on random weights and made-up images. The stored results of that script come from one call per network.
- `scripts/random_split.py` and its Kaggle runner were tested on drawn images without a GPU, and the 12 stored runs come from them. Their splits were drawn from the full data.
- The scores in `release/` come from the original runs. None of them has been trained a second time from this repository.

## Main paper

| Paper | Script | Numbers in |
|---|---|---|
| What an AoP is (Fig. 1) | `figures/make_aop_figure.py` | |
| The problems at a glance (Fig. 2) | `figures/make_graphs.py` | `figures/plot_data/`, `release/single_run/` |
| Published methods, releases (Tables 1 and 2) | read from the papers by hand | `release/paper_tables/` |
| Overlap between the releases (Fig. 3) | `audit/step2.py --only overlap`, `figures/make_graphs.py` | `release/overlap/` |
| De-duplicated split (Fig. 4, Tables 3 and 4) | `audit/step6.py`, `analysis/split_lists.py` (the 333 images set aside) | `release/split/` |
| Landmark convention (Section 3.5, Eq. 2) | `scripts/check_aop.py` | [release/LANDMARK_CONVENTION.md](../release/LANDMARK_CONVENTION.md) |
| Comparison of the networks (Table 5) | `scripts/evaluate.py`, `scripts/evaluate_iugc_test.py`, `scripts/hd95_tables.py`, `audit/step5.py` (AoP) | `release/runs/`, `release/tables_out/`, `release/audit_out/step5/` |
| Ablations (Table 6) | as above, and `analysis/extra_analyses.py` | `release/runs/` |
| Checklist (Table 13) | text, each number from the row of its finding below | [BENCHMARK.md](BENCHMARK.md#checks-for-studies-on-these-datasets) |
| Figures with ultrasound images | see [figures/README.md](../figures/README.md) | |

## The five findings

| Finding | Run | Numbers in |
|---|---|---|
| **1. Shared images raise the score of every network** | | |
| images with and without a duplicate (Fig. 7, Tables 5 and S3) | `audit/step4.py` (twins), `analysis/clean_subset.py`, `analysis/extra_analyses.py`, `analysis/evidence_checks.py` | `release/overlap/twins_exact.csv`, `release/review_checks/gain_by_release.csv` |
| training without the source of the duplicates (Table 7) | `python3 -I analysis/without_mfvideo.py` (three networks, every run), `python3 -I analysis/evidence_checks.py . release/retraining OUT` (ablations D1 to D3) | `release/without_mfvideo/`, `release/review_checks/release_removed.csv` |
| training on both splits (Table 8) | `python3 -I analysis/three_run_means.py . release/retraining OUT`, `analysis/single_run.py` (each run by itself) | `release/single_run/`, `release/retraining/` |
| a whole release left out (Table S2) | `python3 -I audit/left_out_release.py THUMBS.npz release/split/paper_split.csv OUT.csv` | `release/left_out_release/overlap.csv`, `release/runs/seed42/lodo_*/metrics.json` |
| the splits of published methods (Table 9) | `python3 audit/challenge_set.py THUMBS.npz release/split OUT` | `release/challenge/` |
| a split by image against patients kept apart (Tables 10 and S36) | `scripts/random_split.py`, `python analysis/split_by_image.py` | `release/random_split/` |
| cropped, shifted or mirrored copies, other measures (Tables S5 and S6) | `audit/altered_copies.py`, `audit/second_measure.py`, `analysis/second_measure_effect.py`, `analysis/altered_copies_common.py` | `release/altered_copies/`, `release/second_measure/` |
| patients on both sides of a split (Table S34) | `analysis/three_run_means.py`, `analysis/patients_and_cutoff.py` | `release/single_run/dice_gap_three_runs.csv`, `release/patients_and_cutoff/`, `release/split/jnu_ifm_patients.csv` |
| **2. Mixed landmark orders teach a network two positions for one point** | | |
| 31 models trained on both versions of the label files (Fig. 2c) | `scripts/train_paper.py --groups shipped_order`, `figures/make_plot_data.py` | `release/runs_original_landmark_order/`, `figures/plot_data/old_vs_harmonised_labels.csv` |
| nine networks on the held-out images (Table S20) | `python3 analysis/held_out_orders.py` | `release/shape/first_runs_points.csv.gz` |
| CDFR under both orders | `analysis/evidence_checks.py` | `release/review_checks/cdfr_label_order.csv` |
| **3. Squeezed images change the angle and the error** | | |
| which images are squeezed (Fig. 8, Table S10) | `audit/image_shape.py` | `release/shape/image_shape.csv` |
| the angles with the width restored (Tables S11 and S26) | `audit/label_angles.py` | `release/shape/labels_shape.csv` |
| test images at other widths (Tables 11 and S30) | `audit/squeeze_test.py` | `release/shape/squeeze_runs.csv`, `squeeze_points.csv.gz` |
| training in the true shape (Fig. 9, Tables 11, S30 and S31) | `scripts/train_paper.py --groups true_shape`, `scripts/shape_eval.py`, `scripts/shape_table.py`, `analysis/crop_dice.py` | `release/shape/true_shape/` |
| **4. Common mask scores hide errors** | | |
| merged masks (Fig. 10 and Figs. S4 to S6) | `audit/step3.py` (masks), `audit/step4.py` (coverage), `audit/step10.py` (part C) | `release/audit_out/step3/mask_values.csv`, `release/audit_out/step4/coverage_per_image.csv`, `release/audit_out/step10/C_mask_thresholds_per_image.csv` |
| the code behind HD95 (Fig. S7, Table S16) | `scripts/hd95_tables.py`, `tests/test_hd95.py` | `release/tables_out/` |
| **5. The mean AoP error hides a bias at wide angles** | | |
| four networks (Fig. 11, Table 12) | `audit/step5.py` (aop), `analysis/extra_analyses.py figures/plot_data out` | `release/audit_out/step5/aop/` |
| the networks trained on the de-duplicated split (Table 12) | `python3 -I analysis/agreement_deduplicated.py release/retraining release/outline_reading/per_image.csv OUT.csv` | `release/review_checks/agreement_deduplicated.csv` |
| all 44 training runs (Table S28) | `analysis/single_run.py`, `scripts/shape_table.py`, `analysis/paper_tables.py` (the five runs without MF-Video) | `release/single_run/angle_every_run.csv`, `release/shape/true_shape/shape_runs.csv`, `release/without_mfvideo/` |
| other readings of the heatmap and the head point from the mask (Tables S24 and S25, Figs. S9 and S11) | `audit/step10.py` (part A), `audit/tangent_from_mask.py`, `figures/make_outline_figure.py` | `release/audit_out/step10/A_decoders_per_image.csv`, `release/outline_reading/` |

## Errors in our own pipeline and further tests (Section 6.4)

| Check | Run | Numbers in |
|---|---|---|
| Held-out images that entered training without labels (Table S14) | `analysis/evidence_checks.py` | `release/review_checks/untouched_images.csv` |
| Averaged weights with stale BatchNorm statistics (Section S4.4, Fig. S7) | `scripts/train_paper.py --groups stale_batchnorm`, `audit/step3.py` (bn) | `release/audit_out/step3/bn_same_weights_per_image.csv`, `release/runs_stale_batchnorm/` |
| Baselines whose heatmaps went through a second softmax, SimCC-style and TokenPose-style (Section S4.4) | `scripts/train_paper.py --groups second_softmax` | `release/runs_original_landmark_order/broken_baselines/` |
| Scores without the domain label, the pixel size and other test-time probes (Section S4.3, Table S19) | `audit/step4.py` (blind), `audit/step5.py` (probes), `audit/dataset_header_check.py` | `release/audit_out/step4/blind_per_image.csv`, `release/audit_out/step5/probes_per_image.csv` |
| Degraded images and zoom (Tables S21 to S23, Fig. S8) | `audit/step10.py` (part B), `scripts/zoom_range.py`, `scripts/zoom_change.py`, `analysis/final_test_part.py` | `release/audit_out/step10/B_robustness_per_image.csv`, `release/zoom_range/`, `release/single_run/` |
| Minutes per training epoch on one T4 GPU (Section S3.3) | `python3 -I analysis/gpu_time.py release/retraining OUT.csv` | `release/review_checks/gpu_time.csv` |

The checks of explanation maps (`scripts/explain.py`, `audit/step8.py`, `audit/step9.py`, `release/explain/`) are not in the paper.

## Supplement

`OUT` is any folder to write to. `analysis/paper_tables.py` puts the numbers of all these files into the printed tables. The commands need only this repository, except those of `audit/` and `scripts/explain.py`, which also need the
images and the trained weights.

| Table | Content | Script | Numbers in |
|---|---|---|---|
| S1 | overlap between the releases | `audit/step2.py --only overlap` | `release/overlap/duplicate_share_percent.csv` |
| S2 | tests on a release left out of training | `audit/left_out_release.py` (overlap), `scripts/launch.py` (runs) | `release/left_out_release/overlap.csv`, `release/runs/seed42/lodo_*/metrics.json` |
| S3 | the duplicate effect at ten thresholds | `python3 -I analysis/extra_analyses.py figures/plot_data OUT` | `OUT/twin_threshold.csv` |
| S4 | the correlation on pairs of known origin | `audit/leak_check.py` | `release/audit_out/leak_check/known_pairs.csv` |
| S5 | crops, shifts and mirroring undone | `audit/altered_copies.py` | `release/altered_copies/summary.csv`, `deduplicated_split_test.csv` |
| S6 | perceptual hash and ResNet-50 features | `audit/second_measure.py`, `analysis/second_measure_effect.py` | `release/second_measure/summary.csv`, `effect.csv`, `dedup_test.csv` |
| S7, S8 | recording times, merged groups | `python3 -I analysis/review_checks.py . release/retraining OUT`, `analysis/evidence_checks.py` (largest group) | `release/review_checks/times.csv`, `groups.csv`, `largest_group.csv` |
| S9 | the 23 published methods (also Table 1) | read from the papers by hand | `release/paper_tables/table_S9.csv` |
| S10, S11 | the shape of the images and the angles with the width restored | `audit/image_shape.py`, `audit/label_angles.py` | `release/shape/image_shape.csv`, `labels_shape.csv` |
| S12 | the authors' code | `analysis/official_params.py` | [`official_code.csv`](official_code.csv) |
| S13 | cost of the networks and the ablations | `python analysis/cost.py . audit/cpu_mamba cost.csv` | `figures/plot_data/cost.csv` |
| S14 | the 388 images that entered training without labels | `python3 -I analysis/evidence_checks.py . release/retraining OUT` | `release/review_checks/untouched_images.csv`, and `release/runs/eval_iugc_test/per_image.csv` for A4 |
| S15 | every training run by itself | `analysis/single_run.py`, `analysis/final_test_part.py` (own test part) | `release/single_run/every_run.csv`, `final_test_part.csv` |
| S16 | every model on the in-split and the held-out test | `scripts/evaluate.py`, `scripts/hd95_tables.py` | `release/runs/`, `release/tables_out/` |
| S17, S18 | all ablations, equivalence | `analysis/extra_analyses.py` | `OUT/equivalence.csv`, `figures/plot_data/ablations.csv` |
| S19 | parts of DescentNet switched off at test time | `audit/step5.py` (probes) | `release/audit_out/step5/probes_per_image.csv` |
| S20 | landmark orders on the held-out images | `analysis/held_out_orders.py` | `release/shape/first_runs_points.csv.gz` |
| S21 | degraded images | `audit/step10.py` (part B) | `release/audit_out/step10/B_robustness_per_image.csv` |
| S22, S23 | zoom, every run | `analysis/single_run.py`, `analysis/final_test_part.py` | `release/single_run/zoom_every_run.csv`, `final_test_part_zoom.csv` |
| S24 | five ways to read a heatmap | `audit/step10.py` (part A) | `release/audit_out/step10/A_decoders_per_image.csv` |
| S25 | the head point from the predicted mask | `audit/tangent_from_mask.py`, `analysis/outline_failures.py` | `release/outline_reading/` |
| S26 | the angles of the training images | `audit/label_angles.py` | `release/shape/labels_shape.csv` |
| S27 | correction of the angle across batches | `python3 -I analysis/review_checks.py . release/retraining OUT` | `release/review_checks/recal.csv` |
| S28 | the angle in all 44 runs | `analysis/single_run.py`, `analysis/paper_tables.py` | `release/single_run/angle_every_run.csv`, `release/shape/true_shape/`, `release/without_mfvideo/` |
| S29 | spread and causes of the AoP error | `analysis/patients_and_cutoff.py` | `release/patients_and_cutoff/causes.csv` |
| S30, S31 | squeezed test images and training in the true shape, every run | `audit/squeeze_test.py`, `scripts/shape_table.py` | `release/shape/squeeze_runs.csv`, `release/shape/true_shape/` |
| S32 | both splits, the runs with seed 42 | `analysis/single_run.py` | `release/single_run/split_comparison.csv` |
| S33 | each split's own test part | `analysis/final_test_part.py` | `release/single_run/final_test_part.csv` |
| S34 | the Dice gap between the splits by release, similarity and patient | `analysis/three_run_means.py` | `release/single_run/dice_gap_three_runs.csv` |
| S35 | training without MF-Video, every run | `analysis/without_mfvideo.py` | `release/without_mfvideo/every_run.csv` |
| S36 | the split by image, every draw | `analysis/split_by_image.py` | `release/random_split/` |
| S37 | strength of the evidence | text | |

| Figure | Content | Script |
|---|---|---|
| S1 | image pairs at three levels of correlation | `audit/dataset_overlap_audit.py`, `figures/make_supp_panels.py` |
| S2, S3 | the modules, from heatmaps to the AoP | draw.io sources in `figures/drawio/` |
| S4, S6 to S9 | missed symphyses, threshold, code errors, zoom, heatmap reading | `figures/make_graphs.py` |
| S5, S10 | maps of masks and landmarks | `audit/step8.py` |
| S11 | the head point from the mask | `figures/make_outline_figure.py` |
| S12 | frames in their true shape, padded | `figures/make_true_shape_figure.py` |
| S13, S14 | random held-out and in-split images | `audit/step10.py` (part D), `figures/make_supp_panels.py` |
