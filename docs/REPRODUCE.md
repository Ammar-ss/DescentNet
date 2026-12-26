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
| `audit` | `audit/step2.py` to `step10.py`, `leak_check.py`, `left_out_release.py`, `altered_copies.py`, `second_measure.py`, `tangent_from_mask.py`, `scripts/explain.py`, `analysis/cost.py` | the images and the trained networks | `../descentnet_work/out/` |
| `collect` | `scripts/collect_results.py`, `scripts/hd95_tables.py` | the four stages above | `rebuilt/release/` |
| `analyse` | `analysis/`, `figures/make_plot_data.py`, `scripts/zoom_range.py`, `scripts/zoom_change.py` | the results only | `rebuilt/release/`, `rebuilt/figures/plot_data/` |
| `tables` | `analysis/paper_tables.py` | the results only | `rebuilt/tables/` |
| `figures` | `figures/` | the results, and the images for the figures that show them | `rebuilt/figures/out/` |

```bash
python3 reproduce.py
```

runs the last three stages on the stored results in `release/`. It then checks 69 files of the analysis against the stored ones
and 4,018 numbers of 33 tables against the printed tables in `release/paper_tables/`.

```bash
python3 reproduce.py --all --gpus 0,1
```

runs all eight. Single stages can be named, for example after a change in the audit:

```bash
python3 reproduce.py --stages audit,collect,analyse,tables,figures
```

If a part could not run, its numbers are missing in the tables. `--fill` takes them from `release/`.

Tables I, II and S9 (published methods and releases) and Tables VIII and IX (text) hold no computed results and are not rebuilt.

## The training runs

`configs/paper_runs.csv` has one line per run, with the folder it is written to, the network, the seed and the settings.

| Group | Runs | What it is | Settings that differ from the default |
|---|---:|---|---|
| `main` | 54 | the 25 compared networks, the 21 ablations, four runs that leave one release out, and four further seeds | none |
| `splits` | 45 | both splits, three seeds each, and the same-size control (Finding 2, Tables VI and S13) | `DN_SPLIT=benchmark` or `paper`, `DN_TRAIN_MATCH` for the control |
| `shipped_order` | 42 | the same networks on the landmark files as shipped (Finding 3) | `DN_LANDMARK_ORDER=shipped` |
| `other_splits` | 2 | DescentNet on two other splits of the same images | `DN_LANDMARK_ORDER=shipped`, `DN_SPLIT_SEED` |
| `stale_batchnorm` | 17 | averaged weights that kept the BatchNorm statistics of the untrained network (Section VI-D) | `DN_LANDMARK_ORDER=shipped`, `DN_STALE_BN=1` |
| `second_softmax` | 2 | SimCC-style and TokenPose-style before their output was corrected (Section S4.D) | `DN_LANDMARK_ORDER=shipped`, `DN_PROB_HEATMAPS=1` |

The last four groups repeat earlier states of our own pipeline, which the paper reports because their size matters. The settings exist for these runs only.

```bash
python scripts/train_paper.py --gpus 0 --groups main
```

trains one group, and `--only main --seeds 42` one network. The networks of the paper were trained with PyTorch 2.4 and mamba-ssm 2.2.4
(`requirements-lock.txt`), the group `splits` on Kaggle with the notebooks of [KAGGLE.md](KAGGLE.md). GPU training is not deterministic, so new runs
differ from the stored ones by about as much as two seeds differ (Table S13).

## With the released weights

`python3 scripts/weights.py get` brings the four networks analysed in detail. More runs are on the Releases page as single files (`get --list`), and the scripts do not train a run again whose weights are in its folder.

| Weights | Command | What they let you repeat without training |
|---|---|---|
| four networks, seed 42 | `python3 scripts/weights.py get` | `python3 reproduce.py --all --released-weights` |
| stale BatchNorm, two other splits | `python3 scripts/weights.py get --groups stale_batchnorm,other_splits` | the parts `bn` of `audit/step3.py` and `seeds` of `audit/step4.py`, which `reproduce.py --released-weights` runs when these files are there |
| both splits (Finding 2) | `python3 scripts/weights.py get --groups splits` | `python3 scripts/train_paper.py --groups splits --gpus 0`, which then only scores them. Compare `retraining/eval/<run>/per_image.csv` with the same file in `release/retraining/*.zip` |

A run whose weights are not on the page is trained again by the same command.

## What has been tested

- `python3 reproduce.py` runs from this repository and gives every stored file and every printed number again.
- The tests cover the models, the resume of a stopped run, the settings above, the metrics, the split and the download script with made-up files.
- With the real data, the loader finds every image of both splits, `audit/step6.py` gives the released split again line by line, and the searches of `leak_check.py`, `altered_copies.py` and `left_out_release.py` give the stored results again, up to the last digit of some correlations.
- The released weights give the stored scores again on the test images that were tried (up to 36 per network, largest difference 0.0001 in Dice and 0.00004 pixels in landmark error).
- The stages `train` to `collect` were run on a small set of made-up images with the real label files. This tests that the steps fit together and not the scores. The later searches in the stage `audit` need the full data and were left out there.
- The scores in `release/` come from the original runs. The 162 runs have not been trained a second time from this repository.

## Main paper

| Paper | Script | Numbers in |
|---|---|---|
| Overlap between the releases (Fig. 3) | `audit/step2.py --only overlap`, `figures/make_graphs.py` | `release/overlap/` |
| De-duplicated split (Fig. 4, Table III) | `audit/step6.py` | `release/split/` |
| Landmark convention (Fig. 1, Eq. 2) | `scripts/check_aop.py` | [release/LANDMARK_CONVENTION.md](../release/LANDMARK_CONVENTION.md) |
| Comparison with 24 methods (Table V) | `scripts/evaluate.py`, `scripts/evaluate_iugc_test.py`, `scripts/hd95_tables.py`, `analysis/clean_subset.py`, `audit/step5.py` (AoP), `analysis/cost.py` | `release/runs/`, `release/tables_out/`, `release/audit_out/step5/` |
| Ablations (Table VII) | as above, and `analysis/per_dataset.py` | `release/runs/` |
| Degraded images | `audit/step10.py` (part B), `analysis/step10_stats.py` | `release/audit_out/step10/B_robustness_per_image.csv` |
| Figures with ultrasound images | see [figures/README.md](../figures/README.md) | |
| Graphs (Figs. 2, 3, 6 and 10, and those of the supplement) | `figures/make_graphs.py` | `figures/plot_data/`, `release/single_run/` |
| Training on both splits, one run per network (Table VI), and every training run by itself (supplement) | `python3 -I analysis/single_run.py . release/retraining OUT` | `release/single_run/` |
| The same comparison averaged over seeds | `scripts/compare_protocols.py` | `release/retraining/` |
| Recording times, merged groups, zoom and wide-angle checks over all runs | `python3 -I analysis/review_checks.py . release/retraining OUT` | `release/review_checks/` |
| Patients on both sides of a split, the 120 degree cut-off under each split, spread and causes of the AoP error | `python3 -I analysis/patients_and_cutoff.py . release/retraining OUT` | `release/patients_and_cutoff/`, `release/split/jnu_ifm_patients.csv`, `release/split/test_same_patient.csv` |
| Zooms outside the training range of the scale augmentation | `python3 scripts/zoom_change.py --results release/zoom_range/results --out OUT` | `release/zoom_range/` |
| Shared images by perceptual hash and ResNet-50 features | `audit/second_measure.py` (on the thumbnails of step 6), then `python3 -I analysis/second_measure_effect.py . release/second_measure OUT` | `release/second_measure/` |
| Reach of the two pipeline errors, the largest merged group, the duplicate gain per release, misplaced symphysis ends, CDFR under mixed landmark orders, scores without the release that holds the duplicates (Finding 1, Table S29) | `python3 -I analysis/evidence_checks.py . release/retraining OUT` | `release/review_checks/` (`untouched_images.csv`, `largest_group.csv`, `gain_by_release.csv`, `symphysis_ends.csv`, `cdfr_label_order.csv`, `release_removed.csv`) |
| Minutes per training epoch on one T4 GPU | `python3 -I analysis/gpu_time.py release/retraining OUT.csv` | `release/review_checks/gpu_time.csv` |

## The eight findings

| Finding | Run | Numbers in |
|---|---|---|
| **In the datasets** | | |
| 1. Every network scores higher on images with a duplicate in training | `audit/step4.py` (twins), then `analysis/clean_subset.py release/runs/eval/per_image.csv release/overlap/twins_exact.csv out` | `release/overlap/twins_exact.csv` |
| 1, with a whole dataset left out of training | `python3 -I audit/left_out_release.py THUMBS.npz release/split/paper_split.csv OUT.csv` | `release/left_out_release/overlap.csv`, `release/runs/seed42/lodo_*/metrics.json` |
| 1, copies that were cropped, shifted or mirrored | `python3 audit/altered_copies.py THUMBS.npz release/split OUT DATA` | `release/altered_copies/` |
| 1, the same search on the 156 common mask images | `python3 -I analysis/altered_copies_common.py . release/retraining OUT.csv` | `release/altered_copies/common_masks.csv` |
| 2. Networks trained without the duplicates score lower on the same images | `python3 -I analysis/single_run.py . release/retraining OUT` | `release/single_run/`, `release/retraining/` |
| 3. Mixed landmark orders | `scripts/train_paper.py --groups shipped_order`, `scripts/check_aop.py` | `release/runs_original_landmark_order/`, `figures/plot_data/old_vs_harmonised_labels.csv` |
| 4. The pixel-spacing input as a dataset identifier | `audit/dataset_header_check.py`, `audit/step5.py` (probes), `audit/step8.py` (encoder maps) | `release/audit_out/step5/probes_per_image.csv` |
| **In choices that the evaluation leaves open** | | |
| 5. Merged masks | `audit/step3.py` (masks), `audit/step4.py` (coverage), `audit/step10.py` (part C) | `release/audit_out/step3/mask_values.csv`, `release/audit_out/step4/coverage_per_image.csv`, `release/audit_out/step10/C_mask_thresholds_per_image.csv` |
| 6. The code behind HD95 | `scripts/hd95_tables.py`, `tests/test_hd95.py` | `release/tables_out/` |
| 7. The AoP error at wide angles | `audit/step5.py` (aop), `analysis/extra_analyses.py figures/plot_data out` | `release/audit_out/step5/aop/` |
| 7, for the networks trained on the de-duplicated split | `python3 -I analysis/agreement_deduplicated.py release/retraining release/outline_reading/per_image.csv OUT.csv` | `release/review_checks/agreement_deduplicated.csv` |
| 8. How a heatmap is read | `audit/step10.py` (part A), `analysis/step10_stats.py` | `release/audit_out/step10/A_decoders_per_image.csv` |
| 8, the head point from the predicted mask (Fig. 13) | `audit/tangent_from_mask.py`, `analysis/outline_failures.py`, `figures/make_outline_figure.py` | `release/outline_reading/` |
| Explanation maps (supplement) | `scripts/explain.py`, `audit/step8.py`, `audit/step9.py` | `release/explain/`, `release/audit_out/step9/` |

## Errors in our own pipeline and the domain label

| Check | Run | Numbers in |
|---|---|---|
| Averaged weights with stale BatchNorm statistics (Section VI-D) | `scripts/train_paper.py --groups stale_batchnorm`, `audit/step3.py` (bn) | `release/audit_out/step3/bn_same_weights_per_image.csv`, `release/runs_stale_batchnorm/` |
| Baselines whose heatmaps went through a second softmax, SimCC-style and TokenPose-style (Section S4.D) | `scripts/train_paper.py --groups second_softmax` | `release/runs_original_landmark_order/broken_baselines/` |
| Scores without the domain label (Section VI-E) | `audit/step4.py` (blind), `audit/step5.py` (probes) | `release/audit_out/step4/blind_per_image.csv` |

## Supplement

`OUT` is any folder to write to. `analysis/paper_tables.py` puts the numbers of all these files into the printed tables. The commands need only this repository, except those of `audit/` and `scripts/explain.py`, which also need the
images and the trained weights.

| Table | Content | Script | Numbers in |
|---|---|---|---|
| S1 | overlap between the releases | `audit/step2.py --only overlap` | `release/overlap/duplicate_share_percent.csv` |
| S2 | tests on a release left out of training | `audit/left_out_release.py` (overlap), `scripts/launch.py` (runs) | `release/left_out_release/overlap.csv`, `release/runs/seed42/lodo_*/metrics.json` |
| S3 | the duplicate effect at ten thresholds | `python3 -I analysis/extra_analyses.py figures/plot_data OUT` | `OUT/twin_threshold.csv` |
| S4 | the correlation on pairs of known origin | `audit/leak_check.py` | `release/audit_out/leak_check/known_pairs.csv` |
| S5 | crops, shifts and mirroring undone | `audit/altered_copies.py` | `release/altered_copies/summary.csv` |
| S6 | perceptual hash and ResNet-50 features | `audit/second_measure.py`, `analysis/second_measure_effect.py` | `release/second_measure/summary.csv`, `effect.csv` |
| S7, S8 | recording times, merged groups | `python3 -I analysis/review_checks.py . release/retraining OUT`, `analysis/evidence_checks.py` (largest group) | `release/review_checks/times.csv`, `groups.csv`, `largest_group.csv` |
| S9 | the 28 published methods (also Table I) | read from the papers by hand | `release/paper_tables/table_S9.csv` |
| S10 | the authors' code | `analysis/official_params.py` | [`official_code.csv`](official_code.csv) |
| S11 | cost of the networks and the ablations | `python analysis/cost.py . audit/cpu_mamba cost.csv` | `figures/plot_data/cost.csv` |
| S12 | the 388 images that entered training without labels | `python3 -I analysis/evidence_checks.py . release/retraining OUT` | `release/review_checks/untouched_images.csv`, and `release/runs/eval_iugc_test/per_image.csv` for A4 |
| S13 | every training run | `python3 -I analysis/single_run.py . release/retraining OUT` | `release/single_run/every_run.csv` |
| S14 | every model on both tests | `scripts/evaluate.py`, `scripts/evaluate_iugc_test.py`, `scripts/hd95_tables.py`, `analysis/clean_subset.py` | `release/runs/`, `release/tables_out/` |
| S15 | the 21 ablations | `python3 figures/make_plot_data.py . OUT`, and `extra_analyses.py` for the intervals | `figures/plot_data/ablations.csv`, `OUT/equivalence.csv` |
| S16 | equivalence of each ablation | `python3 -I analysis/extra_analyses.py figures/plot_data OUT` | `OUT/equivalence.csv` |
| S17 | the Dice gap by release, similarity and patient | `python3 -I analysis/single_run.py . release/retraining OUT` | `release/single_run/dice_gap.csv` (averaged over three runs in `release/review_checks/dice_gap.csv` and `release/patients_and_cutoff/dice_gap_patients.csv`) |
| S18 | test-time probes | `audit/step5.py`, `python3 figures/make_plot_data.py . OUT` | `release/audit_out/step5/probes_per_image.csv`, `figures/plot_data/probes_summary.csv` |
| S19 | degraded images | `audit/step10.py`, `python3 analysis/step10_stats.py release/audit_out/step10 OUT` | `OUT/step10_robustness.csv` |
| S20, S21 | zoom in every training run | `python3 -I analysis/single_run.py . release/retraining OUT`, `scripts/zoom_change.py` | `release/single_run/zoom_every_run.csv`, `release/zoom_range/` |
| S22 | distribution and causes of the AoP error | `python3 -I analysis/patients_and_cutoff.py . release/retraining OUT` | `release/patients_and_cutoff/spread.csv`, `causes.csv` |
| S23 | the same heatmaps read in five ways | `audit/step10.py`, `python3 analysis/step10_stats.py release/audit_out/step10 OUT` | `OUT/step10_decoders.csv` |
| S24 | the head point from the predicted mask | `audit/tangent_from_mask.py`, `analysis/outline_failures.py` | `release/outline_reading/` |
| S25 | agreement of the AoP | `analysis/extra_analyses.py`, `analysis/agreement_deduplicated.py` | `OUT/aop_agreement.csv`, `release/review_checks/agreement_deduplicated.csv` |
| S26, S27 | the linear correction, wide angles in every run | `python3 -I analysis/review_checks.py . release/retraining OUT` | `release/review_checks/recal.csv`, `angle_runs.csv` (also `release/single_run/angle_every_run.csv`) |
| S28 | each split's own test set | `python3 -I analysis/single_run.py . release/retraining OUT` | `release/single_run/own_test.csv` |
| S29 | training without the release that holds the duplicates | `python3 -I analysis/evidence_checks.py . release/retraining OUT` | `release/review_checks/release_removed.csv` |

| Figure | Content | Script |
|---|---|---|
| S1 | image pairs at three levels of correlation | `audit/dataset_overlap_audit.py`, `figures/make_supp_panels.py` |
| S2, S3 | the modules, from heatmaps to the AoP | draw.io sources in `figures/drawio/` |
| S4 | the first encoder stage | `audit/step8.py` |
| S5 to S9 | missed symphyses, threshold, code errors, zoom, heatmap reading | `figures/make_graphs.py` |
| S10 | explanation maps | `scripts/explain.py`, `audit/step9.py`, `figures/make_graphs.py` |
| S11, S12 | images drawn at random | `audit/step10.py` (part D), `figures/make_supp_panels.py` |

Algorithm S1 is `audit/step6.py`, S2 `scripts/check_aop.py`, S3 `src/descentnet/models.py`, and S4 `src/descentnet/metrics.py` and `audit/step4.py`.

## Comparison with the authors' code

[OFFICIAL_CODE.md](OFFICIAL_CODE.md) sets each re-implemented baseline beside its authors' public code. `analysis/official_params.py` builds the
authors' networks from clones of their repositories and counts their parameters.

## Cost

`analysis/cost.py` counts parameters, multiply-accumulates (fvcore) and CPU latency for every model with random
weights. fvcore counts the convolutions, projections and matrix products; it leaves out element-wise operations,
the recurrence of the Mamba scan among them. Latency is the median of 10 batch-1 passes after 2 warm-up passes on
the CPU, with the plain PyTorch Mamba layer. It depends on the machine, so expect different milliseconds and the same
order. All networks and ablations together took about 30 minutes on a 2-core cloud machine.

```bash
python analysis/cost.py . audit/cpu_mamba cost.csv
```
