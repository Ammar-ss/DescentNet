# The audit scripts

These scripts produced the findings of the paper from the trained checkpoints, on a CPU. They were run in the order below on a MacBook Air (Apple M5) in December 2026, from a work folder outside the repository. `python3 reproduce.py --stages audit` runs all of them.

For the repository the paths and names were changed (the model is called DescentNet, the work folder is set by `DESCENTNET_WORK`), parts of step 2 that step 3 repeats were removed, and the scripts now accept checkpoints that you trained yourself. The computations are the same. From this repository they were run on a small set of made-up images and not again on all real ones.

None of them trains a model. Each run saves its work part by part, so after a stop the same command continues where it stopped.

## Folder layout

| Where | What |
|---|---|
| `$DESCENTNET_WORK/data/` | the four releases unpacked, one folder each (`PSFHS_10969427`, `JNU_IFM_dataset`, `IUGC_Ultrasound_Dataset`, `MF_Video`) |
| `$DESCENTNET_WORK/out/stepN/` | what step N writes, packed at the end into `$DESCENTNET_WORK/out/stepN.zip` |
| repository `runs/` | the checkpoints and stored results of the training machine (`runs/seed42/<name>/<name>_best.pth`, `runs/eval/`, `runs/eval_iugc_test/`) |
| repository `cache/` | the MF-Video frames that the data loader extracts from the videos |

`DESCENTNET_WORK` defaults to `~/descentnet_work`; `reproduce.py` sets it to `../descentnet_work`. Steps 3 to 5 read the checkpoints from `runs/` or from `--from FOLDER`, and use one only if it gives the stored result in `runs/eval/` again on test images.

## The steps

| Script | What it does | Written to `release/` | In the paper |
|---|---|---|---|
| `step2.py` | checks the folders of the releases, copies their label files, and compares every image of nine image sets (PSFHS, JNU-IFM, the four IUGC 2025 folders and the MF-Video train, val and test frames) as 64 x 64 thumbnails, with `dataset_overlap_audit.py` | `overlap/` | overlap between releases |
| `step3.py` | checks that the code loads the same test images as the stored results, AoP and landmark error of four models, pixel count of every label value in the scored masks, and the BatchNorm comparison of 17 baselines (the averaged copy that was scored against the raw copy of the same run) | `audit_out/step3/` | landmark order, merged masks, BatchNorm |
| `step4.py` | the closest training image of every test image (twins), DescentNet without the dataset label, symphysis and head coverage and outline HD95 for DescentNet and A4, and two DescentNet models trained on other splits | `audit_out/step4/`, `overlap/twins_exact.csv` | twins, dataset label, coverage, split variation |
| `step5.py` | finds and verifies the checkpoint of every landmark model, image sizes of the IUGC 2025 test set, AoP of every landmark model whose checkpoint is there (four in the paper) on the 501 held-out and 77 in-split images, and 11 test-time probes of DescentNet's parts | `audit_out/step5/` | AoP of the four models with final checkpoints, probes |
| `step6.py` | builds the de-duplicated split from recording groups (JNU-IFM video, MF-Video recording, IUGC 2025 batch, single PSFHS image), with groups merged across releases when any two images correlate at r >= 0.95, official IUGC 2025 test kept in test, the rest split per release, and the near-copies of test images in the unlabelled IUGC 2025 pool | `split/`, `audit_out/step6/` | the de-duplicated split |
| `step7.py` | the qualitative figures with landmarks, masks and twins | | Figs. with images |
| `step8.py` | heatmaps, uncertainty, attention and Grad-CAM maps for the images of step 7 | | map figures |
| `step9.py` | the model-randomisation check of the landmark Grad-CAM maps on 40 images with five random copies per model | `audit_out/step9/` | not in the paper |
| `step10.py` | other decoders on the same heatmaps (A), random galleries (D), CPU timing (E), AoP error on corrupted and zoomed images (B) and the mask threshold (C) | `audit_out/step10/` | decoders, corruptions and zoom, threshold, galleries |
| `second_measure.py` | the search for shared images again, with a perceptual hash and ResNet-50 features on the thumbnails of step 6, thresholds set so that no two different patients match (run on 23 December 2026) | `second_measure/` | other measures |

Steps 7 to 10 import helpers from `step5.py` and read the checkpoint list that step 5 writes, so step 5 must run first.

Notes on single steps.

- The BatchNorm part of `step3.py` compares the averaged and the raw weights of the 17 runs in `runs_stale_batchnorm/`, which `scripts/train_paper.py --groups stale_batchnorm` trains. Without them add `--skip bn`.
- The part `seeds` of `step4.py` scores the two DescentNet models of `runs_other_splits/`. Without them add `--skip seeds`.
- `step8.py` also draws maps of the encoder, and `step9.py` checks the explanation maps. Neither is in the paper.
- `step10.py` has a part F (flip test-time augmentation for landmarks) that was added after the run and is not in the paper.

## Other files

| File | What it does |
|---|---|
| `dataset_overlap_audit.py` | the image and recording-time comparison used by steps 2 and 6 |
| `dataset_header_check.py` | reads only the file headers of the releases (pixel spacing in the MHA headers, image sizes), one basis of the statement that no release gives a pixel size that is valid for all of its images |
| `cpu_mamba/` | a stand-in for the `mamba_ssm` package. Steps 3, 4 and 5 put it on the import path so that the models run without CUDA. It loads `src/descentnet/mamba_torch.py` |

On the Mac the scripts ran against the training machine's copy of the code. It differs from `src/descentnet/` in the dataset paths of `data.py` and in computing HD95 from all mask pixels instead of the outlines, and the scripts compute the outline HD95 themselves. They also used a plain PyTorch Mamba layer from an earlier set of tools. `src/descentnet/mamba_torch.py` is the same computation, checked against the PyTorch reference path of mamba-ssm 2.2.4 when this repository was assembled, but it is not the file that ran on the Mac.

## Run

`reproduce.py --stages audit` does the following. To run single steps, set the work folder, unpack the releases into its `data/` folder and train or unzip the networks into the repository's `runs/`. Then run the steps in order from the repository folder.

```bash
export DESCENTNET_WORK=~/descentnet_work
```

```bash
python scripts/get_data.py --out ~/descentnet_work/data
```

```bash
python audit/step2.py
```

```bash
python audit/step3.py
```

```bash
python audit/step4.py
```

```bash
python audit/step5.py
```

```bash
python audit/step6.py
```

```bash
python audit/step7.py
```

```bash
python audit/step8.py
```

```bash
python audit/step9.py
```

```bash
python audit/step10.py
```

The times measured on the Mac are in each script's docstring, from a few minutes (steps 6 and 7) to several hours (steps 4 and 5).

## Checking the threshold and the released split

`leak_check.py` reads the thumbnails of step 6 (or the images again) and writes, for every test image of the released split, its closest training or validation image and their r (`release/split/test_closest_train.csv`), how many test images would leave the test set at each threshold from 0.90 to 0.95, and the correlation on pairs with a known answer: altered copies of 240 images, successive frames of one JNU-IFM video, and JNU-IFM frames of different patients (videos recorded at least three days apart). The paper's Table S4 and its strict test set come from it. It needs the images or step 6's `thumbs.npz`, numpy, Pillow, OpenCV and SimpleITK, and no GPU.

```bash
python3 -I audit/leak_check.py --data ~/descentnet_work/data --cache cache --out leak_check
```

## Copies that were cropped, shifted or mirrored

`altered_copies.py` repeats the search for shared images after undoing crops of up to 5% per side, shifts of up to 3% and mirroring (30 combinations per pair), for both splits, for JNU-IFM frames of different patients and for copies made on the spot (Section 3.4 and Table S5 of the paper). It needs step 6's `thumbs.npz`, numpy and OpenCV, and takes about three minutes on a laptop CPU. The last argument, the data folder, is needed only for the made copies. Results are in `release/altered_copies/`.

```bash
python3 audit/altered_copies.py cache/thumbs.npz release/split altered_copies ~/descentnet_work/data
```

## Leaving a whole dataset out of training

`left_out_release.py` takes the training part of the earlier split without one dataset, which is what the leave-one-dataset-out runs (`lodo_*` in `release/runs/seed42/`) trained on, and counts how many images of the dataset that was left out still have a duplicate there (Finding 1 and Table S2 of the paper). It needs step 6's `thumbs.npz` and numpy, and takes seconds on a CPU.

```bash
python3 -I audit/left_out_release.py cache/thumbs.npz release/split/paper_split.csv release/left_out_release/overlap.csv
```

## The MICCAI 2023 challenge images

`challenge_set.py` counts the copies of test images in the official split of the challenge and in 1,000 random splits of each kind that published methods used (Finding 1, Table 9 and Section S1.1 of the paper). It writes `release/challenge/`, with the list of the 120 official test images that have a duplicate in the official training set. It needs step 6's `thumbs.npz` and numpy, and takes about two minutes on a CPU.

```bash
python3 audit/challenge_set.py cache/thumbs.npz release/split release/challenge
```

## The shape of the images

Three scripts belong to Finding 3 of the paper. Their results are in `release/shape/`.

`image_shape.py` measures from the two arcs of the sector by which factor the width of an image has to be multiplied (Table S10). It needs the four releases and takes about ten minutes.

```bash
python3 audit/image_shape.py --out release/shape/image_shape.csv
```

`label_angles.py` computes the AoP of every label as stored and with the width restored (Tables S11 and S26), in a few seconds and without images.

```bash
python3 audit/label_angles.py --out release/shape/labels_shape.csv
```

`squeeze_test.py` scores a trained landmark network on the 501 held-out images at other widths (Tables 11 and S30). With `--runs` it scores every run of these tables whose weights are in this repository.

```bash
python3 audit/squeeze_test.py --runs . --out squeeze_test
```

## The head point from the predicted mask

`tangent_from_mask.py` reads the head tangent point from the outline of a network's own mask instead of its heatmap (Finding 5, Fig. S11 and Table S25 of the paper). `infer` needs the images, `out/step3/samples_split.csv` from `step3.py` and the checkpoints of DescentNet, A4 and DTNet-style, runs on a CPU (DTNet-style takes about an hour) and goes on where it stopped. `score` needs only the masks and points in `release/outline_reading/`.

```bash
python3 audit/tangent_from_mask.py infer --split $DESCENTNET_WORK/out/step3/samples_split.csv --data $DESCENTNET_WORK --iugc-test $DESCENTNET_WORK/data/IUGC_Ultrasound_Dataset/Dataset/Testing --ckpt runs/seed42 --out outline_reading
```

```bash
python3 audit/tangent_from_mask.py score --out release/outline_reading
```

`analysis/outline_failures.py` counts when this reading goes wrong (`release/outline_reading/failures.csv`).

```bash
python3 analysis/outline_failures.py release/outline_reading failures.csv
```

## Checking the twin detector by eye

The paper reports no such reading, because no clinician judged the pairs. The script is here for anyone who wants to do one.

`twin_check.py` draws image pairs at random from three bands of the thumbnail correlation (r >= 0.99, 0.95 to 0.99, 0.90 to 0.95), shows them side by side in a labelling page with the order and r hidden, and scores the labels of two raters (counts per band and Cohen's kappa). It needs the images, numpy, Pillow and SimpleITK, and no GPU.

```bash
python3 -I audit/twin_check.py make --pairs release/overlap/twins_exact.csv --roots ~/descentnet_work . --out twin_check
```

```bash
python3 -I audit/twin_check.py score --kit twin_check rater_A.csv rater_B.csv
```
