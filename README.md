# DescentNet

Code, a de-duplicated split and per-image results for the paper **Effects of Shared Images, Differing Landmark Conventions and Squeezed Frames Across Public Intrapartum Ultrasound Datasets on Deep Learning for Angle of Progression Measurement**.

[Get started](#getting-started) | [Data](#get-the-data) | [Split](#the-de-duplicated-split) | [Released lists](#what-this-repository-releases) | [Results](docs/BENCHMARK.md) | [Weights](#trained-weights) | [Reproduce the paper](docs/REPRODUCE.md) | [Cite](#citation)

<p align="center">
<img src="assets/teaser.png" width="860" alt="Four line charts, one line per network, with each problem on the left and without it on the right. Shared images, the shape of the training frames, the landmark order and the Hausdorff code each moved scores. Below each chart stand the change and the largest spread between three training runs of one network">
</p>

The angle of progression (AoP) on transperineal ultrasound tracks the descent of the fetal head during labour. Deep learning methods for it are compared on four public datasets, PSFHS, JNU-IFM, MF-Video and IUGC 2025. These datasets share many images, store the same landmarks in different orders and hold many images that were squeezed to a square. None of the 23 published methods that we could read in full compares the images of the datasets with each other. Each line in the figure is one network, scored with a problem (left) and without it (right). "Change" is how far the scores moved, and "runs" is the largest spread between three training runs of one network.

This repository holds everything needed to repeat the paper except the images, which stay with their providers. A script downloads them. The rest is here: the code of the 25 compared networks and the 21 ablations, the settings of all 182 training runs and of the 12 runs on the challenge images, the scripts of the audit, the de-duplicated split, the scores of every model on every test image, and the code of every table and graph.

```bash
python3 reproduce.py
```

This one command needs no images and no GPU. It rebuilds the tables and graphs from the stored scores in a few minutes and compares 5,768 numbers with the printed tables. `python3 reproduce.py --all` starts from the raw data instead ([Reproducing the paper](#reproducing-the-paper)).

## What we found

1. **Shared images raise the score of every network.** Our earlier split kept the frames of a video together. Even so, 53.1% of its test images had a near-identical duplicate in training, almost always in another dataset, and all 39 segmentation models scored higher on them. Eight networks were trained on this split and on a de-duplicated one, three times each. Without the shared images they did worse on the same test images in all 24 pairs of runs. Three networks were also trained without MF-Video, the dataset that holds most duplicates, three times each. They lost about 0.04 Dice on the 364 test images with a duplicate in it and 0.006 to 0.011 on the 218 images without one. On the 141 of these 218 images that show the same patients they lost 0.012 to 0.016, so most of the loss comes from the copies and not from the patient. In random splits of the MICCAI 2023 challenge images, as published methods use them, 56 to 70% of the test images have a duplicate in training, and in the official split 120 of 1,101 do. A split of the MICCAI 2023 challenge images by image, as published methods often make it, raised the Dice of two networks by 0.040 and 0.041 over a split that keeps near-copies and patients apart, on the same test images and with the same number of training images (three draws).
2. **Mixed landmark orders teach a network two positions for one point.** IUGC 2025 lists the two ends of the pubic symphysis in the opposite order to MF-Video, even on the 345 labelled images that both contain. For models that are not told the dataset of an image, reading the files as stored raised the landmark error from 5.7 to 30.6 pixels.
3. **Squeezed images change the angle and the error.** All but 42 of the 3,192 training images with landmarks were squeezed to about 79% of their width, which shifts their angles by -12 to +13 degrees, but the official IUGC 2025 test images were not. Training on cropped frames in the true shape lowered the landmark error of two networks by 0.61 and 0.79 pixels, in every one of three runs.
4. **Common mask scores hide errors.** On the 659 test images that show a symphysis, a mask that holds only the head and misses the whole symphysis still reaches a Dice of 0.941, and the best of 39 models only 0.027 more. The code behind HD95 changed its values by a factor of 2.2 to 5.4 and the ranking with them.
5. **The mean AoP error hides a bias at wide angles.** All 44 training runs whose angles we checked, of five networks, underestimated the widest third of the angles, by 3.5 to 11.2 degrees. This is where the AoP informs the decision about delivery.

DescentNet is the test network of this audit and not a new method. It is a plain convolutional network (ablation A4) with four recent design components added, so that each can be removed and tested. Without all four, the landmark error was only 0.16 pixels higher, averaged over three pairs of runs. Cropped training frames in the true shape lowered it by 0.61 and 0.79 pixels in the two networks that we retrained.

<p align="center">
<img src="assets/overlap.png" width="860" alt="Left, a matrix of the percentage of images in each of nine image sets that have a duplicate in each other set. Right, bars that show the closest training image of the in-split test images of each release">
</p>

Left, the share of the images in each subset (rows, number of images in brackets) that have a duplicate (r ≥ 0.99) in another subset (columns). Right, whether the closest training image of each in-split test image is a duplicate, a near-copy (r ≥ 0.95) or neither.

## Getting started

### Install on a laptop

Everything except training runs on a CPU, on macOS, Linux or Windows, with Python 3.10 or newer. The Mamba layer of mamba-ssm needs an NVIDIA GPU, so `src/descentnet/mamba_torch.py` reimplements it in plain PyTorch with the same weights. The trained models then load on any computer, slowly. DescentNet takes about 1.7 s per image on an Apple M5 laptop.

```bash
git clone https://github.com/Ammar-ss/DescentNet.git
```

```bash
cd DescentNet
```

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install torch
```

```bash
pip install -r requirements.txt
```

```bash
pip install -e .
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

The tests need no data, no trained weights and no GPU, and take a few minutes together.

```bash
python -m pytest tests
```

### Install for training

Training needs an NVIDIA GPU. The tested versions are Python 3.10, PyTorch 2.4.0 with CUDA 12.1 and mamba-ssm 2.2.4, listed in full in `requirements-lock.txt` and `environment.yml`. On a fresh Ubuntu or WSL machine one script installs them.

```bash
bash wsl/setup_wsl.sh
```

### Get the data

One command downloads the four releases, checks and unpacks them, and counts the images. It writes to a folder `data/` next to the `DescentNet` folder. Accept each provider's terms first.

```bash
python3 scripts/get_data.py
```

PSFHS, JNU-IFM and MF-Video download without an account. Kaggle asks for one, so either log in with the `kaggle` command first, or download the IUGC 2025 zip in a browser and pass it on.

```bash
python3 scripts/get_data.py --iugc ~/Downloads/archive.zip
```

To do it by hand, download the files from the links and save each under the name in the last column, in the same folder `data/`.

| Release | Download | Licence | Save as |
|---|---|---|---|
| PSFHS | [Zenodo, doi:10.5281/zenodo.10969427](https://doi.org/10.5281/zenodo.10969427), `PSFHS.zip`, 132 MB | CC BY 4.0 | `data/PSFHS_10969427.zip` |
| JNU-IFM | [figshare, doi:10.6084/m9.figshare.14371652](https://doi.org/10.6084/m9.figshare.14371652), about 1.7 GB | CC BY 4.0 | `data/JNU_IFM_dataset.zip` |
| MF-Video | [Zenodo, doi:10.5281/zenodo.17655183](https://doi.org/10.5281/zenodo.17655183), `DatasetV3.zip`, 1.1 GB | CC BY 4.0 | `data/MF_Video.zip` |
| IUGC 2025 | [Kaggle](https://www.kaggle.com/datasets/aspirexxx/iugc-ultrasound-dataset-miccai-2025), 1.2 GB | a non-commercial Creative Commons licence, see the page | `data/IUGC_Ultrasound_Dataset.zip` |

The code reads each release as a zip or as the unpacked folder. Other locations go in `configs/config.yaml` or in the variables `PSFHS_PATH`, `JNU_PATH`, `MFVIDEO_PATH` and `IUGC_PATH`. The papers that describe the releases are listed under [Citation](#citation), and [docs/DATA.md](docs/DATA.md) gives the folder layout and units.

Our copies held the image counts of Table 2 of the paper. A newer version of a release can hold more or fewer files, so the first lines of every training or evaluation run print how many images each release gave, and in benchmark mode how many images of the split were not found.

## What this repository releases

| File | Rows | What it is |
|---|---:|---|
| [`release/split/benchmark_split.csv`](release/split/benchmark_split.csv) | 11,392 | the de-duplicated split as it was drawn, with every labelled image of the four releases, its recording group, merged group and split |
| [`release/split/test_set_aside.csv`](release/split/test_set_aside.csv) | 333 | the test images to leave out, because their patient is also in training or because they are near-copies once crops and shifts are reversed. 2,497 test images remain |
| [`release/challenge/test_images_with_duplicate.csv`](release/challenge/test_images_with_duplicate.csv) | 120 | the official test images of the MICCAI 2023 challenge that have a duplicate in the official training set |
| [`release/random_split/splits.csv`](release/random_split/splits.csv) | 15,303 | three draws of the challenge images, each split by image and with near-copies and patients kept apart, and which images have a copy or a known patient in training |
| [`release/split/unlabelled_pool_near_copies_of_test.csv`](release/split/unlabelled_pool_near_copies_of_test.csv) | 4,327 | images of the unlabelled IUGC 2025 pool that are near-copies of a test image |
| [`release/split/paper_split.csv`](release/split/paper_split.csv) | 9,100 | the split of the paper's runs, as the loader built it |
| [`release/overlap/twins_exact.csv`](release/overlap/twins_exact.csv) | 1,358 | every test image of the paper with its closest training image and how many duplicates it has |
| [`release/overlap/image_matches.csv.gz`](release/overlap/image_matches.csv.gz) | 358,864 | for every image of nine image sets, its closest image in each other set |
| [`release/LANDMARK_CONVENTION.md`](release/LANDMARK_CONVENTION.md) | | how each release's landmark file is read into one anatomical order |
| [`release/shape/labels_shape.csv`](release/shape/labels_shape.csv) | 3,816 | the landmarks of every label in one order, with the AoP as stored and with the width of the image restored |
| [`release/shape/image_shape.csv`](release/shape/image_shape.csv) | 3,111 | by which factor the width of every measured image or video was squeezed |
| [`release/runs/eval/per_image.csv`](release/runs/eval/per_image.csv) | 42,850 | 50 runs (the 25 compared networks, the 21 ablations, and two more seeds of DescentNet and of A1) on the 857 in-split test images |
| [`release/runs/eval_iugc_test/per_image.csv`](release/runs/eval_iugc_test/per_image.csv) | 25,050 | the same runs on the 501 held-out IUGC 2025 test images |
| [`release/audit_out/`](release/audit_out) | | what each audit step measured, per image |

[`release/README.md`](release/README.md) describes every file and column.

## The de-duplicated split

The split is a test for leakage. It shows how far shared images inflate a score, and it should not serve as a general benchmark or as a clinical cohort. We suggest training a method on it in addition to its usual split and reporting the difference. In the code and the file names it is called `benchmark`.

<p align="center">
<img src="assets/benchmark.png" width="860" alt="Diagram of how the de-duplicated split was built from recording groups, a search for duplicates over all images, groups merged across releases, whole groups assigned to one split, and a final check">
</p>

Every image, the unlabelled IUGC 2025 pool included, is compared with every other one as a 64 x 64 grey thumbnail. Images start in their recording groups, groups linked by any near-copy pair (r ≥ 0.95) are merged, also across releases, and whole groups go to one split. The official IUGC 2025 test set stays in test, with the 55 validation images that share a group with it, and no test image has a near-copy in train or validation. After the split was drawn, 333 test images were set aside (`test_set_aside.csv`), 328 of three patients who are also in training and five that became near-copies once crops, shifts and mirroring were reversed. Leave them out, as the paper does.

| Release | Images | Train | Val | Test |
|---|---:|---:|---:|---:|
| PSFHS | 1,347 | 958 | 132 | 257 |
| JNU-IFM | 5,958 | 3,845 | 839 | 1,274 |
| MF-Video | 2,853 | 2,270 | 173 | 410 |
| IUGC 2025 | 901 | 345 | 0 | 556 |
| Total | 11,059 | 7,418 | 1,144 | 2,497 |

Every test label of the split is public, so these rules are the only guard.

1. Fit on train, choose settings on val, and score test once at the end. Do not merge val into train and retrain.
2. Leave the 333 images of `test_set_aside.csv` out of the test part, and do not train on a test image or on its copy in another release. If you use the unlabelled IUGC 2025 pool, drop the 4,327 images in `unlabelled_pool_near_copies_of_test.csv`.
3. Read the landmarks in the order of [`LANDMARK_CONVENTION.md`](release/LANDMARK_CONVENTION.md).
4. Restore the width of the squeezed images before training and before an angle is read ([docs/DATA.md](docs/DATA.md#the-shape-of-the-images)).
5. Report distances in pixels of a stated image size. No release gives a pixel size that is valid for all of its images.
6. Report HD95 on mask outlines and say how merged masks were scored. The [checks](docs/BENCHMARK.md#checks-for-studies-on-these-datasets) of the paper list the rest.

Any model of this repository trains and evaluates on the split with one setting, `split: benchmark` in [`configs/config.yaml`](configs/config.yaml) or `DN_SPLIT=benchmark`. Results then go to `runs_benchmark/`.

```bash
DN_SPLIT=benchmark python scripts/launch.py --gpus 0 --only main --seeds 42
```

`DN_SHAPE=crop` or `DN_SHAPE=pad` trains it on frames in their true shape as well.

For your own model, write its predictions as a CSV of points on the 256 x 256 grid and a folder of masks, and score them with the metrics of the paper. The script reads the ground truth from your copies of the releases.

```bash
python scripts/score_benchmark.py --landmarks my_points.csv --masks my_masks/ --out my_scores/
```

Eight networks were trained on both splits with seeds 42, 1 and 2, and A4 with scale augmentation on the de-duplicated split, with the notebooks in `kaggle/` ([docs/KAGGLE.md](docs/KAGGLE.md)). Every run was scored on images common to both splits, the 501 held-out IUGC 2025 test images and the 156 test images with masks that have no duplicate in the earlier training set. Averaged over the three runs, the networks trained on the de-duplicated split scored 0.013 to 0.023 lower Dice and 1.32 to 2.62 pixels higher landmark error on these images. Two causes besides the copies explain most of these gaps, three patients with images on both sides of the earlier split for Dice, and the shape and the batch of the training images for the landmarks (Findings 1 and 3 of the paper). A4 and PHD-Net-style were then trained again on frames in their true shape, three runs each on cropped and on padded frames. DescentNet, A4 and the nnU-Net-style network were also trained on the earlier split without MF-Video. The per-image scores are in `release/retraining/`, `release/shape/true_shape/` and `release/without_mfvideo/`. These commands build the comparisons again:

```bash
python -I analysis/single_run.py . release/retraining single_run
```

```bash
python -I analysis/three_run_means.py . release/retraining single_run
```

```bash
python scripts/shape_table.py --eval release/shape/true_shape/*.zip --out shape_tables
```

```bash
python -I analysis/without_mfvideo.py
```

## Results

Landmark error, share of points within 4 pixels and AoP error on the 501 held-out IUGC 2025 test images, with the size and cost of each network, from Tables 5 and S13 of the paper. All models were trained on the earlier split. The AoP is given for the four models with final checkpoints. No best score is marked, because the table shows how close the networks lie and ranks none of them. The full table, the 21 ablations and the scores per release are in [docs/BENCHMARK.md](docs/BENCHMARK.md).

| Method | Error (px) | Within 4 px | AoP error (°) | Params (M) | GMACs |
|---|---:|---:|---:|---:|---:|
| DescentNet (test network) | 6.26 | 0.446 | 5.11 | 13.44 | 18.14 |
| A4 (plain convolutional) | 6.24 | 0.426 | 4.79 | 13.12 | 16.52 |
| DANN | 6.71 | 0.346 | - | 47.91 | 25.79 |
| DTNet-style | 6.61 | 0.399 | 4.97 | 26.51 | 98.70 |
| SkullEngine-style | 7.93 | 0.244 | - | 15.18 | 30.91 |
| Hard-sharing multi-task | 7.74 | 0.261 | - | 66.14 | 101.78 |
| Swin multi-task | 8.60 | 0.220 | - | 10.04 | 6.26 |
| HRNet-style | 7.70 | 0.293 | - | 12.12 | 5.70 |
| SimCC-style | 7.88 | 0.260 | - | 38.28 | 1.07 |
| TokenPose-style | 8.12 | 0.226 | - | 8.05 | 1.09 |
| ViTPose-style | 13.63 | 0.089 | - | 3.26 | 0.82 |
| PHD-Net-style | 6.64 | 0.389 | 5.45 | 18.50 | 10.45 |
| Separable U-Net + prior | 12.15 | 0.147 | - | 1.18 | 1.53 |
| U-Net heatmap regression | 7.93 | 0.279 | - | 31.01 | 37.61 |

GMACs are counted with fvcore at 256 x 256 and leave out the selective scan inside each Mamba block.

## Trained weights

The weights are on the [Releases](../../releases) page, under CC BY-NC 4.0, because IUGC 2025, one of the releases they were trained on, has a non-commercial licence. This command downloads the four networks that the paper analyses in detail (DescentNet, A4, DTNet-style and PHD-Net-style, training seed 42, 273 MB) and puts them where the scripts look for them.

```bash
python3 scripts/weights.py get
```

The page also holds single files for further runs, among them the 45 runs on both splits (Finding 1), the 12 runs in the true shape (Finding 3), the 17 baselines with stale BatchNorm statistics and DescentNet on two other splits. This prints all 182 runs and marks those with released weights.

```bash
python3 scripts/weights.py get --list
```

Take the runs of one group, of one network (`--only abl_A4`) or everything (`--all`).

```bash
python3 scripts/weights.py get --groups splits,true_shape
```

For the runs without released weights, `release/` holds the scores on every test image and `scripts/train_paper.py` trains them again. The 12 runs on the challenge images (Table 10) are released without weights too, and `scripts/random_split.py` trains them. This checks the files that you have. Each is compared with the stored record of its run and loaded into its network.

```bash
python3 scripts/weights.py check
```

Run a model on your own images. Each image gives a mask, an overlay and one line of JSON with the four landmarks and the AoP.

```bash
python scripts/predict.py --weights runs/seed42/main/main_best.pth --dataset IUGC frame.png
```

`--dataset` tells DescentNet which release an image resembles (PSFHS, JNU-IFM, MF-Video or IUGC). Leave it out for other images.

## Reproducing the paper

There are three ways, from a few minutes to weeks. Each is one command. A command that was stopped goes on where it was when you start it again, and everything it computes lands in `rebuilt/`.

**From the stored scores.** No images, no GPU, a few minutes on a laptop. Rebuilds every statistic, 42 tables and all graphs, and writes how many numbers agree with the print to `rebuilt/tables/COMPARISON.md`. All 5,286 do.

```bash
python3 reproduce.py
```

**From the images and the released weights.** A CPU is enough. Downloads the weights and the data, repeats the search for shared images, builds the split again, and runs the checks on the four networks that the paper analyses in detail. On a MacBook Air these checks took from a few minutes to several hours each, so plan for a day or two.

```bash
python3 reproduce.py --all --released-weights
```

**From nothing but the images.** Trains all 182 networks of the paper, scores them, and repeats the audit, the tables and the figures. This needs an NVIDIA GPU and weeks of computing. The 37 runs whose time we recorded took 164 hours on T4 GPUs. With several GPUs, name them and the runs are shared out.

```bash
python3 reproduce.py --all --gpus 0,1
```

`--dry-run` prints every command of a way and stops. Networks that are trained again do not give the same scores to the last digit, because GPU training is not deterministic. `rebuilt/tables/differences.csv` then lists each number next to the printed one, and Table S15 of the paper shows how far runs with different seeds lie apart.

[`configs/paper_runs.csv`](configs/paper_runs.csv) lists the 182 runs with their seed, split and settings, and [docs/REPRODUCE.md](docs/REPRODUCE.md) maps every table, figure and finding of the paper to its script and to the file that holds its numbers.

## Repository layout

| Folder | What it holds |
|---|---|
| `src/descentnet/` | the models (DescentNet, its ablations and the 24 baselines), data loading, losses, metrics and the plain PyTorch Mamba layer |
| `reproduce.py` | runs the whole chain, or any part of it |
| `scripts/` | the download of the data and the weights, training, evaluation, prediction on your own images and scoring new predictions |
| `configs/` | data paths, the training protocol and the list of the 182 training runs |
| `audit/` | the scripts of the data and model audit (`step2.py` to `step10.py` and the later checks) |
| `analysis/` | the analyses behind the findings, and `paper_tables.py`, which builds the tables |
| `figures/` | the scripts and the data of every plot in the paper, and the draw.io sources of the diagrams |
| `release/` | the released split, the overlap lists, the per-image scores, the audit outputs and the printed tables as CSV |
| `docs/` | the data guide, the full results and the map from the paper to the code |
| `kaggle/` | the runner and notebooks that retrain the models on Kaggle, see [docs/KAGGLE.md](docs/KAGGLE.md) |
| `tests/` | tests that need no data and no weights |
| `hpc/`, `wsl/` | job files for a GPU cluster and a setup script for Ubuntu or WSL |

## Known limitations

- A "twin" in the code and file names is what the paper calls a duplicate, a pair of images with r >= 0.99.
- The split was drawn with 2,830 test images. Three patients of JNU-IFM also have images in its training part, and `release/split/test_set_aside.csv` lists these 328 test images with five more near-copies. Seven of the 328 are PSFHS images, whose duplicates in JNU-IFM show two of the three patients. The paper scores the other 2,497. Files of the first scoring, such as `own_test.csv`, still hold all 2,830.
- The search for duplicates behind the split correlates aligned 64 x 64 thumbnails. A second search with crops of up to 5% per side, shifts of up to 3% and mirroring undone found five more test images with a near-copy, which are set aside, and no further duplicate (`release/altered_copies/`). Larger crops and rotations were not searched. Only JNU-IFM identifies its patients. The 313 ObEye images of PSFHS come from 84 patients, at least 40 of whom are also in JNU-IFM, as 148 duplicates show, and Dr. Jieyun Bai, a corresponding author of both dataset papers, confirmed that the patients overlap (personal communication, 31 December 2026). Of the 49 ObEye images in the test part, 30 have no duplicate in JNU-IFM, so their patient could also be in training.
- Most networks were trained once, on the split made before the audit. Eight networks, and A4 with scale augmentation, were also trained three times each on the de-duplicated split, and A4 and PHD-Net-style three times each on cropped and on padded frames in the true shape.
- All other networks, and the released weights of the four networks analysed in detail, saw squeezed images. Read an AoP only from an image whose width was restored.
- The baselines are re-implementations trained without pretraining. [docs/OFFICIAL_CODE.md](docs/OFFICIAL_CODE.md) compares each one with its authors' public code. The suffix "-style" marks networks that keep the central idea of a method but are smaller or built differently.
- 388 of the 501 held-out IUGC 2025 test images entered that earlier training split without labels. The held-out set is independent of training in its labels but not in its pixels.
- No release gives a pixel size that is valid for all of its images, so no result here is in millimetres. Columns named `_mm` in the stored results multiply pixels by an assumed spacing.
- This is research code. It is not a medical device and is not meant for clinical use.

## Licences

- The code is under the MIT licence, see [LICENSE](LICENSE).
- The lists and scores in `release/`, the plot data in `figures/plot_data/` and the trained weights are under CC BY-NC 4.0, see [LICENSE-DATA.md](LICENSE-DATA.md). They are derived from the four releases, and IUGC 2025 has a non-commercial licence, so they are for non-commercial use. Please cite the four datasets with them.
- Each of the four releases keeps its own licence, listed under [Get the data](#get-the-data).

## Citation

If you use the split, the lists or the code, please cite the paper and the four datasets.

```bibtex
@unpublished{bhilwarawala2026shared,
  title  = {Effects of Shared Images, Differing Landmark Conventions and Squeezed Frames Across Public Intrapartum Ultrasound Datasets on Deep Learning for Angle of Progression Measurement},
  author = {Bhilwarawala, Ammar and Faluyi, Samuel and Bandyopadhyay, Mainak and Sublime, J{\'e}r{\'e}mie},
  year   = {2026},
  note   = {Manuscript}
}
```

<details>
<summary>The four datasets</summary>

```bibtex
@article{chen2024psfhs,
  author = {Chen, Gaowen and Bai, Jieyun and Ou, Zhanhong and Lu, Yaosheng and Wang, Huijin},
  title = {{PSFHS: Intrapartum ultrasound image dataset for AI-based segmentation of pubic symphysis and fetal head}},
  journal = {Scientific Data},
  volume = {11},
  number = {1},
  pages = {436},
  year = {2024},
  doi = {10.1038/s41597-024-03266-4},
}

@article{lu2022jnuifm,
  author = {Lu, Yaosheng and Zhou, Mengqiang and Zhi, Dengjiang and others},
  title = {{The JNU-IFM dataset for segmenting pubic symphysis-fetal head}},
  journal = {Data in Brief},
  volume = {41},
  pages = {107904},
  year = {2022},
  doi = {10.1016/j.dib.2022.107904},
}

@article{niu2026mfvideo,
  author = {Niu, Ming and Bai, Jieyun and Gao, Yunbo and others},
  title = {{Maternal-Fetal Ultrasound Video Dataset for End-to-end Intrapartum Biometry and Multi-task Learning}},
  journal = {Scientific Data},
  volume = {13},
  number = {1},
  pages = {327},
  year = {2026},
  doi = {10.1038/s41597-026-06900-5},
}

@article{iugc2025bench,
  author = {Bai, Jieyun and Tang, Yitong and Liu, Xiao and others},
  title = {{IUGC: A benchmark of landmark detection in end-to-end intrapartum ultrasound biometry}},
  journal = {Medical Image Analysis},
  volume = {110},
  pages = {103960},
  year = {2026},
  doi = {10.1016/j.media.2026.103960},
}
```

</details>

## Acknowledgements

We thank the teams behind PSFHS, JNU-IFM, MF-Video and IUGC 2025 for releasing their data and code.
