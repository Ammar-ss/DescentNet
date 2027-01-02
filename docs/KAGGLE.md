# Retraining on Kaggle

The notebooks in `kaggle/notebooks/` hold the controlled retraining behind Findings 1 and 3 of the paper. They train
41 runs, nine networks on the de-duplicated split (seeds 42, 1 and 2) and seven of them on the earlier split (seeds 1
and 2), and 4 more runs for the same-size control. Seed 42 of the earlier split comes from the main runs of the paper,
trained by the same code and settings, and DescentNet has seeds 1 and 2 there as well. Every run is then scored on the
same test images by `scripts/protocol_eval.py`. The results are in `release/retraining/`, so nothing has to be trained
again to rebuild the tables.

In the code the de-duplicated split is called `benchmark` and the earlier split `paper`.

## Inputs

Make these datasets on Kaggle and keep them private. Any dataset names work.

- **descentnet-code** holds this repository as one zip whose name starts with `DescentNet`.
- **descentnet-data** holds one zip of the four release folders, `IUGC_Ultrasound_Dataset`, `JNU_IFM_dataset`, `MF_Video`
  and `PSFHS_10969427`. If PSFHS or MF-Video is missing from it, each session downloads that release from Zenodo and
  checks its md5.
- **descentnet-weights** is optional and used by E2 only. It holds the checkpoints of the main runs, as
  `descentnet_weights.zip` from the Releases page or from `python scripts/pack_weights.py --from /path/to/runs --all`. E2 then scores these runs in
  the same way as the new ones, which checks the stored numbers. It skips the runs whose weights are not attached.

Add no other copy of a release. With two copies attached, the runner takes whichever it finds first.

## Running a notebook

1. Create a notebook with File, Import Notebook, and pick the `.ipynb` from `kaggle/notebooks/`.
2. In Settings, set Accelerator to **GPU T4 x2** and turn Internet **on**.
3. With Add Input, add the datasets of the table.
4. Choose Save Version, **Save & Run All (Commit)**.
5. When it ends, open the output and read `STATUS.md`. If it says that jobs are left, open the notebook again, add the output
   of that session as an input (Add Input, Your Work, Notebooks) and run it again. Remove the output of an older session
   if one is still attached.
6. When `STATUS.md` says that all jobs are done, download `results_<notebook>.zip`.

The runner stops every job 11.2 hours after the session started, so Kaggle always saves the output, and the next session
continues each stopped run from its last finished epoch.

## The notebooks

| Notebook | Runs, in order | Inputs | Sessions | GPU hours (rough) |
|---|---|---|---|---|
| `A1.ipynb` | DescentNet, de-duplicated split, seed 42<br>U-Net, de-duplicated split, seed 1<br>A4, earlier split, seed 1<br>A4, de-duplicated split, seed 2<br>A4, de-duplicated split, seed 42<br>HRNet-style, de-duplicated split, seed 1 | code, data | 2 | 31 |
| `A2.ipynb` | A4 + scale augmentation, de-duplicated split, seed 42<br>PHD-Net-style, de-duplicated split, seed 42<br>HRNet-style, de-duplicated split, seed 42<br>A4, de-duplicated split, seed 1<br>PHD-Net-style, earlier split, seed 1<br>HRNet-style, earlier split, seed 1 | code, data | 1 | 15 |
| `B1.ipynb` | U-Net, earlier split, seed 1<br>U-Net, de-duplicated split, seed 42<br>A4 + scale augmentation, de-duplicated split, seed 1<br>PHD-Net-style, de-duplicated split, seed 2<br>HRNet-style, de-duplicated split, seed 2 | code, data | 2 | 27 |
| `B2.ipynb` | VM-UNet-style, earlier split, seed 1<br>DescentNet, de-duplicated split, seed 2 | code, data | 1 | 18 |
| `C1.ipynb` | U-Net, earlier split, seed 2<br>TransUNet-style, de-duplicated split, seed 2<br>A4 + scale augmentation, de-duplicated split, seed 2<br>PHD-Net-style, earlier split, seed 2<br>HRNet-style, earlier split, seed 2 | code, data | 2 | 28 |
| `C2.ipynb` | VM-UNet-style, earlier split, seed 2<br>A4, earlier split, seed 2<br>PHD-Net-style, de-duplicated split, seed 1 | code, data | 1 | 18 |
| `D1.ipynb` | TransUNet-style, earlier split, seed 1<br>U-Net, de-duplicated split, seed 2<br>VM-UNet-style, de-duplicated split, seed 1<br>nnU-Net-style, de-duplicated split, seed 2 | code, data | 2 | 26 |
| `D2.ipynb` | nnU-Net-style, earlier split, seed 1<br>TransUNet-style, de-duplicated split, seed 42<br>nnU-Net-style, de-duplicated split, seed 42 | code, data | 1 | 15 |
| `E1.ipynb` | TransUNet-style, earlier split, seed 2<br>DescentNet, de-duplicated split, seed 1<br>VM-UNet-style, de-duplicated split, seed 2<br>VM-UNet-style, de-duplicated split, seed 42 | code, data | 2 | 30 |
| `E2.ipynb` | nnU-Net-style, earlier split, seed 2<br>TransUNet-style, de-duplicated split, seed 1<br>nnU-Net-style, de-duplicated split, seed 1<br>DescentNet, main run of the paper, scored only, seed 42<br>A4, main run of the paper, scored only, seed 42<br>PHD-Net-style, main run of the paper, scored only, seed 42<br>DTNet-style, main run of the paper, scored only, seed 42<br>DescentNet, main run of the paper, scored only, seed 1<br>DescentNet, main run of the paper, scored only, seed 2<br>U-Net, main run of the paper, scored only, seed 42<br>nnU-Net-style, main run of the paper, scored only, seed 42<br>TransUNet-style, main run of the paper, scored only, seed 42<br>VM-UNet-style, main run of the paper, scored only, seed 42<br>HRNet-style, main run of the paper, scored only, seed 42 | code, data, weights (optional) | 1 | 17 |
| `F1.ipynb` | U-Net, earlier split, same size, seed 1<br>U-Net, earlier split, same size, seed 2<br>PHD-Net-style, earlier split, same size, seed 1<br>PHD-Net-style, earlier split, same size, seed 2 | code, data | 1 | 18 |
| `R1.ipynb` | A4, cropped frames in the true shape, seed 42<br>A4, cropped frames in the true shape, seed 1<br>A4, cropped frames in the true shape, seed 2<br>PHD-Net-style, cropped frames in the true shape, seed 42<br>PHD-Net-style, cropped frames in the true shape, seed 1<br>PHD-Net-style, cropped frames in the true shape, seed 2 | code, data | 1 | 17 |
| `R2.ipynb` | A4, padded frames in the true shape, seed 42<br>A4, padded frames in the true shape, seed 1<br>A4, padded frames in the true shape, seed 2<br>PHD-Net-style, padded frames in the true shape, seed 42<br>PHD-Net-style, padded frames in the true shape, seed 1<br>PHD-Net-style, padded frames in the true shape, seed 2 | code, data | 1 | 20 |
| `M1.ipynb` | A4, earlier split without MF-Video, seed 42<br>A4, earlier split without MF-Video, seed 1<br>A4, earlier split without MF-Video, seed 2<br>nnU-Net-style, earlier split without MF-Video, seed 42<br>nnU-Net-style, earlier split without MF-Video, seed 1<br>nnU-Net-style, earlier split without MF-Video, seed 2 | code, data | 1 | 17 |
| `M2.ipynb` | DescentNet without MF-Video (D3), earlier split, seed 1<br>DescentNet without MF-Video (D3), earlier split, seed 2 | code, data | 2 | 27 |

The hours are rough times on T4 GPUs in float32, with two GPUs per notebook. `release/review_checks/gpu_time.csv` lists the
measured minutes per epoch.

F1 is the same-size control. The de-duplicated split trains on fewer images than the earlier one (6,735 against 7,768), so
F1 trains U-Net and PHD-Net-style on the earlier split cut at random to at most the number of training images that the
de-duplicated split has from each release (PSFHS 958, MF-Video 2,270, IUGC labelled 345, JNU-IFM 3,162, no unlabelled IUGC
test images), with the validation and test images of the earlier split.

Put the `results_*.zip` files in one folder and build the tables on any computer. `compare_protocols.py` puts F1 in the
section "Same-size control".

```
python scripts/compare_protocols.py --results release/retraining --out protocol_comparison
```

## Training in the true shape

R1 and R2 train A4 and PHD-Net-style on the de-duplicated split with the width of every squeezed frame restored (Finding 3).
R1 keeps the central square of the frame at full height, so the anatomy has the scale of the official test images of IUGC
2025. R2 draws the whole frame on 203 of the 256 rows, on a black ground, and reduces the test images in the same way. The
runner sets `DN_SHAPE=crop` or `pad`, checks the shape of every image and the angles before it trains, and scores the runs with
`scripts/shape_eval.py`, which maps the points and masks back to the grid of all other runs. The paper's runs used the same
code, which their notebooks applied as a patch to an earlier commit of this repository. The results are in
`release/shape/true_shape/`.

```
python scripts/shape_table.py --eval release/shape/true_shape/*.zip --out shape_tables
```

## Training without MF-Video

M1 and M2 repeat Finding 1 without the release that holds the duplicates of 364 JNU-IFM test images. M1 trains A4 and the
nnU-Net-style network on the earlier split without the 2,869 training images of MF-Video, for which the runner sets
`DN_LEAVE_OUT=mfv`. M2 trains the ablation D3, DescentNet without MF-Video, with seeds 1 and 2, since seed 42 is a main run of
the paper. The validation and test images stay those of the earlier split. The paper's runs used the same code, which their
notebooks applied as a patch to an earlier commit of this repository. The results are in `release/without_mfvideo/`.

```
python analysis/without_mfvideo.py --results results_M1.zip results_M2.zip --out every_run.csv
```

## A split by image

S1 (A4) and S2 (the nnU-Net-style network) measure what a split of the MICCAI 2023 challenge images by image does to a score
(Finding 1, Tables 10 and S36). Each trains one network on three draws of the 5,101 images. In every draw the network is trained
twice on equally many images, once after a split by image and once without any near-copy or known patient of a test image, and
both are scored on the same test images. The two notebooks need only the dataset with the releases as input. They fetch the code
at a fixed commit, show the scripts of the experiment in plain cells, and go on from the last finished epoch when the output of
a stopped session is attached. S1 took 8.3 hours and S2 five on two T4 GPUs.

The results are in `release/random_split/`, as scores and logs without weights.

```
python analysis/split_by_image.py
```

`kaggle/make_random_split_notebooks.py` writes the two notebooks from `scripts/random_split.py` and `kaggle/run_random_split.py`.

## Out-of-range zoom test

A4 with scale augmentation was trained with zooms between 0.8 and 1.25, and the zoom test of `protocol_eval.py` uses 0.8
and 1.25, inside that range. The zoom notebooks score nine finished runs on the de-duplicated split again at 0.6, 0.7, 0.8,
1.25, 1.35 and 1.5. They train nothing, so each needs the output of the notebooks that trained its runs.

| Notebook | Runs | Inputs |
|---|---|---|
| `ZA.ipynb` | DescentNet, seed 42<br>A4, seed 42<br>A4, seed 1<br>A4, seed 2<br>A4 + scale augmentation, seed 42 | code, data, the output of A1 and A2 |
| `ZB.ipynb` | DescentNet, seed 2<br>A4 + scale augmentation, seed 1 | code, data, the output of B1 and B2 |
| `ZC.ipynb` | A4 + scale augmentation, seed 2 | code, data, the output of C1 |
| `ZE.ipynb` | DescentNet, seed 1 | code, data, the output of E1 |

The results are in `release/zoom_range/results/`.

```
python scripts/zoom_range.py --results release/zoom_range/results --reference release/retraining --out zoom_range
```

`--reference` is optional. With the zips of the training runs it checks that the unzoomed scores of each run are the same as
when it was first scored, which shows that the right checkpoint was taken.

## The weights of these runs

Each training notebook keeps the best weights of its runs in its output. `W.ipynb` takes them from the outputs that are
attached to it, checks each one against the stored `metrics.json` of the run, and uploads one file per run to the release v1.0
of the repository (`scripts/weights.py pack` and `upload`). `python3 scripts/weights.py get --groups splits,true_shape` brings
the released ones back into `retraining/`, where `scripts/train_paper.py --groups splits,true_shape` finds them and scores them
without training.

## If a session fails

- If `STATUS.md` says that data is missing, it names the release and what to add.
- If the data check failed, `logs/check_data.log` names the images that it could not find.
- If a job failed, `logs/<job>.log` holds its error.
- If Mamba could not be installed, DescentNet and VM-UNet-style wait and the other runs go on. Run the notebook again.
