# Getting the data

The four releases are not part of this repository. `scripts/get_data.py` downloads them from the pages below, compares the two Zenodo files with the md5 that Zenodo gives, unpacks everything into the layout that the code reads, and counts the images. Use each release under its licence.

```bash
python3 scripts/get_data.py
```

Kaggle needs an account. With the `kaggle` command installed and logged in, the script fetches IUGC 2025 too. Otherwise download the zip in a browser and name it.

```bash
python3 scripts/get_data.py --iugc ~/Downloads/archive.zip
```

If you already have the zips, point the script to their folder. They are not changed.

```bash
python3 scripts/get_data.py --files ~/Downloads
```

| Release | Download | Licence | Paper | What it holds |
|---|---|---|---|---|
| PSFHS | [Zenodo, doi:10.5281/zenodo.10969427](https://doi.org/10.5281/zenodo.10969427) | CC BY 4.0 | Chen et al., Scientific Data 2024, [doi:10.1038/s41597-024-03266-4](https://doi.org/10.1038/s41597-024-03266-4) | 1,358 images with masks of the pubic symphysis and the fetal head (MHA files) |
| JNU-IFM | [figshare, doi:10.6084/m9.figshare.14371652](https://doi.org/10.6084/m9.figshare.14371652) | CC BY 4.0 | Lu et al., Data in Brief 2022, [doi:10.1016/j.dib.2022.107904](https://doi.org/10.1016/j.dib.2022.107904) | 6,224 video frames with masks and a frame class |
| MF-Video | [Zenodo, doi:10.5281/zenodo.17655183](https://doi.org/10.5281/zenodo.17655183) | CC BY 4.0 | Niu et al., Scientific Data 2026, [doi:10.1038/s41597-026-06900-5](https://doi.org/10.1038/s41597-026-06900-5) | ultrasound videos with masks (symphysis and head labelled separately) and landmarks on selected frames |
| IUGC 2025 | [Kaggle](https://www.kaggle.com/datasets/aspirexxx/iugc-ultrasound-dataset-miccai-2025) | a non-commercial Creative Commons licence, see the Kaggle page | Bai et al., Medical Image Analysis 2026, [doi:10.1016/j.media.2026.103960](https://doi.org/10.1016/j.media.2026.103960) | 300 labelled training images, 100 validation images, 501 test images with landmarks, and a large unlabelled pool |

The MF-Video record on Zenodo is version 2 (`DatasetV3.zip`). Our copies held the image counts of Table 2 of the paper, and a newer version of a release can differ. The check at the end of this page shows whether the files you have match the split.

## By hand

Put the downloads next to the repository under these names. Training and evaluation accept each release as a zip or as the unpacked folder (the audit needs the folders, which `get_data.py --files` makes from the zips), so `PSFHS.zip` from Zenodo becomes `PSFHS_10969427.zip`, `DatasetV3.zip` becomes `MF_Video.zip`, and the JNU-IFM and IUGC 2025 downloads become `JNU_IFM_dataset.zip` and `IUGC_Ultrasound_Dataset.zip`.

```
data/
  PSFHS_10969427.zip
  JNU_IFM_dataset.zip
  IUGC_Ultrasound_Dataset.zip
  MF_Video.zip
DescentNet/             this repository
```

Other locations go in `configs/config.yaml`, or in the environment variables `PSFHS_PATH`, `JNU_PATH`, `IUGC_PATH` and `MFVIDEO_PATH`.

The code keeps the names of its first version for two releases. `IUGC2024` in the code is the IUGC 2025 landmark release of the paper (folders `Training/Labeled cases`, `Validation` and `Testing`). The MF-Video frames are extracted from the videos once and kept in `cache/`.

The training folder of MF-Video holds 2,575 masks, of which the loader reads 2,569. Their file names end in the frame number and `_6`, and the loader takes a 6 for the ending, so the six masks of a frame number 6 are left out. All runs and the released split were made this way.

## Check that the data is complete

The first command counts the files of each release. The second loads the data as training does and looks up every image of both splits.

```bash
python3 scripts/get_data.py --check
```

```bash
python3 kaggle/check_data.py --protocols benchmark,paper
```

The first lines of any training or evaluation run print how many images each release gave, and in benchmark mode how many images of the split were not found (it should be none).

## Units

All errors in this repository and in the paper are in pixels of the 256 x 256 grid the models see. No release gives a pixel size that is valid for all of its images. JNU-IFM states only the resolution of the scanner, the PSFHS headers hold a placeholder of 1 x 1, MF-Video gives two values that disagree (0.33 and 0.30 mm per pixel) and IUGC 2025 gives none. The paper therefore reports pixels. Columns named `_mm` in the stored results multiply pixels by the spacing the code assumes (0.5 mm per pixel, and 1.0 for PSFHS from its headers). They are not physical distances.

## The shape of the images

The frames of PSFHS and MF-Video, the labelled training images of IUGC 2025 and batch 2 of its validation images (file names that start with `2_`) were squeezed into a square, to about 79% of their width. An angle changes when only one axis is scaled, so multiply every x coordinate of these images by 1.262 before an AoP is read, or resize the image to 1.262 times its width. JNU-IFM keeps the size of the original frame. The official test images of IUGC 2025 and batch 4 of its validation images are squares in their true shape. `release/shape/labels_shape.csv` has the AoP of all 3,816 labels with the width restored.

By default the loader resizes every image to 256 x 256 pixels, as in most runs of the paper, which also squeezes the frames of JNU-IFM. `DN_SHAPE=crop` or `DN_SHAPE=pad` trains and scores a network on frames in their true shape instead (Finding 3).

## Stated origin of the shared recordings

All 2,569 frames of the MF-Video training folder carry the recording time of one of 56 JNU-IFM videos. The JNU-IFM paper names NanFang Hospital and a Youkey D8 probe for these videos. The MF-Video paper names the ObEye scanner for its training set and lists it for the First Affiliated Hospital of Jinan University. Dr. Jieyun Bai, a corresponding author of these papers, confirmed that Youkey D8 and ObEye are different versions of the same ultrasound device, while the hospital would have to be checked against the original records (personal communication, 31 December 2026). Do not treat the two releases as separate hospitals or scanners.

PSFHS and JNU-IFM also share patients. The 313 ObEye images of PSFHS come from 84 patients, and 148 of them have a duplicate in JNU-IFM, which shows 40 of its 51 patients. Dr. Bai confirmed that the two groups overlap. The files do not name the patients of the other 165 images, so do not treat PSFHS as a set of new patients for a network trained on JNU-IFM.
