# Shape of the images

Files behind Finding 3 of the paper (squeezed images), and behind Table S21. Everything is text derived from the four releases and from the trained networks. No image is included.

| File | Contents | Script |
|---|---|---|
| `image_shape.csv` | the factor by which the width of every measured image or video has to be multiplied to make its sector round, with the residuals of the fit and whether the fit is clean (1,419 of 3,111), Table S10 | `audit/image_shape.py` |
| `labels_shape.csv` | the landmarks of all 3,816 labelled images of MF-Video and IUGC 2025 in the checked order, with the AoP in the release, the AoP computed again and the AoP with the width restored, Tables S11 and S28 | `audit/label_angles.py` |
| `squeeze_runs.csv` | scores of every run on the 501 held-out images in their true shape, squeezed and at other widths (Tables 10 and S31) | `audit/squeeze_test.py` |
| `squeeze_points.csv.gz` | the points of every run and image, in pixels of the 256 x 256 image in its true shape | `audit/squeeze_test.py` |
| `first_runs_points.csv.gz` | the points of nine networks that were trained on the label files as shipped (Table S21) | `analysis/held_out_orders.py` |
| `true_shape/results_R1.zip`, `results_R2.zip` | the 12 runs of A4 and PHD-Net-style trained with the width of every frame restored, R1 on cropped and R2 on padded frames, three seeds each. Per-image scores and points (`per_image.csv`), the points at other widths of the test image (`widths.csv`), training logs and `metrics.json`, without weights and masks | `kaggle/notebooks/R1.ipynb`, `R2.ipynb`, `scripts/shape_eval.py` |
| `true_shape/shape_runs.csv`, `shape_means.csv`, `shape_differences.csv` | every run under every condition, the mean and SD of the three runs, and the difference to the runs on squeezed frames with its 95% interval (Tables 10, S31 and S32) | `scripts/shape_table.py` |

Restore the width before an angle is read. For PSFHS, MF-Video, the labelled training images of IUGC 2025 and batch 2 of its validation images (file names that start with `2_`), multiply every x coordinate by 1.262, or resize the image to 1.262 times its width. The official test images of IUGC 2025 and batch 4 of its validation images keep the true shape.

```
python3 audit/image_shape.py --self-test
```

```
python3 audit/label_angles.py --out release/shape/labels_shape.csv
```

```
python3 audit/squeeze_test.py --model abl_A4 --weights PATH/abl_A4_best.pth
```

```
python3 analysis/held_out_orders.py
```

```
python3 scripts/shape_table.py --eval release/shape/true_shape/*.zip --out shape_tables
```
