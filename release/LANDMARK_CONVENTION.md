# One landmark order for all four releases

The releases store the same landmarks in different ways. MF-Video stores points as (y, x). IUGC 2025 lists the two symphysis ends in the opposite order to MF-Video, and its single head point has one name in the training file (`FH1`) and another in the validation and test files (`AOP Tangency`). A loader that goes by the names or the positions of the columns then teaches a network that the same anatomical point lies in two places. The two releases even share labelled images. All 300 labelled training images of IUGC 2025 and 45 of its 100 validation images are labelled frames of MF-Video, with the same three points to the pixel and the two symphysis ends in reverse order.

## The convention used in the paper and in this code

| Name | Point |
|---|---|
| PS1 | upper end of the pubic symphysis |
| PS2 | lower end of the pubic symphysis |
| FH1 | head point for the head-symphysis distance (MF-Video only) |
| FH2 | the point where the line from PS2 touches the fetal skull (the AoP tangent point) |

The AoP is the angle at PS2 between the symphysis axis and the line to FH2.

```
AoP = arccos( (PS1 - PS2) . (FH2 - PS2) / ( |PS1 - PS2| |FH2 - PS2| ) )
```

## How the reading of each file was chosen

MF-Video and IUGC 2025 ship an AoP for every labelled image. The AoP was recomputed from the points for every order of the point slots, and the order that reproduces the release's own angles was kept. The chosen orders reproduce them with a median error of 0.00 degrees.

The AoP cannot show whether a file stores (x, y) or (y, x), because exchanging the two mirrors the image and leaves the angle unchanged. For MF-Video this comes from its documentation and was checked on the masks. Read as (y, x), both symphysis ends of all 2,915 labelled frames lie on the symphysis mask or within 5 pixels of it (512 x 512 image).

| Release | Reading |
|---|---|
| MF-Video | PS1 and PS2 as stored, FH2 as stored (the tangent point), points stored as (y, x) |
| IUGC 2025 | the two symphysis ends swapped, and the single head point moved to FH2 (it is called `FH1` in the training file and `AOP Tangency` in the validation and test files) |
| PSFHS, JNU-IFM | no landmarks, masks only |

## Where it is in the code

- `src/descentnet/data.py` swaps the symphysis ends of IUGC 2025 and moves its head point to FH2, in the IUGC loader (the comment that starts with `harmonise IUGC with MF-Video`).
- `landmark_clinical` in `src/descentnet/metrics.py` always takes the AoP at FH2.
- `scripts/check_aop.py` recomputes each release's AoP from its points and compares it with the release's own values.
- `release/audit_out/step5/iugc_test_sizes.csv` gives, for every IUGC 2025 test image, the AoP from its points on the 256 x 256 grid next to the AoP in the release's file.

All models of the paper that learn landmarks were trained with this convention. Models trained on the files as they come, with the mixed order, are in `release/runs_original_landmark_order/` (Finding 3).
