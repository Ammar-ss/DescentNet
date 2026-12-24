# One landmark order for all four releases

The releases store the same landmarks in different ways. MF-Video stores points as (y, x). IUGC 2025 names a right and a left symphysis end and lists the two ends in the opposite order to MF-Video, and it stores its single head point in different columns in its training and validation files. A model trained on several releases usually reads every file in the order its columns appear, and is then taught that the same anatomical point lies in two places.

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

Each release ships its own AoP for every image. For every release the AoP was recomputed from its points under every possible reading of the file (the order of the point slots, and (x, y) against (y, x)), and the reading that reproduces the release's own angles was kept. The chosen readings reproduce them with a median error of 0.00 degrees.

| Release | Reading |
|---|---|
| MF-Video | PS1 and PS2 as stored, FH2 as stored (the tangent point), points stored as (y, x) |
| IUGC 2025 | the two symphysis ends swapped, and the single head point moved to FH2 (it is called FH1 in the training CSV and FH2 in the validation CSV) |
| PSFHS, JNU-IFM | no landmarks, masks only |

## Where it is in the code

- `src/descentnet/data.py` swaps the symphysis ends of IUGC 2025 and moves its head point to FH2, in the IUGC loader (the comment that starts with `harmonise IUGC with MF-Video`).
- `landmark_clinical` in `src/descentnet/metrics.py` always takes the AoP at FH2.
- `scripts/check_aop.py` recomputes each release's AoP from its points and compares it with the release's own values.
- `release/audit_out/step5/iugc_test_sizes.csv` gives, for every IUGC 2025 test image, the AoP from its points on the 256 x 256 grid next to the AoP in the release's file.

All models of the paper that learn landmarks were trained with this convention. Models trained on the files as they come, with the mixed order, are in `release/runs_original_landmark_order/` (Finding 3).
