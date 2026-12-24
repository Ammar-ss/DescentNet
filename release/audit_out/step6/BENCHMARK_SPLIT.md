# De-duplicated benchmark split (r >= 0.95, all pairs)

2026-12-07 08:19, step6.py 2026-12-05

| subset | images | train | val | test |
|---|---|---|---|---|
| PSFHS | 1358 | 958 | 132 | 268 |
| JNU-IFM | 6224 | 3845 | 839 | 1540 |
| MFV-train | 2569 | 2070 | 126 | 373 |
| MFV-val | 40 | 33 | 0 | 7 |
| MFV-test | 300 | 167 | 47 | 86 |
| IUGC25-train-labelled | 300 | 300 | 0 | 0 |
| IUGC25-val | 100 | 45 | 0 | 55 |
| IUGC25-test | 501 | 0 | 0 | 501 |

Check: most similar train or val image of any test image: r = 0.9500.

Merged units: 774. Largest 10:

| images | recordings | releases | split |
|---|---|---|---|
| 5970 | 221 | IUGC 2025, JNU-IFM, MF-Video, PSFHS | train |
| 472 | 1 | IUGC 2025 | test |
| 318 | 102 | IUGC 2025, MF-Video | train |
| 239 | 5 | JNU-IFM, MF-Video, PSFHS | test |
| 217 | 5 | JNU-IFM, MF-Video, PSFHS | test |
| 185 | 7 | JNU-IFM, MF-Video, PSFHS | test |
| 162 | 10 | JNU-IFM, MF-Video, PSFHS | test |
| 151 | 11 | JNU-IFM, MF-Video, PSFHS | train |
| 132 | 5 | JNU-IFM, MF-Video, PSFHS | test |
| 126 | 2 | JNU-IFM, MF-Video | test |

IUGC 2025 unlabelled images that are near-copies of a test image: 4327 (listed in unlabelled_pool_near_copies_of_test.csv; drop them before any training on the unlabelled pool).
