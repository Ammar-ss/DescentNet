# De-duplicated benchmark split (r >= 0.95, all pairs)

`benchmark_split.csv` holds the split as it was drawn. Leave the 333 images of `test_set_aside.csv` out of its test part. 328 of them show three patients who also have images in the training part (seven are PSFHS images, whose duplicates in JNU-IFM show two of the three), and five became near-copies of training images once crops, shifts and mirroring were reversed. The scores in the paper use the 2,497 images that remain.

| subset | images | train | val | test | test, set aside |
|---|---:|---:|---:|---:|---:|
| PSFHS | 1358 | 958 | 132 | 257 | 11 |
| JNU-IFM | 6224 | 3845 | 839 | 1274 | 266 |
| MFV-train | 2569 | 2070 | 126 | 317 | 56 |
| MFV-val | 40 | 33 | 0 | 7 | 0 |
| MFV-test | 300 | 167 | 47 | 86 | 0 |
| IUGC25-train-labelled | 300 | 300 | 0 | 0 | 0 |
| IUGC25-val | 100 | 45 | 0 | 55 | 0 |
| IUGC25-test | 501 | 0 | 0 | 501 | 0 |
| total | 11392 | 7418 | 1144 | 2497 | 333 |

Check: the most similar train or val image of any of the 2,497 test images has r = 0.9495.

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

IUGC 2025 unlabelled images that are near-copies of an image first assigned to the test part: 4327 (listed in unlabelled_pool_near_copies_of_test.csv; drop them before any training on the unlabelled pool).
