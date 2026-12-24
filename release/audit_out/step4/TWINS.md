# Closest training image of every test image (exact, whole training split)

Correlation of 64 x 64 grey thumbnails (1 = the same picture), as in the overlap check. "Has labels" = the training twin has a mask or landmarks.

| set | dataset | images | closest training image 0.95 or more | twin (0.99 or more) | twin that has labels | twins from the same dataset | twins from another dataset | the image itself is in training without labels |
|---|---|---|---|---|---|---|---|---|
| in-split test | IUGC2024 | 94 | 27 (28.7%) | 26 (27.7%) | 26 (27.7%) | 0 | 26 | 0 |
| in-split test | JNU-IFM | 596 | 458 (76.8%) | 378 (63.4%) | 378 (63.4%) | 0 | 378 | 0 |
| in-split test | MF-Video | 40 | 29 (72.5%) | 28 (70.0%) | 28 (70.0%) | 1 | 27 | 0 |
| in-split test | PSFHS | 127 | 90 (70.9%) | 23 (18.1%) | 23 (18.1%) | 10 | 13 | 0 |
| in-split test | all | 857 | 604 (70.5%) | 455 (53.1%) | 455 (53.1%) | 11 | 444 | 0 |
| IUGC Testing (held out) | IUGC2024 | 501 | 25 (5.0%) | 16 (3.2%) | 0 (0.0%) | 16 | 0 | 388 |
| IUGC Testing (held out) | all | 501 | 25 (5.0%) | 16 (3.2%) | 0 (0.0%) | 16 | 0 | 388 |
