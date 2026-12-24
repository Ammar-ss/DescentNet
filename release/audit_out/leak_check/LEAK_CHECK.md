# Leak check of the released split

2026-12-21 20:21; thumbnails: the step 6 cache (out/step6/thumbs.npz)

Closest training or validation image of any test image: r = 0.9500 (matches the split's 0.9500).

## Test images with a training or validation image at or above each threshold

"image": the image itself; "unit": every test image of a merged unit that holds such an image. Official IUGC 2025 test images are flagged, not removed.

| threshold | rule | images_leaving_test | leaving_PSFHS | leaving_JNU-IFM | leaving_MF-Video | leaving_IUGC 2025 | units_leaving | iugc_test_flagged |
|---|---|---|---|---|---|---|---|---|
| 0.9 | image | 398 | 150 | 181 | 67 | 0 | 102 | 0 |
| 0.9 | unit | 1572 | 199 | 1061 | 312 | 0 | 102 | 0 |
| 0.91 | image | 300 | 129 | 124 | 47 | 0 | 89 | 0 |
| 0.91 | unit | 1553 | 185 | 1061 | 307 | 0 | 89 | 0 |
| 0.92 | image | 211 | 99 | 79 | 33 | 0 | 71 | 0 |
| 0.92 | unit | 1273 | 161 | 859 | 253 | 0 | 71 | 0 |
| 0.93 | image | 128 | 66 | 52 | 10 | 0 | 53 | 0 |
| 0.93 | unit | 931 | 128 | 597 | 206 | 0 | 53 | 0 |
| 0.94 | image | 43 | 34 | 9 | 0 | 0 | 31 | 0 |
| 0.94 | unit | 576 | 86 | 374 | 116 | 0 | 31 | 0 |
| 0.95 | image | 1 | 1 | 0 | 0 | 0 | 1 | 0 |
| 0.95 | unit | 1 | 1 | 0 | 0 | 0 | 1 | 0 |

## r on pairs with a known answer

| kind | n | >= 0.90 | >= 0.93 | >= 0.95 | >= 0.99 | min | median | max |
|---|---|---|---|---|---|---|---|---|
| different patients (JNU-IFM, videos >= 3 days apart), closest frame per frame | 6224 | 0.062 | 0.0125 | 0.0026 | 0.0 | 0.5432 | 0.8298 | 0.963 |
| adjacent labelled frames of one JNU-IFM video | 6146 | 0.8627 | 0.8163 | 0.7665 | 0.4631 | 0.0887 | 0.9882 | 1.0 |
| made copy: jpeg_q50 | 240 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9994 | 0.9999 | 1.0 |
| made copy: resized_half | 240 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9994 | 1.0 | 1.0 |
| made copy: resized_512 | 240 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9998 | 1.0 | 1.0 |
| made copy: brighter_25pct | 240 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9939 | 0.9989 | 1.0 |
| made copy: gamma_0.7 | 240 | 1.0 | 1.0 | 1.0 | 0.0125 | 0.9711 | 0.9825 | 0.9905 |
| made copy: cropped_2pct_each_side | 240 | 0.7583 | 0.4792 | 0.2458 | 0.0 | 0.7379 | 0.9296 | 0.9775 |
| made copy: cropped_5pct_each_side | 240 | 0.025 | 0.0042 | 0.0 | 0.0 | 0.4608 | 0.7901 | 0.9305 |
| made copy: marks_and_text | 240 | 1.0 | 1.0 | 1.0 | 0.6917 | 0.9504 | 0.9942 | 0.9995 |
| made copy: mix_crop_bright_resize_jpeg | 240 | 0.0292 | 0.0 | 0.0 | 0.0 | 0.4669 | 0.7921 | 0.9271 |

total time 11 s
