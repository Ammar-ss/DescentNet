# Out-of-range zoom test

Runs read: 9 (A4 s1, A4 s2, A4 s42, A4 + scale aug. s1, A4 + scale aug. s2, A4 + scale aug. s42, DescentNet s1, DescentNet s2, DescentNet s42). All nine runs are present.

Training range of the scale augmentation: 0.8 to 1.25. Mean ± SD over seeds. AoP on the held-out IUGC 2025 images whose AoP points stay inside the zoomed frame; change is from the same images unzoomed (degrees, lower is better). Dice change on the test images with masks.

| network | zoom | inside_training_range | seeds | n_aop | aop_mae_zoom | aop_mae_change | n_dice | dice_change |
|---|---|---|---|---|---|---|---|---|
| A4 | 0.6 | False | 3 | 501 | 36.272 ± 2.327 | 30.084 ± 2.328 | 1911 | -0.269 ± 0.028 |
| A4 | 0.7 | False | 3 | 501 | 18.182 ± 2.587 | 11.995 ± 2.611 | 1911 | -0.100 ± 0.026 |
| A4 | 0.8 | True | 3 | 501 | 16.566 ± 3.158 | 10.379 ± 3.212 | 1911 | -0.032 ± 0.003 |
| A4 | 1.25 | True | 3 | 466 | 17.698 ± 1.631 | 11.365 ± 1.495 | 1911 | -0.020 ± 0.001 |
| A4 | 1.35 | False | 3 | 247 | 21.448 ± 4.089 | 14.134 ± 4.273 | 1911 | -0.031 ± 0.002 |
| A4 | 1.5 | False | 3 | 45 | 16.924 ± 5.983 | 8.810 ± 6.347 | 1911 | -0.066 ± 0.006 |
| A4 + scale aug. | 0.6 | False | 3 | 501 | 11.153 ± 2.497 | 5.895 ± 2.347 | 1911 | -0.053 ± 0.015 |
| A4 + scale aug. | 0.7 | False | 3 | 501 | 7.158 ± 0.466 | 1.900 ± 0.363 | 1911 | -0.012 ± 0.003 |
| A4 + scale aug. | 0.8 | True | 3 | 501 | 5.968 ± 0.441 | 0.709 ± 0.324 | 1911 | -0.003 ± 0.001 |
| A4 + scale aug. | 1.25 | True | 3 | 466 | 6.927 ± 0.128 | 1.525 ± 0.313 | 1911 | 0.002 ± 0.001 |
| A4 + scale aug. | 1.35 | False | 3 | 247 | 10.111 ± 0.683 | 4.239 ± 0.842 | 1911 | 0.001 ± 0.002 |
| A4 + scale aug. | 1.5 | False | 3 | 45 | 11.182 ± 0.966 | 4.568 ± 0.792 | 1911 | -0.010 ± 0.004 |
| DescentNet | 0.6 | False | 3 | 501 | 28.136 ± 8.604 | 22.211 ± 8.399 | 1911 | -0.250 ± 0.028 |
| DescentNet | 0.7 | False | 3 | 501 | 13.789 ± 2.251 | 7.864 ± 2.043 | 1911 | -0.092 ± 0.023 |
| DescentNet | 0.8 | True | 3 | 501 | 15.875 ± 2.583 | 9.950 ± 2.375 | 1911 | -0.030 ± 0.006 |
| DescentNet | 1.25 | True | 3 | 466 | 14.274 ± 1.810 | 8.229 ± 2.006 | 1911 | -0.021 ± 0.002 |
| DescentNet | 1.35 | False | 3 | 247 | 17.481 ± 1.309 | 10.607 ± 1.536 | 1911 | -0.034 ± 0.002 |
| DescentNet | 1.5 | False | 3 | 45 | 15.861 ± 1.696 | 7.518 ± 1.931 | 1911 | -0.071 ± 0.007 |

## Paired comparisons (each image averaged over seeds; 95% bootstrap intervals)

| metric | zoom | inside_training_range | comparison | images | first | second | difference | ci_low | ci_high | resampled |
|---|---|---|---|---|---|---|---|---|---|---|
| aop_abs_error | 0.6 | False | A4 + scale aug. minus A4 | 501 | 11.1531 | 36.2716 | -25.1185 | -27.3046 | -22.8920 | images |
| aop_abs_error | 0.6 | False | A4 + scale aug. minus DescentNet | 501 | 11.1531 | 28.1364 | -16.9832 | -18.7026 | -15.2309 | images |
| aop_abs_error | 0.6 | False | DescentNet minus A4 | 501 | 28.1364 | 36.2716 | -8.1353 | -10.2172 | -6.0912 | images |
| aop_abs_error | 0.7 | False | A4 + scale aug. minus A4 | 501 | 7.1584 | 18.1819 | -11.0234 | -12.4707 | -9.6489 | images |
| aop_abs_error | 0.7 | False | A4 + scale aug. minus DescentNet | 501 | 7.1584 | 13.7893 | -6.6309 | -7.7007 | -5.5580 | images |
| aop_abs_error | 0.7 | False | DescentNet minus A4 | 501 | 13.7893 | 18.1819 | -4.3925 | -5.5635 | -3.2846 | images |
| aop_abs_error | 0.8 | True | A4 + scale aug. minus A4 | 501 | 5.9678 | 16.5665 | -10.5987 | -12.0426 | -9.2777 | images |
| aop_abs_error | 0.8 | True | A4 + scale aug. minus DescentNet | 501 | 5.9678 | 15.8747 | -9.9069 | -11.3705 | -8.4858 | images |
| aop_abs_error | 0.8 | True | DescentNet minus A4 | 501 | 15.8747 | 16.5665 | -0.6918 | -1.4995 | 0.0940 | images |
| aop_abs_error | 1.25 | True | A4 + scale aug. minus A4 | 466 | 6.9268 | 17.6984 | -10.7716 | -12.8123 | -8.8111 | images |
| aop_abs_error | 1.25 | True | A4 + scale aug. minus DescentNet | 466 | 6.9268 | 14.2739 | -7.3471 | -8.9068 | -5.8633 | images |
| aop_abs_error | 1.25 | True | DescentNet minus A4 | 466 | 14.2739 | 17.6984 | -3.4245 | -4.8206 | -2.1000 | images |
| aop_abs_error | 1.35 | False | A4 + scale aug. minus A4 | 247 | 10.1109 | 21.4477 | -11.3368 | -13.8448 | -8.8140 | images |
| aop_abs_error | 1.35 | False | A4 + scale aug. minus DescentNet | 247 | 10.1109 | 17.4809 | -7.3699 | -9.7218 | -4.9342 | images |
| aop_abs_error | 1.35 | False | DescentNet minus A4 | 247 | 17.4809 | 21.4477 | -3.9669 | -6.3903 | -1.7443 | images |
| aop_abs_error | 1.5 | False | A4 + scale aug. minus A4 | 45 | 11.1815 | 16.9243 | -5.7428 | -11.6159 | 1.6808 | images |
| aop_abs_error | 1.5 | False | A4 + scale aug. minus DescentNet | 45 | 11.1815 | 15.8607 | -4.6791 | -9.8402 | 1.0381 | images |
| aop_abs_error | 1.5 | False | DescentNet minus A4 | 45 | 15.8607 | 16.9243 | -1.0637 | -5.9923 | 3.7226 | images |
| dice | 0.6 | False | A4 + scale aug. minus A4 | 1911 | 0.8700 | 0.6495 | 0.2206 | 0.1735 | 0.2637 | recordings |
| dice | 0.6 | False | A4 + scale aug. minus DescentNet | 1911 | 0.8700 | 0.6701 | 0.1999 | 0.1561 | 0.2422 | recordings |
| dice | 0.6 | False | DescentNet minus A4 | 1911 | 0.6701 | 0.6495 | 0.0206 | 0.0061 | 0.0339 | recordings |
| dice | 0.7 | False | A4 + scale aug. minus A4 | 1911 | 0.9106 | 0.8187 | 0.0919 | 0.0661 | 0.1187 | recordings |
| dice | 0.7 | False | A4 + scale aug. minus DescentNet | 1911 | 0.9106 | 0.8283 | 0.0823 | 0.0609 | 0.1041 | recordings |
| dice | 0.7 | False | DescentNet minus A4 | 1911 | 0.8283 | 0.8187 | 0.0096 | 0.0019 | 0.0178 | recordings |
| dice | 0.8 | True | A4 + scale aug. minus A4 | 1911 | 0.9198 | 0.8869 | 0.0329 | 0.0219 | 0.0443 | recordings |
| dice | 0.8 | True | A4 + scale aug. minus DescentNet | 1911 | 0.9198 | 0.8902 | 0.0296 | 0.0199 | 0.0392 | recordings |
| dice | 0.8 | True | DescentNet minus A4 | 1911 | 0.8902 | 0.8869 | 0.0033 | -0.0007 | 0.0074 | recordings |
| dice | 1.25 | True | A4 + scale aug. minus A4 | 1911 | 0.9252 | 0.8993 | 0.0259 | 0.0183 | 0.0356 | recordings |
| dice | 1.25 | True | A4 + scale aug. minus DescentNet | 1911 | 0.9252 | 0.8990 | 0.0262 | 0.0182 | 0.0360 | recordings |
| dice | 1.25 | True | DescentNet minus A4 | 1911 | 0.8990 | 0.8993 | -0.0003 | -0.0032 | 0.0021 | recordings |
| dice | 1.35 | False | A4 + scale aug. minus A4 | 1911 | 0.9233 | 0.8878 | 0.0356 | 0.0241 | 0.0508 | recordings |
| dice | 1.35 | False | A4 + scale aug. minus DescentNet | 1911 | 0.9233 | 0.8862 | 0.0371 | 0.0254 | 0.0532 | recordings |
| dice | 1.35 | False | DescentNet minus A4 | 1911 | 0.8862 | 0.8878 | -0.0016 | -0.0052 | 0.0018 | recordings |
| dice | 1.5 | False | A4 + scale aug. minus A4 | 1911 | 0.9130 | 0.8525 | 0.0605 | 0.0467 | 0.0779 | recordings |
| dice | 1.5 | False | A4 + scale aug. minus DescentNet | 1911 | 0.9130 | 0.8490 | 0.0640 | 0.0498 | 0.0809 | recordings |
| dice | 1.5 | False | DescentNet minus A4 | 1911 | 0.8490 | 0.8525 | -0.0035 | -0.0097 | 0.0033 | recordings |

## Checkpoint check: unzoomed scores against the first scoring of each run

(differences near zero show that the zoom notebook scored the same checkpoint)

| run | found | images | max_abs_diff_dice | max_abs_diff_landmark_error_px | max_abs_diff_aop_error |
|---|---|---|---|---|---|
| abl_A4 s1 | True | 2467 | 0.000000 | 0.000000 | 0.000000 |
| abl_A4 s2 | True | 2467 | 0.000000 | 0.000000 | 0.000000 |
| abl_A4 s42 | True | 2467 | 0.000000 | 0.000000 | 0.000000 |
| abl_A4_scale s1 | True | 2467 | 0.000000 | 0.000000 | 0.000000 |
| abl_A4_scale s2 | True | 2467 | 0.000000 | 0.000000 | 0.000000 |
| abl_A4_scale s42 | True | 2467 | 0.000000 | 0.000000 | 0.000000 |
| main s1 | True | 2467 | 0.000000 | 0.000000 | 0.000000 |
| main s2 | True | 2467 | 0.000000 | 0.000000 | 0.000000 |
| main s42 | True | 2467 | 0.000000 | 0.000000 | 0.000000 |
