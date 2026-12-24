# DescentNet with one part switched off at test time

No retraining: these settings show how much the trained model relies on each part, not whether the part helps training. Single forward pass (no flip TTA), true dataset label unless the setting says otherwise. p: paired Wilcoxon against the reference row (absolute AoP error, landmark error, Dice).

| setting | what is switched off | held-out AoP error (deg) | p | held-out landmark px | p | Dice JNU-IFM (96) | p | Dice PSFHS (127) | p | Dice MF-Video (40) | p | HD95 outline px |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | DescentNet as tested (true dataset label), single pass | 5.11 |  | 6.26 |  | 0.9686 |  | 0.9597 |  | 0.9029 |  | 6.36 |
| no_label | no dataset label: CDFR gates averaged | 5.07 | <0.001 | 6.26 | 0.12 | 0.9696 | 0.014 | 0.9600 | 0.97 | 0.9024 | 0.4 | 6.37 |
| cdfr_gate_off | CDFR gate removed: bottleneck output = refined features | 5.04 | <0.001 | 6.28 | 1 | 0.9690 | 0.69 | 0.9599 | 0.81 | 0.9019 | 0.62 | 6.45 |
| dras_off | D-RAS off in all four encoder stages (no spacing input) | 5.20 | 0.025 | 6.31 | 0.0049 | 0.9662 | <0.001 | 0.9538 | <0.001 | 0.9043 | 0.012 | 6.86 |
| dras_gates_off | D-RAS direction gates fixed at 1 (scale and shift kept) | 5.13 | 0.51 | 6.26 | 0.044 | 0.9686 | 0.9 | 0.9596 | 0.32 | 0.9030 | 0.97 | 6.36 |
| dras_affine_off | D-RAS scale and shift off (direction gates kept) | 5.20 | 0.025 | 6.31 | 0.0079 | 0.9663 | <0.001 | 0.9539 | <0.001 | 0.9045 | 0.0064 | 6.80 |
| dras_content_off | D-RAS content part of the code set to zero | 5.11 | 0.097 | 6.26 | 0.17 | 0.9687 | 0.75 | 0.9596 | 0.17 | 0.9030 | 0.92 | 6.42 |
| spacing_05_all | spacing 0.5 for every image (PSFHS normally gets 1.0) | 5.11 |  | 6.26 |  | 0.9686 |  | 0.9514 | <0.001 | 0.9029 |  | 6.87 |
| enc_mamba_off_12 | encoder Mamba branch off in stages 1 and 2 | 5.22 | 0.019 | 6.34 | 0.0082 | 0.9681 | 0.05 | 0.9587 | 0.0048 | 0.9017 | 0.9 | 6.47 |
| enc_mamba_off_34 | encoder Mamba branch off in stages 3 and 4 | 5.21 | 0.41 | 6.45 | <0.001 | 0.9681 | 0.028 | 0.9561 | 0.0026 | 0.9041 | 0.93 | 6.72 |
| dec_mamba_off | Mamba residuals off in both decoders and in DPAF | 5.19 | 0.094 | 6.31 | 0.45 | 0.8576 | <0.001 | 0.9285 | <0.001 | 0.8530 | <0.001 | 23.45 |
| dpaf_attention_off | DPAF channel and spatial attention off (weights = 1) | 5.11 |  | 6.26 |  | 0.8682 | <0.001 | 0.9401 | <0.001 | 0.8769 | 0.037 | 31.43 |
