# Figures

`plot_data/` holds the stored results that the plots read. `make_plot_data.py` builds it from `release/`. Nothing is recomputed from images. The figures that show ultrasound images need your own copies of the releases.

| Paper figure | Drawn by |
|---|---|
| `fig_teaser` (Fig. 2), `fig_overlap` (Fig. 3), `fig_twins` (Fig. 7), `fig_aop_agreement` (Fig. 11), `fig_masks` (Fig. S4), `fig_threshold` (Fig. S6), `fig_code` (Fig. S7), `fig_zoom` (Fig. S8), `fig_decoder` (Fig. S9) | `make_graphs.py` |
| `fig_aop_geometry_col` (Fig. 1) | `make_aop_figure.py`, from `fig_qual_landmarks.pdf` |
| `fig_benchmark_build` (Fig. 4), `fig_arch_descentnet` (Fig. 5), `fig_modules_descentnet` (Fig. S2), `fig_aop_geometry` (Fig. S3) | drawn by hand in draw.io, sources in `drawio/` |
| `fig_qual_twins` (Fig. 6), `fig_qual_masks` (Fig. 10), `fig_qual_landmarks` (Fig. 12) | `audit/step7.py`, the figure with the duplicates then recomposed by `redraw_twins.py` |
| `fig_shape` (Fig. 8) | `make_shape_figure.py`, from `release/shape/` and images of the releases |
| `fig_trueshape` (Fig. 9), `figS_frames_padded` (Fig. S12) | `make_true_shape_figure.py`, from `release/shape/` and images of the releases |
| `fig_maps_masks` (Fig. S5), `fig_maps_landmarks` (Fig. S10) | `audit/step8.py` |
| `fig_outline` (Fig. S11) | `make_outline_figure.py`, from `release/outline_reading/` and the images of the official IUGC 2025 test set |
| `figS_twin_gallery` (Fig. S1), `figS_gallery_landmarks` (Fig. S13), `figS_gallery_masks` (Fig. S14) | `make_supp_panels.py`, from the renders of `audit/step10.py` (part D) and `audit/dataset_overlap_audit.py` |
| `fig_xai`, `fig_maps_encoder` | `make_graphs.py` and `audit/step8.py`, not in the paper |

## Run

`python3 reproduce.py` does this for all graphs and writes to `rebuilt/figures/`. To draw into this folder instead, use the three commands below. The first command builds the comparison of the two splits from the released scores, and the second the files in `plot_data/`. Their outputs are already here, so you can skip both.

```bash
python3 -I analysis/three_run_means.py . release/retraining release/single_run
```

```bash
python3 figures/make_plot_data.py . figures/plot_data
```

```bash
python3 figures/make_graphs.py figures/plot_data release/single_run figures/out
```

The third command writes each graph as a PDF and a PNG. `make_aop_figure.py` and `redraw_twins.py` need the program `pdfimages` of poppler. The graphs need numpy, pandas, matplotlib and pillow. Panel (c) of `fig_xai` shows images of the releases, which are not included, so it stays empty unless you set `XAI_CROPS` (see the note in the script).

The two figures on the shape of the frames need the images.

```bash
python3 figures/make_true_shape_figure.py ../data release figures/out
```
