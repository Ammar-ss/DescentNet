# Figures

`plot_data/` holds the stored results that the plots read. `make_plot_data.py` builds it from `release/`. Nothing is recomputed from images. The figures that show ultrasound images need your own copies of the releases.

| Paper figure | Drawn by |
|---|---|
| `fig_teaser` (Fig. 2), `fig_overlap` (Fig. 3), `fig_twins` (Fig. 6), `fig_aop_agreement` (Fig. 10), `fig_masks`, `fig_threshold`, `fig_code`, `fig_zoom`, `fig_decoder`, `fig_xai` (supplement) | `make_graphs.py` |
| `fig_aop_geometry_col` (Fig. 1) | `make_aop_figure.py`, from `fig_qual_landmarks.pdf` |
| `fig_benchmark_build` (Fig. 4), `fig_arch_descentnet` (Fig. 5), `fig_modules_descentnet`, `fig_aop_geometry` (supplement) | drawn by hand in draw.io, sources in `drawio/` |
| `fig_qual_twins` (Fig. 7), `fig_qual_masks` (Fig. 8), `fig_qual_landmarks` (Fig. 11) | `audit/step7.py`, the figure with the duplicates then recomposed by `redraw_twins.py` |
| `fig_maps_masks` (Fig. 9), `fig_maps_landmarks` (Fig. 12), `fig_maps_encoder` (supplement) | `audit/step8.py` |
| `fig_outline` (Fig. 13) | `make_outline_figure.py`, from `release/outline_reading/` and the images of the official IUGC 2025 test set |
| `figS_gallery_landmarks`, `figS_gallery_masks`, `figS_twin_gallery` (supplement) | `make_supp_panels.py`, from the renders of `audit/step10.py` (part D) and `audit/dataset_overlap_audit.py` |

## Run

`python3 reproduce.py` does this for all graphs and writes to `rebuilt/figures/`. To draw into this folder instead, use the three commands below. The first command builds the comparison of the two splits from the released scores, and the second the files in `plot_data/`. Their outputs are already here, so you can skip both.

```bash
python3 -I analysis/single_run.py . release/retraining release/single_run
```

```bash
python3 figures/make_plot_data.py . figures/plot_data
```

```bash
python3 figures/make_graphs.py figures/plot_data release/single_run figures/out
```

The third command writes each graph as a PDF and a PNG. `make_aop_figure.py` and `redraw_twins.py` need the program `pdfimages` of poppler. The graphs need numpy, pandas, matplotlib and pillow. Panel (c) of `fig_xai` shows images of the releases, which are not included, so it stays empty unless you set `XAI_CROPS` (see the note in the script).
