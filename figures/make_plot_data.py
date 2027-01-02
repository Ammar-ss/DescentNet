#!/usr/bin/env python
"""Rebuild every file of figures/plot_data/ from the files in release/ (no GPU, no images).

    python3 figures/make_plot_data.py . OUT

The first argument is the repository folder, OUT the folder to write to (figures/plot_data to replace the stored files).

Copies            the per-image results that the plots read, under the name that make_graphs.py expects
Summaries         insplit_vs_heldout_px.csv          landmark error on the 37 in-split and the 501 held-out IUGC images (Fig. 7)
                  old_vs_harmonised_labels.csv       landmark error with the label files as shipped and in one order (Fig. 2)
                  bn_same_weights_summary.csv        averaged and raw copy of the same checkpoints (Figs. 2 and S7)
                  hd95_old_vs_fixed.csv              HD95 from all mask pixels and from outlines, with both ranks (Figs. 2 and S7)
                  training_shape_runs.csv            held-out error of A4 and PHD-Net-style trained on squeezed and on cropped frames (Fig. 2)
                  zoom_range_runs.csv                every zoom of every run (Fig. S8)
                  ablations.csv                      the 21 ablations against DescentNet (Table S17)
                  probes_summary.csv                 the test-time probes with their tests (Table S19)
                  numbers.json                       the gaps between the two best networks and the head-only floor
cost.csv comes from analysis/cost.py, which times the networks on this computer, so it is copied and not rebuilt.
"""
import glob
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT, OUT = sys.argv[1], sys.argv[2]
REL = os.path.join(ROOT, 'release')
os.makedirs(OUT, exist_ok=True)

COPIES = {
    'A_decoders_per_image.csv': 'audit_out/step10/A_decoders_per_image.csv',
    'A_heatmap_stats.csv': 'audit_out/step10/A_heatmap_stats.csv',
    'B_robustness_per_image.csv': 'audit_out/step10/B_robustness_per_image.csv',
    'C_mask_thresholds_per_image.csv': 'audit_out/step10/C_mask_thresholds_per_image.csv',
    'aop_per_image.csv': 'audit_out/step3/aop_per_image.csv',
    'coverage_per_image.csv': 'audit_out/step4/coverage_per_image.csv',
    'eval_per_image.csv': 'runs/eval/per_image.csv',
    'heldout_per_image.csv': 'runs/eval_iugc_test/per_image.csv',
    'hd95_by_model.csv': 'tables_out/hd95_by_model.csv',
    'release_overlap_pct_twins.csv': 'overlap/duplicate_share_percent.csv',
    'twins_exact.csv': 'overlap/twins_exact.csv',
    'xai_sanity.csv': 'explain/sanity.csv',
    'xai_faithfulness.csv': 'explain/faithfulness.csv',
}
WHAT = {'A1': 'no dataset routing (CDFR)', 'A2': 'plain skip connections (no DPAF or mask-decoder Mamba)', 'A3': 'one-direction scan everywhere',
        'A3b': 'four-direction scan everywhere', 'A4': 'no Mamba, D-RAS, CDFR or DPAF (fully convolutional)',
        'A5': 'no squeeze-and-excitation, static D-RAS', 'A6': 'no auxiliary heads', 'A7': 'one shared decoder', 'A8': 'no D-RAS',
        'A8b': 'static D-RAS (spacing only)', 'B1': 'no Wing loss', 'B2': 'Dice loss only', 'B3': 'no domain loss',
        'B4': 'no auxiliary loss', 'C1': 'no weight averaging (EMA)', 'C2': 'repeat run of the full model',
        'C3': 'no landmark-weight ramp', 'C4': 'no augmentation', 'D1': 'without IUGC and MF-Video',
        'D2': 'without IUGC', 'D3': 'without MF-Video'}


def rel(path, **kw):
    return pd.read_csv(os.path.join(REL, path), **kw)


def save(d, name, **kw):
    d.to_csv(os.path.join(OUT, name), **kw)
    print(f'{name}: {len(d)} rows')


def holm(p):
    """Holm-corrected p-values, NaN left out"""
    p = np.asarray(p, float)
    out, ok = np.full(len(p), np.nan), np.flatnonzero(~np.isnan(p))
    order, worst = ok[np.argsort(p[ok], kind='stable')], 0.0
    for k, i in enumerate(order):
        worst = max(worst, min(1.0, (len(order) - k) * p[i]))
        out[i] = worst
    return out


# ------------------------------------------------------------------------------------------------------------- copies
for name, src in COPIES.items():
    shutil.copyfile(os.path.join(REL, src), os.path.join(OUT, name))
cost = os.path.join(ROOT, 'figures', 'plot_data', 'cost.csv')
if os.path.abspath(cost) != os.path.abspath(os.path.join(OUT, 'cost.csv')):
    shutil.copyfile(cost, os.path.join(OUT, 'cost.csv'))
print(f'{len(COPIES) + 1} files copied')

# -------------------------------------------------------------------------------------------- landmark error in pixels
ins, held = rel('runs/eval/per_image.csv'), rel('runs/eval_iugc_test/per_image.csv')
ins['px'], held['px'] = ins.mre_mm / ins.pixel_size, held.mre_mm / held.pixel_size
one_seed = ~ins.model.str.contains('@'), ~held.model.str.contains('@')
a = ins[one_seed[0] & (ins.dataset == 'IUGC2024') & ins.px.notna()].groupby('model').px.agg(['mean', 'size'])
b = held[one_seed[1] & held.px.notna()].groupby('model').px.agg(['mean', 'size'])
gap = a.join(b, lsuffix='_in', rsuffix='_held')
gap['diff'] = gap.mean_held - gap.mean_in
save(gap, 'insplit_vs_heldout_px.csv')

# ------------------------------------------------------------------------------- label files as shipped and in one order
SKIP = ('abl_D1', 'lmk_simcc', 'lmk_tokenpose')   # trained without landmark labels, or with an error in the output
rows = []
for path in sorted(glob.glob(os.path.join(REL, 'runs_original_landmark_order', 'seed*', '*', 'metrics.json'))):
    seed, name = path.split(os.sep)[-3:-1]
    new = os.path.join(REL, 'runs', seed, name, 'metrics.json')
    if name in SKIP or not os.path.exists(new):
        continue
    runs = [json.load(open(f)) for f in (path, new)]
    mm = [r.get('test_mre_mean', r.get('mre_mm_mean')) for r in runs]
    if None in mm or name.startswith('lodo_'):                 # no landmarks, or a run without one release
        continue
    old_px, new_px = (v / 0.5 for v in mm)
    aware = name == 'main' or (name.startswith('abl_') and name not in ('abl_A1', 'abl_A4'))   # receives the release
    rows.append(dict(run=f'{seed}/{name}', label_input=aware, old_px=old_px, new_px=new_px, change=new_px - old_px,
                     ratio=old_px / new_px))
save(pd.DataFrame(rows), 'old_vs_harmonised_labels.csv', index=False)

# --------------------------------------------------------------------------------- shape of the training frames
q = pd.read_csv(os.path.join(REL, 'shape', 'true_shape', 'shape_runs.csv'))
q = q[(q.test_image == 'as released') & q.trained_on.isin(['squeezed frames', 'true shape, crop'])]
save(q[['network', 'trained_on', 'seed', 'landmark_error_px', 'aop_error_deg']], 'training_shape_runs.csv', index=False)

# --------------------------------------------------------------------------------- averaged and raw copy of one checkpoint
bn = rel('audit_out/step3/bn_same_weights_per_image.csv')
m = bn.groupby(['model', 'copy'])[['dice', 'mre_mm']].mean().unstack('copy')
bn = pd.DataFrame({'dice_ema': m[('dice', 'ema')], 'dice_raw': m[('dice', 'model')], 'mre_ema': m[('mre_mm', 'ema')],
                   'mre_raw': m[('mre_mm', 'model')]})
bn['mre_px_ema'], bn['mre_px_raw'] = bn.mre_ema / 0.5, bn.mre_raw / 0.5
save(bn, 'bn_same_weights_summary.csv')

# ------------------------------------------------------------------------------------- HD95 from pixels and from outlines
hd = rel('tables_out/hd95_by_model.csv')
hd = hd[~hd.model.str.contains(r'@|\(')].reset_index(drop=True)
hd['ratio'] = hd.hd95_px / hd.hd95_px_old
hd['rank_old'], hd['rank_new'] = hd.hd95_px_old.rank(), hd.hd95_px.rank()
hd['shift'] = hd.rank_new - hd.rank_old
save(hd, 'hd95_old_vs_fixed.csv', index=False)

# ------------------------------------------------------------------------------------------------- zooms of every run
z = rel('zoom_range/zoom_per_run.csv').rename(columns={'aop_mae_unzoomed': 'aop0', 'aop_mae_zoom': 'aop', 'aop_mae_change': 'daop'})
c = rel('zoom_range/zoom_change_runs.csv')
z = z.drop(columns=[x for x in ('n_dice', 'dice_unzoomed', 'dice_zoom', 'dice_change') if x in z])
z = z.merge(c[['network', 'seed', 'zoom', 'px0', 'px', 'dpx']], on=['network', 'seed', 'zoom'])
f, c = rel('single_run/final_test_part.csv'), rel('single_run/final_test_part_zoom.csv')      # Dice on the 1,613 mask images that remain
f = f[f.measure == 'dice'].set_index(['network', 'seed'])['mean']
c = c.rename(columns={'images': 'n_dice'}).assign(dice_unzoomed=[f[k] for k in zip(c.network, c.seed)])
c['dice_zoom'] = (c.dice_unzoomed + c.dice_change).round(5)
z = z.merge(c, on=['network', 'seed', 'zoom'], how='left')
save(z[['network', 'seed', 'zoom', 'n_aop', 'aop0', 'aop', 'daop', 'px0', 'px', 'dpx', 'n_dice', 'dice_unzoomed', 'dice_zoom',
        'dice_change']], 'zoom_range_runs.csv', index=False)

# ------------------------------------------------------------------------------------------------------ the 21 ablations
px = held[one_seed[1]].pivot(index='id', columns='model', values='px')
dice = ins[one_seed[0]].groupby('model').dice.mean()
twins = rel('overlap/twins_exact.csv')
clean = set(twins[(twins.set == 'in-split test') & (twins.n_train_099 == 0)].id)            # no duplicate in training
clean_dice = ins[one_seed[0] & ins.id.isin(clean)].groupby('model').dice.mean()
outline = hd.set_index('model').hd95_px
rows = []
for tag, what in WHAT.items():
    d = (px[f'abl_{tag}'] - px['main']).dropna()
    rows.append(dict(model=f'abl_{tag}', tag=tag, what=what, held_px=px[f'abl_{tag}'].mean(), held_diff=d.mean(),
                     p=wilcoxon(d).pvalue, dice=dice[f'abl_{tag}'], dice_clean=clean_dice[f'abl_{tag}'], hd95=outline[f'abl_{tag}']))
abl = pd.DataFrame(rows)
abl['p_holm'] = holm(abl.p)
save(abl, 'ablations.csv', index=False)

# ------------------------------------------------------------------------------------------------- probes at test time
pr = rel('audit_out/step5/probes_per_image.csv')
pr['abs_aop'] = pr.aop_error_deg.abs()
pr['dice_clean'] = pr.dice.where(pr.id.isin(clean))
MEASURES = ['abs_aop', 'mre_px', 'dice', 'dice_clean', 'hd95_outline_px']
ref = pr[pr.probe == 'reference'].set_index(['set', 'id'])
rows = []
for probe in pr.probe.unique():
    d, row = pr[pr.probe == probe].set_index(['set', 'id']), {'probe': probe}
    for k in MEASURES:
        x, r = d[k].dropna(), ref[k].dropna()
        both = (x - r).dropna()
        row.update({k: x.mean(), f'{k}_n': len(x), f'{k}_delta': both.mean(),
                    f'{k}_p': wilcoxon(both).pvalue if (both != 0).any() else np.nan})
    rows.append(row)
pr = pd.DataFrame(rows)
for k in MEASURES:                                             # over the 11 probes, one that changes nothing counts as p = 1
    p = pr[f'{k}_p'].fillna(1.0).where(pr.probe != 'reference')
    pr[f'{k}_p_holm'] = holm(p)
    pr.loc[pr[f'{k}_p'].isna(), f'{k}_p_holm'] = np.nan
save(pr, 'probes_summary.csv', index=False)

# ------------------------------------------------------------------------------------------------------ single numbers
networks = [k for k in dice.index if not k.startswith('abl_')]
masks = dice[networks].dropna().sort_values(ascending=False)
points = px[[k for k in px.columns if not k.startswith('abl_')]].mean().dropna().sort_values()
floor = rel('audit_out/step4/coverage_per_image.csv').drop_duplicates('id')
floor['head_only'] = 2 * floor.fh_pixels / (floor.fh_pixels + floor.true_pixels)
floor_all = float(floor.head_only.mean())
every = dice.dropna()
shown = floor[floor.ps_pixels > 0]                              # the images that show a symphysis (Finding 4)
one = ins[one_seed[0] & (ins.has_seg == 1) & ins.dice.notna()]
every_shown = one[one.id.astype(str).isin(shown.id.astype(str))].groupby('model').dice.mean()
floor_shown = float(shown.head_only.mean())
numbers = {'dn_dice_lead': round(float(masks.iloc[0] - masks.iloc[1]), 4),
           'dn_lmk_lead_px': round(float(points.iloc[1] - points.iloc[0]), 2),
           'floor_all_exact': floor_all, 'models_below_floor': sorted(every[every < floor_all].index),
           'floor_symphysis_exact': floor_shown, 'images_with_symphysis': len(shown),
           'models_below_floor_symphysis': sorted(every_shown[every_shown < floor_shown].index),
           'best_model_symphysis': [every_shown.idxmax(), float(every_shown.max())],
           'hd95_rank_spearman': round(float(spearmanr(hd.hd95_px_old, hd.hd95_px)[0]), 2)}
json.dump(numbers, open(os.path.join(OUT, 'numbers.json'), 'w'), indent=1)
print('numbers.json', numbers)
