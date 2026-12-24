"""The twin effect of Finding 1 when twins are found by the perceptual hash or by ResNet-50 features instead of the thumbnail correlation.
Usage: python3 -I analysis/second_measure_effect.py REPO SECOND_MEASURE_FOLDER OUT"""
import os, sys
import numpy as np, pandas as pd
B, S, O = sys.argv[1:4]; os.makedirs(O, exist_ok=True); PD = os.path.join(B, 'figures', 'plot_data')
a = pd.read_csv(os.path.join(S, 'insplit_test.csv'), dtype={'id': str}); t = pd.read_csv(os.path.join(S, 'summary.csv')).set_index('measure')
e = pd.read_csv(os.path.join(PD, 'eval_per_image.csv'), dtype={'id': str}); e = e[(e.has_seg == 1) & ~e.model.str.contains('@')].dropna(subset=['dice'])   # the 39 models of the paper, without extra seeds
e = e[['id', 'dataset', 'model', 'dice']]; print(e.model.nunique(), 'model labels', e.groupby('model').size().describe()[['min', 'max']].tolist())
m = e.merge(a[['id', 'dataset', 'corr', 'phash', 'embed']], on=['id', 'dataset'], how='left'); assert m['corr'].notna().all()
rows, per = [], []
for k in ('corr', 'phash', 'embed'):
    th = {'corr': .99, 'phash': t.at['phash', 'twin_threshold'], 'embed': t.at['embed', 'twin_threshold']}[k]; m['tw'] = m[k] >= th - 6e-5
    q = m.groupby(['model', 'tw']).dice.mean().unstack(); g = q[True] - q[False]; one = m.drop_duplicates(['id', 'dataset'])
    # the same comparison inside JNU-IFM, which holds most images
    j = m[m.dataset == 'JNU-IFM'].groupby(['model', 'tw']).dice.mean().unstack(); gj = j[True] - j[False]
    rows.append(dict(measure=k, threshold=th, images=len(one), twins=int(one.tw.sum()), models=len(g), higher_on_twins=int((g > 0).sum()), median=g.median(), low=g.min(), high=g.max(), jnu_higher=int((gj > 0).sum()), jnu_median=gj.median(), jnu_low=gj.min(), jnu_high=gj.max()))
    per.append(g.rename(k))
r = pd.DataFrame(rows); r.to_csv(os.path.join(O, 'effect.csv'), index=False, float_format='%.5f'); pd.concat(per, axis=1).to_csv(os.path.join(O, 'effect_per_model.csv'), float_format='%.5f'); print(r.round(4).to_string())
T = {k: a[k] >= (th if k == 'embed' else th - 6e-5) for k, th in (('corr', .99), ('phash', t.at['phash', 'twin_threshold']), ('embed', t.at['embed', 'twin_threshold']))}
print('all', len(a), {k: int(v.sum()) for k, v in T.items()}, 'any', int((T['corr'] | T['phash'] | T['embed']).sum()), 'all three', int((T['corr'] & T['phash'] & T['embed']).sum()), 'hash or features only', int(((T['phash'] | T['embed']) & ~T['corr']).sum()), 'of these below 0.95', int(((T['phash'] | T['embed']) & (a['corr'] < .95)).sum()))
u = m[~(m['corr'] >= .99 - 6e-5)]; u = u.assign(h=(u.phash >= t.at['phash', 'twin_threshold'] - 6e-5)); q = u.groupby(['model', 'h']).dice.mean().unstack(); print('among images without a correlation twin: hash twin minus none, median', round((q[True] - q[False]).median(), 4), 'higher in', int((q[True] > q[False]).sum()))
