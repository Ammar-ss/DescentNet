#!/usr/bin/env python3
"""Checks on how far the two pipeline errors, single recordings and single batches reach into the results.

    python3 -I analysis/evidence_checks.py . release/retraining OUT

Reads only released files and writes one CSV per check to OUT.

  untouched_images   landmark error of DescentNet and the 12 re-implemented landmark networks on all 501 held-out images, on the 388 that
                     entered the earlier training part without labels and on the 113 that did not, and the rank correlation
                     of the two orders (Section 6.4 and Table S14)
  largest_group      what holds the largest merged group of the de-duplicated split together (Section 3.4). Groups are
                     rebuilt from the closest match of each image in every subset, once with the recording groups of the
                     split and once with every IUGC 2025 image as a group of its own
  gain_by_release    Dice on in-split images with and without a duplicate, per release and model (Finding 1)
  symphysis_ends     share of held-out images on which a symphysis end lies more than a quarter of the symphysis length from
                     the truth, for every run with stored points (Section S4.4)
  release_removed    scores of DescentNet, of its two further runs and of the ablations that remove a training release (D1, D2,
                     D3) on in-split test images with a duplicate in MF-Video and on those without any duplicate (Finding 1, Table 7)
  cdfr_label_order   in-split landmark error of DescentNet and of A1 (no CDFR) trained on the label files as shipped and in
                     one checked order, three seeds (Finding 2)
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

ROOT, ZIPS, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
REL = os.path.join(ROOT, 'release')
spec = importlib.util.spec_from_file_location('cp', os.path.join(ROOT, 'scripts', 'compare_protocols.py'))
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)
stem = lambda s: os.path.splitext(os.path.basename(str(s)))[0]


def save(df, name):
    df.to_csv(os.path.join(OUT, name + '.csv'), index=False, float_format='%.5f')
    print(f'\n== {name}\n' + df.round(4).to_string(index=False))


# ------------------------------------------------------------------ the 388 unlabelled held-out images
h = pd.read_csv(REL + '/runs/eval_iugc_test/per_image.csv').dropna(subset=['mre_mm'])
h['px'] = h.mre_mm / h.pixel_size
P = h.pivot(index='id', columns='model', values='px')
s = pd.read_csv(REL + '/split/paper_split.csv')
s0 = s
s = s[(s.has_seg == 0) & (s.has_lmk == 0) & (s.split == 'train')]
loaded = P.index.isin(set(s.image.map(stem)))
JOINT = ['joint_dann', 'joint_dtnet', 'joint_skullengine', 'joint_hardshare', 'joint_swinmt']
LMK = ['lmk_hrnet_w32', 'lmk_simcc', 'lmk_tokenpose', 'lmk_vitpose', 'lmk_phdnet', 'lmk_lunet_lmk', 'lmk_unet_hm']
rows = [dict(network=m, read_them='yes' if m == 'main' or m in JOINT else 'no', all_501=P[m].mean(), loaded_388=P[m][loaded].mean(),
             untouched_113=P[m][~loaded].mean(), difference=P[m][loaded].mean() - P[m][~loaded].mean()) for m in ['main'] + JOINT + LMK]
U = pd.DataFrame(rows)
assert loaded.sum() == 388 and (~loaded).sum() == 113
save(U, 'untouched_images')
print('rank correlation of the order on 501 and on 113 images:', round(U.all_501.rank().corr(U.untouched_113.rank()), 3))
for k, g in U[U.network != 'main'].groupby('read_them'):
    print('baselines that read them:', k, '| difference from', round(g.difference.min(), 2), 'to', round(g.difference.max(), 2))

# ------------------------------------------------------------------ the largest merged group
b = pd.read_csv(REL + '/split/benchmark_split.csv')
pat = pd.read_csv(REL + '/split/jnu_ifm_patients.csv')
pat = b.recording_group.where(b.release == 'JNU-IFM').str.replace('JNU:', '').map(dict(zip(pat.video.astype(str), pat.patient)))
key = {(a, stem(i)): k for k, (a, i) in enumerate(zip(b.subset, b.image))}
E = []
for x in pd.read_csv(REL + '/overlap/image_matches.csv.gz').itertuples(index=False):
    i, j = key.get((x[0], stem(x[1]))), key.get((x[2], stem(x[3])))
    if i is not None and j is not None:
        E.append((i, j, x[4]))
for x in pd.read_csv(REL + '/overlap/within_matches.csv').itertuples(index=False):
    i = key.get((x[0], stem(x[1])))
    for im, r in ((x[2], x[3]), (x[4], x[5])):
        j = key.get((x[0], stem(im))) if isinstance(im, str) else None
        if i is not None and j is not None:
            E.append((i, j, r))
iugc = (b.release == 'IUGC 2025').values
rows = []
for th in (.95, .99, .995):
    for name, unit in (('recording groups of the split', b.recording_group.values),
                       ('every IUGC 2025 image alone', np.where(iugc, 'I' + b.index.astype(str), b.recording_group.values))):
        ids = {}
        g = [ids.setdefault(u, len(ids)) for u in unit]
        par = list(range(len(ids)))

        def root(a):
            while par[a] != a:
                par[a] = par[par[a]]
                a = par[a]
            return a
        for i, j, r in E:
            if r >= th:
                p, q = root(g[i]), root(g[j])
                if p != q:
                    par[p] = q
        lab = np.array([root(k) for k in g])
        size = pd.Series(lab).value_counts()
        big, n = lab == size.index[0], pat.groupby(lab).nunique()
        rows.append(dict(threshold=th, unit=name, groups=len(size), largest_group=int(size.iloc[0]), recordings_in_it=b.recording_group[big].nunique(),
                         jnu_patients_in_it=pat[big].nunique(), groups_with_several_jnu_patients=int((n > 1).sum())))
save(pd.DataFrame(rows), 'largest_group')
top = b[b.merged_unit == b.merged_unit.value_counts().index[0]]
print('largest group of the split:', len(top), 'images,', top.recording_group.nunique(), 'recordings,', pat[top.index].nunique(), 'JNU-IFM patients in',
      top[top.release == 'JNU-IFM'].recording_group.nunique(), 'videos')
for ses in sorted(set(top.recording_group[top.release == 'IUGC 2025'])):
    own = set(np.flatnonzero(b.recording_group == ses))
    other = {b.recording_group[j if i in own else i] for i, j, r in E if r >= .95 and (i in own) != (j in own)}
    print(ses, len(own), 'images, near-copies in', len(other), 'other recordings')

# ------------------------------------------------------------------ the duplicate gain per release
e = pd.read_csv(REL + '/runs/eval/per_image.csv').dropna(subset=['dice'])
e = e[~e.model.str.contains('@')]
t = pd.read_csv(REL + '/overlap/twins_exact.csv')
t = t[t.set == 'in-split test'].set_index(['dataset', 'id']).best_corr
e['dup'] = pd.MultiIndex.from_frame(e[['dataset', 'id']]).map(t) >= .99
G = pd.concat([e, e.assign(dataset='all')]).groupby(['dataset', 'model', 'dup']).dice.mean().unstack()
G.columns = ['without', 'with']
G['gain'] = G['with'] - G['without']
save(G.reset_index(), 'gain_by_release')
one = e[e.model == 'main'].groupby(['dataset', 'dup']).size().unstack()
print(pd.DataFrame(dict(median_gain=G.gain.groupby('dataset').median(), lowest=G.gain.groupby('dataset').min(), highest=G.gain.groupby('dataset').max(),
                        models_that_gain=(G.gain > 0).groupby('dataset').sum())).join(one.rename(columns={False: 'images_without', True: 'images_with'})).round(4))

# ------------------------------------------------------------------ removing the release that holds the duplicates
t2 = pd.read_csv(REL + '/overlap/twins_exact.csv')
t2 = t2[t2.set == 'in-split test'].set_index(['dataset', 'id'])
grp = s0[s0.split == 'test'].set_index(['dataset', 'id']).group
f = pd.read_csv(REL + '/runs/eval/per_image.csv')
f['px'] = f.mre_mm / f.pixel_size
rows = []
for data, col, unit in (('JNU-IFM', 'dice', 'Dice'), ('IUGC2024', 'px', 'landmark error, px')):
    X = f[f.dataset == data].pivot_table(index=['dataset', 'id'], columns='model', values=col)
    r = t2.reindex(X.index)
    for name, q in (('duplicate in MF-Video', (r.best_corr >= .99) & (r.train_dataset == 'MF-Video')), ('no duplicate', r.best_corr < .99)):
        for m in ('main', 'main@1', 'main@2', 'abl_D3', 'abl_D1', 'abl_D2'):
            if m not in X or (col == 'px' and m == 'abl_D1'):      # D1 was trained without any landmark label
                continue
            y = X.loc[q.values, ['main', m]] if m != 'main' else X.loc[q.values, ['main']]
            d = (y[m] - y['main']).values
            g_ = grp.reindex(y.index).values
            ix = [np.flatnonzero(g_ == k) for k in pd.unique(g_)]
            sm, nn = np.array([d[i].sum() for i in ix]), np.array([len(i) for i in ix])
            pk = np.random.default_rng(0).integers(0, len(ix), (5000, len(ix)))       # whole recordings are resampled
            lo, hi = np.percentile(sm[pk].sum(1) / nn[pk].sum(1), [2.5, 97.5])
            rows.append(dict(release=data, measure=unit, images=name, n=len(y), recordings=len(ix), model=m, mean=y[m].mean(), sd=y[m].std(),
                             change=d.mean(), lo=lo, hi=hi))
save(pd.DataFrame(rows), 'release_removed')

# ------------------------------------------------------------------ misplaced symphysis ends
frames = {(('paper' if p == 'paperscore' else p), n, s): cp.run_frame(v) for (p, n, s), v in cp.read_results(ZIPS).items()}
held, SPLIT = cp.common_sets(REL)['landmarks_heldout'], {'paper': 'earlier', 'benchmark': 'de-duplicated', 'papersmall': 'earlier, reduced'}
rows = []


def add(split, name, seed, t1, t2, e1, e2):
    ln, w = np.hypot(*(t1 - t2).T), np.maximum(e1, e2)
    rows.append(dict(split=split, network=name, seed=seed, images=len(w), share_beyond_quarter=(w > ln / 4).mean(), mean_length_px=ln.mean()))


for (p, n, s), d in sorted(frames.items(), key=str):
    if 'PS1_err_px' in d:
        x = d[pd.MultiIndex.from_frame(d[['release', 'image']]).isin(list(held))].dropna(subset=['PS1_err_px', 'PS2_err_px'])
        if len(x):
            add(SPLIT[p], n, s, x[['PS1_true_x', 'PS1_true_y']].values, x[['PS2_true_x', 'PS2_true_y']].values, x.PS1_err_px.values, x.PS2_err_px.values)
a = pd.read_csv(os.path.join(ROOT, 'figures', 'plot_data', 'aop_per_image.csv'))
for n, x in a[a.set.str.contains('held')].groupby('model'):
    c = {k: x[[k + '_x', k + '_y']].values for k in ('PS1_true', 'PS2_true', 'PS1_pred', 'PS2_pred')}
    add('earlier', n, 42, c['PS1_true'], c['PS2_true'], np.hypot(*(c['PS1_true'] - c['PS1_pred']).T), np.hypot(*(c['PS2_true'] - c['PS2_pred']).T))
save(pd.DataFrame(rows), 'symphysis_ends')

# ------------------------------------------------------------------ CDFR and the order of the landmark files
o = pd.read_csv(os.path.join(ROOT, 'figures', 'plot_data', 'old_vs_harmonised_labels.csv'))
o = o[o.run.str.fullmatch(r'seed\d+/(main|abl_A1)')][['run', 'old_px', 'new_px']].rename(columns={'old_px': 'files_as_shipped_px', 'new_px': 'one_order_px'})
save(o, 'cdfr_label_order')
