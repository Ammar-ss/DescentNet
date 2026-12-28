"""single_run.py - every comparison between the two splits, on one training run per network.

    python3 -I single_run.py BUILD RETRAINING_ZIPS OUT_DIR

Every table of the paper reports the run with seed 42 of each network. This script computes the tables that compare the
two splits from that run, and lists every other training run by itself (every_run.csv, angle_every_run.csv,
zoom_every_run.csv). Nothing is averaged over runs, except in runs_averaged.csv, which holds the few averages that the
text quotes as such.

BUILD holds release/ and scripts/compare_protocols.py, RETRAINING_ZIPS the result archives (results_*.zip).
"""
import glob, importlib.util, os, re, sys
import numpy as np, pandas as pd

BUILD, ZIPS, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
spec = importlib.util.spec_from_file_location('cp', BUILD + '/scripts/compare_protocols.py')
cp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cp)
REL, B = BUILD + '/release', 5000
SEED = 42
SPLITS = {'paper': 'earlier', 'papersmall': 'earlier, cut', 'benchmark': 'de-duplicated'}
MASK = ['main', 'abl_A4', 'seg_unet', 'seg_nnunet', 'seg_transunet', 'seg_vmunet']
LMK = ['main', 'abl_A4', 'lmk_phdnet', 'lmk_hrnet_w32']
name = cp.model_name


def boot(d, groups=None, level=95):
    """mean and percentile interval; resamples whole groups when they are given"""
    d = np.asarray(d, float); rng = np.random.default_rng(0); q = [(100 - level) / 2, 100 - (100 - level) / 2]
    if groups is None: m = np.concatenate([d[rng.integers(0, len(d), (500, len(d)))].mean(1) for _ in range(B // 500)])
    else:
        g = np.asarray(groups); ix = [np.nonzero(g == k)[0] for k in pd.unique(g)]
        s = np.array([d[i].sum() for i in ix]); n = np.array([len(i) for i in ix]); p = rng.integers(0, len(ix), (B, len(ix))); m = s[p].sum(1) / n[p].sum(1)
    return (d.mean(), *np.percentile(m, q))


def save(df, n): df.to_csv(f'{OUT}/{n}.csv', index=False, float_format='%.8f'); print(f'\n== {n}\n' + df.round(4).to_string(index=False))


found = cp.read_results(ZIPS)
F = {(('paper' if p == 'paperscore' else p), n, s): cp.run_frame(v) for (p, n, s), v in found.items()}
LOG = {(p, n, s): cp.log_info(v.get('log')) for (p, n, s), v in found.items()}
for k, v in cp.stored_paper_runs(REL).items(): F.setdefault(k, v)
for f in glob.glob(REL + '/runs/logs/*_seed*.log'):
    n, s = re.match(r'(.+)_seed(\d+)\.log', os.path.basename(f)).groups(); k = ('paper', n, int(s))
    if k in F and k not in LOG: LOG[k] = cp.log_info(open(f, errors='replace').read())
S = cp.common_sets(REL, REL + '/split/test_closest_train.csv')
# the four models with final checkpoints: angles of the released predictions
one = pd.read_csv(BUILD + '/figures/plot_data/A_decoders_per_image.csv'); one = one[one.decoder.str.startswith('soft-argmax')]
for n in one.model.unique():
    k = ('paper', n, SEED); o = one[one.model == n].drop_duplicates('id').set_index('id'); x = F[k]; h = x.release.eq('IUGC 2025') & x.image.isin(o.index)
    for c in ('aop_true', 'aop_pred'): x.loc[h, c] = o[c].reindex(x.image[h]).to_numpy()
new = pd.read_csv(REL + '/split/benchmark_split.csv'); new['id'] = new.image.map(cp.stem); new = new.drop_duplicates(['release', 'id']).set_index(['release', 'id'])
old = pd.read_csv(REL + '/split/paper_split.csv')
tw = pd.read_csv(REL + '/overlap/twins_exact.csv'); tw['release'] = tw.dataset.map(lambda d: cp.RELEASE.get(d, d)); tw['id'] = tw.id.astype(str)
sim = tw[tw.set == 'in-split test'].drop_duplicates(['release', 'id']).set_index(['release', 'id']).best_corr.astype(float)
video = lambda s: (re.search(r'(20\d{6}T\d{6})', str(s)) or [None, None])[1]
patient = pd.read_csv(REL + '/split/jnu_ifm_patients.csv').set_index('video').patient.to_dict()


def col(k, keys, c):
    """per-image values of one run on one test set"""
    if k not in F: return None
    x = F[k]; x = x[pd.MultiIndex.from_frame(x[['release', 'image']]).isin(list(S[keys] if isinstance(keys, str) else keys))].drop_duplicates(['release', 'image']).set_index(['release', 'image'])
    if c == 'aop': return (x.aop_pred - x.aop_true).abs().dropna() if 'aop_pred' in x and x.aop_pred.notna().any() else None
    return x[c].dropna() if c in x and x[c].notna().any() else None


def pair(n, keys, c, s=SEED, a='paper', b='benchmark', groups=False):
    u, v = col((a, n, s), keys, c), col((b, n, s), keys, c)
    if u is None or v is None: return None
    j = pd.concat([u.rename('a'), v.rename('b')], axis=1, join='inner').dropna(); d = j.b - j.a
    g = new.recording_group.reindex(j.index).to_numpy() if groups else None
    m, lo, hi = boot(d, g); return dict(n=len(j), earlier=j.a.mean(), earlier_sd=j.a.std(ddof=1), new=j.b.mean(), new_sd=j.b.std(ddof=1), diff=m, lo=lo, hi=hi)


# ---------------------------------------------------------------- the split comparison (Table S33)
rows = []
for n in ['main', 'abl_A4', 'abl_A4_scale'] + MASK[2:] + LMK[2:]:
    for c, keys, g in (('dice', 'masks_independent', True), ('landmark_error_px', 'landmarks_heldout', False), ('aop', 'landmarks_heldout', False), ('landmark_error_px', 'landmarks_never_seen', False), ('aop', 'landmarks_never_seen', False)):
        r = pair(n, keys, c, groups=g)
        if r is None:
            for p in ('paper', 'benchmark'):
                v = col((p, n, SEED), keys, c)
                if v is not None: r = dict(r or {}, n=len(v), **{('earlier' if p == 'paper' else 'new'): v.mean(), ('earlier' if p == 'paper' else 'new') + '_sd': v.std(ddof=1)})
        if r: rows.append(dict(network=name(n), metric=c, test=keys, **r))
save(pd.DataFrame(rows), 'split_comparison')

# ---------------------------------------------------------------- every training run by itself
rows = []
for (p, n, s) in sorted(F, key=lambda k: (list(SPLITS).index(k[0]) if k[0] in SPLITS else 9, cp.ORDER.index(k[1]) if k[1] in cp.ORDER else 99, [42, 1, 2].index(k[2]))):
    if p not in SPLITS or n not in cp.NAMES: continue
    own = 'benchmark_test' if p == 'benchmark' else 'paper_test_%s'; r = dict(split=SPLITS[p], network=name(n), seed=s); i = LOG.get((p, n, s), {}); r.update(train_images=i.get('train_images'), epochs=i.get('epochs_trained'), best_val=i.get('best_val'), val=i.get('val_metric'))
    for lab, keys, c in (('dice_own', own % 'masks' if '%' in own else own, 'dice'), ('dice_common', 'masks_independent', 'dice'), ('px_own', own % 'landmarks' if '%' in own else own, 'landmark_error_px'), ('px_heldout', 'landmarks_heldout', 'landmark_error_px'), ('px_never_seen', 'landmarks_never_seen', 'landmark_error_px'), ('aop_heldout', 'landmarks_heldout', 'aop')):
        v = col((p, n, s), keys, c); r[lab] = np.nan if v is None else v.mean()
    rows.append(r)
R = pd.DataFrame(rows); save(R, 'every_run')
rows = []
for n in ['main', 'abl_A4'] + MASK[2:] + LMK[2:]:
    for c, keys in (('dice', 'masks_independent'), ('landmark_error_px', 'landmarks_heldout'), ('aop', 'landmarks_heldout')):
        for s in (42, 1, 2):
            r = pair(n, keys, c, s)
            if r: rows.append(dict(network=name(n), metric=c, seed=s, diff=r['diff']))
Q = pd.DataFrame(rows); save(Q, 'split_difference_every_seed'); worse = np.where(Q.metric == 'dice', Q['diff'] < 0, Q['diff'] > 0)
print('pairs of runs that did worse on the de-duplicated split:', Q.assign(w=worse).groupby('metric').w.agg(['sum', 'size']).to_dict()); print(Q.groupby('metric')['diff'].agg(['min', 'max']))

# ---------------------------------------------------------------- the Dice gap in the runs with seed 42 (Table S19 has the three runs)
D = pd.DataFrame({n: (lambda a, b: (b - a))(col(('paper', n, SEED), 'masks_independent', 'dice'), col(('benchmark', n, SEED), 'masks_independent', 'dice')) for n in MASK}).dropna()
g, sm, rel = new.recording_group.reindex(D.index).to_numpy(), sim.reindex(D.index).to_numpy(), D.index.get_level_values(0).to_numpy(); w = np.array([patient.get(video(i[1])) for i in D.index], object)
old['patient'] = old.image.map(video).map(patient); seen = set(old[(old.split == 'train') & old.patient.notna()].patient); ino = np.array([x in seen for x in w]); rows = []
for lab, m in [('All common images', np.ones(len(D), bool))] + [(r, rel == r) for r in ('JNU-IFM', 'PSFHS', 'MF-Video')] + [('All but PSFHS', rel != 'PSFHS')] + [(f'r below {c:.2f}', sm < c) for c in (.97, .95, .93, .90)] + [('Patient in earlier training part', ino), ('All others', ~ino)]:
    a, lo, hi = boot(D[m].mean(axis=1), g[m]); rows.append(dict(images=lab, n=int(m.sum()), recordings=len(set(g[m])), gap=a, lo=lo, hi=hi))
save(pd.DataFrame(rows), 'dice_gap')
b = new[new.split == 'test']; mix = b.reset_index().merge(tw.assign(x=1)[['release', 'id', 'x']].drop_duplicates(), on=['release', 'id'], how='left'); mk = col(('benchmark', 'main', SEED), 'benchmark_test', 'dice'); share = pd.Series(mk.index.get_level_values(0)).value_counts(normalize=True)
gap_rel = {r: D[rel == r].mean(axis=1).mean() for r in share.index if (rel == r).any()}; print('release mix of the de-duplicated mask test', share.round(3).to_dict(), 'weighted gap', round(sum(share[r] * gap_rel[r] for r in gap_rel) / sum(share[r] for r in gap_rel), 4))
strict = [i for i in D.index if i in S['masks_independent_strict']]; print('strict common images', len(strict), {name(n): round(D.loc[strict, n].mean(), 4) for n in MASK})
common = {p: pd.Series({n: col((p, n, SEED), 'masks_independent', 'dice').mean() for n in MASK}) for p in ('paper', 'benchmark')}; print('spread of the six on the common images', {p: round(v.max() - v.min(), 4) for p, v in common.items()}, 'Spearman', round(cp.spearman(common['paper'], common['benchmark']), 2))

# ---------------------------------------------------------------- own test sets (Table S34 has the final test part)
bad = set(b[b.reset_index().set_index(['release', 'id']).image.map(video).map(patient).isin(set(new[(new.split == 'train')].image.map(video).map(patient).dropna()))].index); rows = []
for n in ['main', 'abl_A4', 'abl_A4_scale'] + MASK[2:] + LMK[2:]:
    for c, ind, ow in (('dice', 'masks_independent', 'paper_test_masks'), ('landmark_error_px', 'landmarks_heldout', 'paper_test_landmarks')):
        r = dict(network=name(n), metric=c)
        for p, o, t in (('paper', ow, 'earlier'), ('benchmark', 'benchmark_test', 'new')):
            x, y = col((p, n, SEED), o, c), col((p, n, SEED), ind, c)
            if x is not None and y is not None: r.update({t + '_own': x.mean(), t + '_sd': x.std(ddof=1), t + '_n': len(x), t + '_minus_common': x.mean() - y.mean()})
        x = col(('benchmark', n, SEED), 'benchmark_test_strict', c)
        if x is not None: r.update(strict=x.mean(), strict_sd=x.std(ddof=1), strict_n=len(x))
        x = col(('benchmark', n, SEED), 'benchmark_test', c)
        if x is not None: r['without_patients'] = x[[i not in bad for i in x.index]].mean(); r['patients_images'] = int(sum(i in bad for i in x.index))
        if len(r) > 2: rows.append(r)
save(pd.DataFrame(rows), 'own_test')

# ---------------------------------------------------------------- landmark gap by IUGC 2025 batch
rows = []
for n in LMK:
    d = col(('benchmark', n, SEED), 'landmarks_heldout', 'landmark_error_px') - col(('paper', n, SEED), 'landmarks_heldout', 'landmark_error_px'); s = pd.Series(d.index.get_level_values(1)).str.split('_').str[0].to_numpy()
    for k in pd.unique(s): a, lo, hi = boot(d[s == k]); rows.append(dict(network=name(n), batch=k, n=int((s == k).sum()), diff=a, lo=lo, hi=hi))
save(pd.DataFrame(rows), 'batches')

# ---------------------------------------------------------------- the angle in every run (Table S30)
def deming(p, t): sx, sy, sxy = p.var(ddof=1), t.var(ddof=1), np.cov(p, t)[0, 1]; q = (sy - sx + np.sqrt((sy - sx) ** 2 + 4 * sxy ** 2)) / (2 * sxy); return t.mean() - q * p.mean(), q


spread = pd.read_csv(BUILD + '/figures/plot_data/A_heatmap_stats.csv'); spread = spread[spread.landmark == 'FH2'].set_index(['model', 'id']).spread_px
loc = pd.read_csv(BUILD + '/figures/plot_data/A_decoders_per_image.csv'); loc = loc[loc.decoder.str.contains('24')].set_index(['model', 'id']); rows, held = [], {}
for (p, n, s), x in F.items():
    if p not in SPLITS or 'aop_pred' not in x: continue
    h = x[pd.MultiIndex.from_frame(x[['release', 'image']]).isin(list(S['landmarks_heldout']))].dropna(subset=['aop_true', 'aop_pred']).drop_duplicates('image').set_index('image').sort_index()
    if len(h) != 501: continue
    if n in set(one.model) and p == 'paper' and s == SEED: h['FH2_spread_px'] = spread.loc[n].reindex(h.index); h['aop_pred_local24'] = loc.loc[n].aop_pred.reindex(h.index)
    held[(p, n, s)] = h; t, q = h.aop_true.to_numpy(float), h.aop_pred.to_numpy(float); d = q - t; e = np.abs(d); ses = np.array([i.split('_')[0] for i in h.index]); o = np.empty_like(q); hi = t >= 120; top = t >= np.quantile(t, 2 / 3)
    for k in np.unique(ses): a_, b_ = deming(q[ses != k], t[ses != k]); o[ses == k] = a_ + b_ * q[ses == k]
    fl = np.argsort(-h.FH2_spread_px.to_numpy(float))[:25]
    rows.append(dict(split=SPLITS[p], network=name(n), seed=s, aop=e.mean(), widest_third=d[top].mean(), sens=(q[hi] >= 120).mean(), spec=(q[~hi] < 120).mean(), sens_corrected=(o[hi] >= 120).mean(), spec_corrected=(o[~hi] < 120).mean(), above_20=int((e > 20).sum()), flagged=int((e[fl] > 20).sum()), local=np.abs(h.aop_pred_local24 - h.aop_true).mean() - e.mean()))
A = pd.DataFrame(rows); A['o'] = A.split.map({v: i for i, v in enumerate(SPLITS.values())}) * 1000 + A.network.map({name(n): i for i, n in enumerate(cp.ORDER)}) * 10 + A.seed.map({42: 0, 1: 1, 2: 2}); A = A.sort_values('o').drop(columns='o'); save(A, 'angle_every_run')
print(len(A), 'runs; widest third', A.widest_third.min(), A.widest_third.max(), 'sens', A.sens.min(), A.sens.max(), 'errors above 20', A.above_20.sum(), 'flagged', A.flagged.sum())

# ---------------------------------------------------------------- the 120 degree cut-off, run by run
rows = []
for n in LMK:
    for s in (42, 1, 2):
        u, v = held.get(('paper', n, s)), held.get(('benchmark', n, s))
        if u is None or v is None: continue
        t = u.aop_true.to_numpy(); hi = t >= 120; f = lambda x, m, up: ((x.aop_pred.to_numpy() >= 120) == up)[m].astype(float); a, lo, up = boot(f(v, hi, True) - f(u, hi, True)); c = boot(f(v, ~hi, False) - f(u, ~hi, False))
        rows.append(dict(network=name(n), seed=s, earlier=f(u, hi, True).mean(), new=f(v, hi, True).mean(), change=a, lo=lo, hi=up, spec_change=c[0]))
save(pd.DataFrame(rows), 'cutoff_every_seed')

# ---------------------------------------------------------------- zoom, run by run (Table S23, and S24 on the final test part)
Z = {}
for (p, n, s), v in found.items():
    if p == 'benchmark' and v['zoom'] is not None: Z[(n, s)] = [(v['per_image'], v['zoom'])]
for (p, n, s), v in cp.read_results(REL + '/zoom_range/results').items():
    if p == 'zoom': Z.setdefault((n, s), []).append((v['per_image'], v['zoom']))
I = []
for (n, s), parts in Z.items():
    done = set()
    for base, z in reversed(parts):                      # the later test holds all six zooms
        b0, z = base.copy(), z.copy()
        for x in (b0, z): x['image'] = x.image.astype(str)
        b0 = b0.drop_duplicates(['release', 'image'])
        for lv in sorted(set(z.zoom.round(3)) - done):
            q = z[z.zoom.round(3) == lv].drop_duplicates(['release', 'image'])
            for c, ab in (('aop_error', True), ('landmark_error_px', False), ('dice', False)):
                if c not in q or c not in b0: continue
                j = q.merge(b0[['release', 'image', c]], on=['release', 'image'], suffixes=('', '_0')).dropna(subset=[c, c + '_0'])
                if c != 'dice': j = j[[i in S['landmarks_heldout'] for i in zip(j.release, j.image)]].dropna(subset=['aop_error'] if 'aop_error' in j else [c])
                if len(j): I.append(pd.DataFrame(dict(network=name(n), seed=s, zoom=lv, metric=c, release=j.release, image=j.image, change=(j[c].abs() - j[c + '_0'].abs()) if ab else j[c] - j[c + '_0'])))
        done |= set(z.zoom.round(3))
I = pd.concat(I); T = I.groupby(['metric', 'network', 'seed', 'zoom']).change.agg(['mean', 'std', 'size']).reset_index(); save(T, 'zoom_every_run'); P = []
for (c, lv), q in I[I.seed == SEED].groupby(['metric', 'zoom']):
    q = q.pivot_table(index=['release', 'image'], columns='network', values='change')
    for a, b_ in (('DescentNet', 'A4'), ('A4 + scale aug.', 'A4'), ('DescentNet', 'HRNet-style')):
        if a in q and b_ in q: d = (q[a] - q[b_]).dropna(); m, lo, hi = boot(d) if c != 'dice' else boot(d, new.recording_group.reindex(d.index).to_numpy()); P.append(dict(metric=c, zoom=lv, difference=f'{a} minus {b_}', n=len(d), mean=m, lo=lo, hi=hi))
save(pd.DataFrame(P), 'zoom_pairs')
W = T[T.metric == 'aop_error'].pivot_table(index=['seed', 'zoom'], columns='network', values='mean'); W['removed_%'] = 100 * (1 - W['A4 + scale aug.'] / W['A4']); W['DescentNet minus A4'] = W['DescentNet'] - W['A4']; print(W.round(2).to_string())

# ---------------------------------------------------------------- the few averages over runs that the text quotes as such
def avg(keys, c, a, b_, seeds):
    """mean over the seeds of (b - a) for each image"""
    d = [col(b_ + (s,), keys, c) - col(a + (s,), keys, c) for s in seeds]; return pd.concat(d, axis=1, join='inner').mean(axis=1)


rows = []
def add(lab, d, g=None): m, lo, hi = boot(d, g); l9, h9 = boot(d, g, 90)[1:]; rows.append(dict(comparison=lab, n=len(d), mean=m, lo95=lo, hi95=hi, lo90=l9, hi90=h9))
for p in ('paper', 'benchmark'): add(f'A4 minus DescentNet, landmark error, {SPLITS[p]} split, three seeds', avg('landmarks_heldout', 'landmark_error_px', (p, 'main'), (p, 'abl_A4'), (42, 1, 2)))
gr = lambda d: new.recording_group.reindex(d.index).to_numpy()
for n, keys, c in (('seg_unet', 'masks_independent', 'dice'), ('lmk_phdnet', 'landmarks_heldout', 'landmark_error_px'), ('lmk_phdnet', 'landmarks_heldout', 'aop')):
    for a, b_ in (('paper', 'papersmall'), ('papersmall', 'benchmark')): d = avg(keys, c, (a, n), (b_, n), (1, 2)); add(f'{name(n)} {c}, {SPLITS[b_]} minus {SPLITS[a]}, seeds 1 and 2', d, gr(d) if c == 'dice' else None)
V = pd.DataFrame(rows); save(V, 'runs_averaged')
