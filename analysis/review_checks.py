"""review_checks.py - the extra checks behind the revised paper, each computed from released files.

    python3 -I review_checks.py BUILD RETRAINING_ZIPS OUT_DIR

BUILD holds release/ (overlap, split, audit_out), figures/plot_data and scripts/compare_protocols.py.
RETRAINING_ZIPS is the folder of result archives (results_*.zip) of the retrained runs.
Writes one CSV per check to OUT_DIR and prints what the paper quotes.

  times      do the recording times in the file names confirm the matched pairs?
  groups     how the merged groups change with the threshold
  dice_gap   Dice gap between the splits by dataset and by similarity to the earlier training images
  zoom       zoom test over three runs per network
  wide       bias at wide angles and agreement at 120 degrees in every run
  recal      straight-line correction fitted on one IUGC 2025 session, applied to the other
  flag       heatmap spread as a flag for failures in every run
  local      local decoder against the trained decoder in every run
  grid       what rounding the points to whole pixels does to the angle
  dropped    angles of the images that leave the frame under the 1.25 zoom
  maps       randomisation check of the explanation maps, mean over images with its interval
  val_px     best validation landmark error of the landmark networks in pixels
"""
import glob, importlib.util, io, os, re, sys, zipfile
import numpy as np, pandas as pd

BUILD, ZIPS, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
spec = importlib.util.spec_from_file_location('cp', BUILD + '/scripts/compare_protocols.py')
cp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cp)
REL, PD = BUILD + '/release', BUILD + '/figures/plot_data/'
SEED, B = 0, 5000


def boot(d, groups=None, level=95):
    """mean and percentile interval; resamples whole groups when they are given"""
    d = np.asarray(d, float); rng = np.random.default_rng(SEED); q = [(100 - level) / 2, 100 - (100 - level) / 2]
    if groups is None:
        m = np.concatenate([d[rng.integers(0, len(d), (500, len(d)))].mean(1) for _ in range(B // 500)])
    else:
        g = np.asarray(groups); u = pd.unique(g); ix = [np.nonzero(g == k)[0] for k in u]
        s = np.array([d[i].sum() for i in ix]); n = np.array([len(i) for i in ix])
        p = rng.integers(0, len(u), (B, len(u))); m = s[p].sum(1) / n[p].sum(1)
    return (d.mean(), *np.percentile(m, q))


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def save(df, name): df.to_csv(f'{OUT}/{name}.csv', index=False, float_format='%.5f'); print(f'\n== {name}\n' + df.round(4).to_string(index=False))


# ---------------------------------------------------------------- runs
found = cp.read_results(ZIPS)
frames = {(('paper' if p == 'paperscore' else p), n, s): cp.run_frame(v) for (p, n, s), v in found.items()}
for k, v in cp.stored_paper_runs(REL).items(): frames.setdefault(k, v)
sets = cp.common_sets(REL)
NAME = cp.model_name
SPLIT = {'paper': 'earlier', 'benchmark': 'de-duplicated', 'papersmall': 'earlier, cut'}


def held(df):
    x = df[pd.MultiIndex.from_frame(df[['release', 'image']]).isin(list(sets['landmarks_heldout']))].copy()
    return x.dropna(subset=['aop_true', 'aop_pred']) if 'aop_pred' in x else x.iloc[:0]


# ---------------------------------------------------------------- times
def when(s):
    m = re.search(r'(\d{8}T\d{6})', str(s)); return pd.to_datetime(m.group(1), format='%Y%m%dT%H%M%S', errors='coerce') if m else pd.NaT


m = pd.read_csv(REL + '/overlap/image_matches.csv.gz')
m['t1'] = m.image.map(when); m['t2'] = m['closest image there'].map(when)
t = m.dropna(subset=['t1', 't2']).copy(); t['gap'] = (t.t1 - t.t2).abs().dt.total_seconds()
rows = []
for lo, hi, lab in ((.99, 2, '0.99 or more'), (.98, .99, '0.98 to 0.99'), (.95, .98, '0.95 to 0.98'), (.93, .95, '0.93 to 0.95'), (.90, .93, '0.90 to 0.93'), (-1, .90, 'below 0.90'), (.95, 2, 'all at 0.95 or more')):
    r = {'r': lab}
    for tag, x in (('all', t), ('jnu', t[(t.dataset == 'JNU-IFM') & (t['other dataset'] == 'MFV-train')])):
        q = x[(x.correlation >= lo) & (x.correlation < hi)]
        r.update({tag + '_pairs': len(q), tag + '_same_time': (q.gap == 0).mean(), tag + '_other_within_94s': int(((q.gap > 0) & (q.gap <= 94)).sum()), tag + '_max_gap_s': q.gap.max(), tag + '_over_1h': int((q.gap > 3600).sum())})
    rows.append(r)
save(pd.DataFrame(rows), 'times')
q = t[(t.correlation >= .95) & (t.gap > 0)]; print('not the same time at r>=0.95:', len(q), 'median gap s', q.gap.median(), 'max', q.gap.max())
print('dataset pairs used:', t.groupby(['dataset', 'other dataset']).size().to_dict())
bs = pd.read_csv(REL + '/split/benchmark_split.csv'); bs['t'] = bs.image.map(when)
a = bs[bs.release == 'JNU-IFM'].groupby('t').agg(unit=('merged_unit', 'first'), split=('split', 'first')); c = bs[bs.subset.str.contains('train') & (bs.release == 'MF-Video')].groupby('t').agg(unit=('merged_unit', 'first'), split=('split', 'first'))
j = a.join(c, how='inner', lsuffix='_j', rsuffix='_m'); print('recordings in both releases', len(j), 'same merged group', int((j.unit_j == j.unit_m).sum()), 'same part', int((j.split_j == j.split_m).sum()), 'JNU recordings', len(a), 'MFV train recordings', len(c))
ps = pd.read_csv(REL + '/split/paper_split.csv'); ps['t'] = ps.image.map(when)
jt = ps[(ps.dataset == 'JNU-IFM') & (ps.split == 'test')]; mt = set(ps[(ps.dataset == 'MF-Video') & (ps.split == 'train')].t.dropna())
print('earlier split: JNU-IFM test videos', jt.group.nunique(), 'whose recording is in MF-Video training', jt[jt.t.isin(mt)].group.nunique(), 'images', int(jt.t.isin(mt).sum()), 'of', len(jt))
gg = ps.groupby(['dataset', 'group']).split.nunique(); print('groups of the earlier split that sit in more than one part:', int((gg > 1).sum()), 'of', len(gg))

# ---------------------------------------------------------------- groups
stem = lambda s: os.path.splitext(os.path.basename(str(s)))[0]
sub = {}
key = {}
for r in bs.itertuples(): key[(r.subset, stem(r.image))] = r.recording_group
w = pd.read_csv(REL + '/overlap/within_matches.csv')
E = []
miss = 0
for x in m.itertuples(index=False):
    a_, b_ = key.get((x[0], stem(x[1]))), key.get((x[2], stem(x[3])))
    if a_ is None or b_ is None: miss += 1; continue
    E.append((a_, b_, x[4]))
for x in w.itertuples(index=False):
    a_ = key.get((x[0], stem(x[1])))
    for im, co in ((x[2], x[3]), (x[4], x[5])):
        b_ = key.get((x[0], stem(im))) if isinstance(im, str) else None
        if a_ is None or b_ is None: continue
        E.append((a_, b_, co))
n_im = bs.groupby('recording_group').size().to_dict(); rel_of = bs.groupby('recording_group').release.first().to_dict()
rows = []
for th in (.90, .93, .95, .97, .98, .99, .995):
    par = {g: g for g in n_im}
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for a_, b_, co in E:
        if co >= th:
            ra, rb = f(a_), f(b_)
            if ra != rb: par[ra] = rb
    size, rels = {}, {}
    for g, n in n_im.items(): size[f(g)] = size.get(f(g), 0) + n; rels.setdefault(f(g), set()).add(rel_of[g])
    rows.append({'r': th, 'groups': len(size), 'largest': max(size.values()), 'images_in_cross_release_groups': sum(v for k, v in size.items() if len(rels[k]) > 1), 'cross_release_groups': sum(len(v) > 1 for v in rels.values())})
save(pd.DataFrame(rows), 'groups'); print('edges', len(E), 'pairs with the unlabelled pool, not used', miss, 'subsets', sorted({k[0] for k in key}))

# ---------------------------------------------------------------- dice gap
bs['stem'] = bs.image.map(cp.stem); grp = dict(zip(zip(bs.release, bs.stem), bs.recording_group))
tw = pd.read_csv(REL + '/overlap/twins_exact.csv'); tw['release'] = tw.dataset.map(lambda d: cp.RELEASE.get(d, d)); tw['image'] = tw.id.astype(str)
sim = tw[tw.set == 'in-split test'].set_index(['release', 'image']).best_corr.astype(float)
by = {}
for (p, n, s), df in frames.items(): by.setdefault((p, n), {})[s] = df
SEG = ['main', 'abl_A4', 'seg_unet', 'seg_nnunet', 'seg_transunet', 'seg_vmunet']; SEG = [s for s in SEG if ('paper', s) in by and ('benchmark', s) in by]
D = {}
for n in SEG:
    v = {p: cp.seed_mean_per_image(by[(p, n)], sets['masks_independent'], 'dice') for p in ('benchmark', 'paper')}
    jj = pd.concat([v['benchmark'].rename('b'), v['paper'].rename('p')], axis=1, join='inner').dropna(); D[n] = jj.b - jj.p
D = pd.DataFrame(D); s_ = sim.loc[D.index].to_numpy(); rl = D.index.get_level_values(0).to_numpy(); g_ = np.array([grp[k] for k in D.index])
rows = []
for lab, mk in [('all', np.ones(len(D), bool))] + [(r, rl == r) for r in ('JNU-IFM', 'PSFHS', 'MF-Video')] + [('without PSFHS', rl != 'PSFHS')] + [(f'r < {c:.2f}', s_ < c) for c in (.97, .95, .93, .90)]:
    x = D[mk]; a_, lo, hi = boot(x.mean(axis=1), g_[mk]); rows.append({'images': lab, 'n': int(mk.sum()), 'recordings': len(set(g_[mk])), 'mean_gap': a_, 'lo': lo, 'hi': hi, **{NAME(n): x[n].mean() for n in SEG}})
save(pd.DataFrame(rows), 'dice_gap')

# ---------------------------------------------------------------- zoom, three runs
def per_image_zoom(p, n, z):
    """mean over runs of the per-image AoP and landmark errors, unzoomed and zoomed"""
    out = []
    for s, df in by[(p, n)].items():
        zz = ZOOM.get((p, n, s))
        if zz is None: continue
        h = held(df).set_index('image'); h = h[~h.index.duplicated()]; h['a0'] = (h.aop_pred - h.aop_true).abs()
        q = zz[(zz.release == 'IUGC 2025') & np.isclose(zz.zoom, z)].drop_duplicates('image').set_index('image')
        q = q.assign(a1=(q.aop_pred - q.aop_true).abs(), l1=q.landmark_error_px)
        jj = h[['a0', 'landmark_error_px']].rename(columns={'landmark_error_px': 'l0'}).join(q[['a1', 'l1']], how='inner').dropna()
        out.append(jj)
    if not out: return None
    ix = out[0].index
    for o in out[1:]: ix = ix.intersection(o.index)
    return sum(o.loc[ix] for o in out) / len(out), len(out)


ZOOM = {}
for z in sorted(glob.glob(ZIPS + '/results_*.zip')):
    with zipfile.ZipFile(z) as f:
        for n in f.namelist():
            mm = re.search(r'eval/([a-z]+)__(.+)__s(\d+)/zoom\.csv$', n)
            if mm: ZOOM[(('paper' if mm.group(1) == 'paperscore' else mm.group(1)), mm.group(2), int(mm.group(3)))] = pd.read_csv(io.BytesIO(f.read(n)), dtype={'image': str})
rows, pair = [], []
for z in (.8, 1.25):
    keep = {}
    for n in ('main', 'abl_A4', 'abl_A4_scale', 'lmk_phdnet', 'lmk_hrnet_w32'):
        if ('benchmark', n) not in by: print('no runs named', n); continue
        x, k = per_image_zoom('benchmark', n, z); da, dl = x.a1 - x.a0, x.l1 - x.l0; keep[n] = (da, dl)
        a_, lo, hi = boot(da); l_, l1, l2 = boot(dl); rows.append({'zoom': z, 'network': NAME(n), 'runs': k, 'images': len(x), 'aop_before': x.a0.mean(), 'aop_after': x.a1.mean(), 'daop': a_, 'lo': lo, 'hi': hi, 'dpx': l_, 'px_lo': l1, 'px_hi': l2})
    for a_, b_ in (('main', 'abl_A4'), ('main', 'lmk_hrnet_w32'), ('main', 'abl_A4_scale'), ('abl_A4_scale', 'abl_A4')):
        for i, u in enumerate(('AoP', 'px')):
            d = (keep[a_][i] - keep[b_][i]).dropna(); e, lo, hi = boot(d); pair.append({'zoom': z, 'difference': f'{NAME(a_)} minus {NAME(b_)}', 'unit': u, 'n': len(d), 'mean': e, 'lo': lo, 'hi': hi})
save(pd.DataFrame(rows), 'zoom_runs'); save(pd.DataFrame(pair), 'zoom_pairs')

# ---------------------------------------------------------------- the angle in every run
one = pd.read_csv(PD + 'A_decoders_per_image.csv'); one = one[one.decoder.str.startswith('soft-argmax')]
spread = pd.read_csv(PD + 'A_heatmap_stats.csv'); spread = spread[spread.landmark == 'FH2'].set_index(['model', 'id']).spread_px
R = {}
for k in sorted(frames):
    x = held(frames[k])
    if len(x) == 501: R[k] = x.reset_index(drop=True)
for n in one.model.unique():
    x = one[one.model == n].rename(columns={'id': 'image'}).reset_index(drop=True); x['FH2_spread_px'] = spread.loc[n].reindex(x.image).to_numpy(); R[('paper', n, 42)] = x
print('\nruns with the angle on all 501 images:', len(R)); print(pd.Series([(k[0], k[1]) for k in R]).value_counts().to_string())


def deming(p, t):
    """line true = a + b * predicted with equal error variances"""
    sx, sy, sxy = p.var(ddof=1), t.var(ddof=1), np.cov(p, t)[0, 1]; b = (sy - sx + np.sqrt((sy - sx) ** 2 + 4 * sxy ** 2)) / (2 * sxy); return t.mean() - b * p.mean(), b


rows = []
for (p, n, s), x in R.items():
    t_, q_ = x.aop_true.to_numpy(float), x.aop_pred.to_numpy(float); d = q_ - t_; ses = x.image.astype(str).map(lambda i: i.split('_')[0]).to_numpy()
    cut = np.quantile(t_, [1 / 3, 2 / 3, .9]); hi = t_ >= 120
    o = np.empty_like(q_); co = {}
    for k in np.unique(ses):
        a_, b_ = deming(q_[ses != k], t_[ses != k]); o[ses == k] = a_ + b_ * q_[ses == k]; co[k] = b_
    e = np.abs(d); r = {'split': SPLIT[p], 'network': NAME(n), 'run': s, 'mae': e.mean(), 'bias': d.mean(), 'low_third': d[t_ <= cut[0]].mean(), 'high_third': d[t_ >= cut[1]].mean(), 'top_tenth': d[t_ >= cut[2]].mean(),
         'sens120': (q_[hi] >= 120).mean(), 'spec120': (q_[~hi] < 120).mean(), 'recal_mae': np.abs(o - t_).mean(), 'recal_high_third': (o - t_)[t_ >= cut[1]].mean(), 'recal_sens': (o[hi] >= 120).mean(), 'recal_spec': (o[~hi] < 120).mean(),
         'n20': int((e > 20).sum())}
    if 'FH2_spread_px' in x and x.FH2_spread_px.notna().all():
        top = np.argsort(-x.FH2_spread_px.to_numpy(float))[:25]; r['n20_flagged'] = int((e[top] > 20).sum()); r['mae_rest'] = np.delete(e, top).mean()
    if 'aop_pred_local24' in x and x.aop_pred_local24.notna().all():
        l = x.aop_pred_local24.to_numpy(float); r['local_mae'] = np.abs(l - t_).mean(); r['local_bias'] = (l - t_).mean()
    rows.append(r)
A = pd.DataFrame(rows); save(A, 'angle_runs')
G = A.groupby(['split', 'network'], sort=False).agg(**{c + '_' + f: (c, f) for c in ('mae', 'high_third', 'sens120', 'spec120', 'recal_mae', 'recal_sens', 'recal_spec', 'local_mae', 'n20', 'n20_flagged') if c in A for f in ('mean', 'min', 'max')}, runs=('run', 'size')).reset_index(); save(G, 'angle_networks')
print('over all runs: high third', A.high_third.min(), A.high_third.max(), 'sens', A.sens120.min(), A.sens120.max(), 'spec', A.spec120.min(), A.spec120.max(), '| recal sens', A.recal_sens.min(), A.recal_sens.max(), 'spec', A.recal_spec.min(), A.recal_spec.max(), '| flagged', A.n20_flagged.sum(), 'of', A.n20.sum())
# local decoder minus trained decoder, image by image, mean over runs
rows = []
for k in A[['split', 'network']].drop_duplicates().itertuples(index=False):
    xs = [x for (p, n, s), x in R.items() if SPLIT[p] == k[0] and NAME(n) == k[1] and 'aop_pred_local24' in x and x.aop_pred_local24.notna().all()]
    if xs:
        d = np.mean([(x.set_index('image').aop_pred_local24 - x.set_index('image').aop_true).abs() - (x.set_index('image').aop_pred - x.set_index('image').aop_true).abs() for x in [y.sort_values('image') for y in xs]], axis=0)
        e, lo, hi = boot(d); rows.append({'split': k[0], 'network': k[1], 'runs': len(xs), 'local_minus_trained': e, 'lo': lo, 'hi': hi})
save(pd.DataFrame(rows), 'local_runs')

# ---------------------------------------------------------------- the four models analysed in detail: correction across sessions
rows = []
for n in ('main', 'abl_A4', 'joint_dtnet', 'lmk_phdnet'):
    x = one[one.model == n].reset_index(drop=True); t_, q_ = x.aop_true.to_numpy(), x.aop_pred.to_numpy(); ses = x.id.map(lambda i: i.split('_')[0]).to_numpy(); o = np.empty_like(q_); co = {}
    for k in np.unique(ses):
        a_, b_ = deming(q_[ses != k], t_[ses != k]); o[ses == k] = a_ + b_ * q_[ses == k]; co[f'fitted_on_other_than_{k}'] = f'{a_:.1f} + {b_:.2f} x'
    hi = t_ >= 120; ut = t_ >= np.quantile(t_, 2 / 3); r = {'network': NAME(n)}
    for tag, y in (('raw', q_), ('corrected', o)):
        k1, k0 = int((y[hi] >= 120).sum()), int((y[~hi] < 120).sum()); a_, b_ = wilson(k1, hi.sum()); c_, d_ = wilson(k0, (~hi).sum())
        r.update({tag + '_mae': np.abs(y - t_).mean(), tag + '_sd': np.abs(y - t_).std(ddof=1), tag + '_high_third': (y - t_)[ut].mean(), tag + '_sens': k1 / hi.sum(), tag + '_sens_lo': a_, tag + '_sens_hi': b_, tag + '_spec': k0 / (~hi).sum(), tag + '_spec_lo': c_, tag + '_spec_hi': d_})
    e, lo, up = boot(np.abs(o - t_) - np.abs(q_ - t_)); r.update({'mae_change': e, 'lo': lo, 'hi': up, **co}); rows.append(r)
save(pd.DataFrame(rows).T.reset_index(), 'recal'); print('sessions', pd.Series(ses).value_counts().to_dict(), 'at least 120:', pd.Series(ses[hi]).value_counts().to_dict())

# ---------------------------------------------------------------- grid
x = pd.read_csv(PD + 'aop_per_image.csv'); x = x[(x.model == x.model.iloc[0]) & (x.set.str.contains('held'))]
P = {k: x[[f'{k}_true_x', f'{k}_true_y']].to_numpy(float) for k in ('PS1', 'PS2', 'FH2')}


def aop(P):
    u, v = P['PS1'] - P['PS2'], P['FH2'] - P['PS2']; return np.degrees(np.arccos(np.clip((u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1), -1, 1)))


d = np.abs(aop({k: np.floor(v + .5) for k, v in P.items()}) - aop(P)); print('\nrounding every point to a whole pixel moves the angle by', d.mean().round(2), 'on average, median', np.median(d).round(2), '95th percentile', np.percentile(d, 95).round(2), 'maximum', d.max().round(2), 'n', len(d))

# ---------------------------------------------------------------- dropped by the 1.25 zoom
x = held(frames[('benchmark', 'main', 42)]).drop_duplicates('image').set_index('image'); z = ZOOM[('benchmark', 'main', 42)]; z = z[(z.release == 'IUGC 2025') & np.isclose(z.zoom, 1.25)].dropna(subset=['aop_pred'])
out = ~x.index.isin(set(z.image)); print('\n1.25 zoom drops', int(out.sum()), 'of', len(x), '| mean AoP dropped', round(x.aop_true[out].mean(), 1), 'kept', round(x.aop_true[~out].mean(), 1), '| at least 120: dropped', round((x.aop_true[out] >= 120).mean(), 3), 'kept', round((x.aop_true[~out] >= 120).mean(), 3))

# ---------------------------------------------------------------- explanation maps
x = pd.read_csv(PD + 'xai_sanity.csv')
for c in [c for c in x if c.startswith('rho_')]: print(c, 'mean %.3f, 95%% interval %.3f to %.3f' % boot(x[c].dropna()), 'range %.2f to %.2f' % (x[c].min(), x[c].max()), 'n', x[c].notna().sum())

# ---------------------------------------------------------------- validation error in pixels (the code stores millimetres at 0.5 mm per pixel for every release with landmarks)
ri = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'retraining', 'run_info.csv')   # from compare_protocols.py; only in the paper's source folder
if os.path.isfile(ri):
    i = pd.read_csv(ri); i = i[i.model.str.startswith('lmk_')]
    print((i.groupby(['protocol', 'network']).best_val.mean() / 0.5).round(2).to_string())
