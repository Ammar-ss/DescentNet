"""three_run_means.py - the two splits compared on the means of three training runs per network.

    python3 -I three_run_means.py BUILD RETRAINING_ZIPS OUT_DIR

BUILD is the repository folder, RETRAINING_ZIPS the folder with the result archives (release/retraining). Writes
three_run_means.csv (Table 8, mean and SD over the runs with seeds 42, 1 and 2, difference with its 95% interval),
dice_gap_three_runs.csv (the Dice gap by release, similarity and patient, Table S34) and unseen_three_runs.csv (landmark error on
the 113 held-out images that no training part contains). Intervals resample recording groups for Dice and images otherwise.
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


SEEDS = (42, 1, 2)
rows = []
for n in ['main', 'abl_A4', 'abl_A4_scale'] + MASK[2:] + LMK[2:]:
    for c, keys, grouped in (('dice', 'masks_independent', True), ('landmark_error_px', 'landmarks_heldout', False), ('aop', 'landmarks_heldout', False)):
        a = {s: v for s in SEEDS if (v := col(('paper', n, s), keys, c)) is not None}
        b = {s: v for s in SEEDS if (v := col(('benchmark', n, s), keys, c)) is not None}
        both = [s for s in SEEDS if s in a and s in b]
        r = dict(network=name(n), metric=c, runs_earlier=len(a), runs_new=len(b), pairs=len(both))
        for t, x in (('earlier', a), ('new', b)):
            m = [v.mean() for v in x.values()]
            if m: r.update({t: np.mean(m), t + '_sd': np.std(m, ddof=1) if len(m) > 1 else np.nan, t + '_range': max(m) - min(m)})
        if both:
            d = pd.concat([(b[s] - a[s]).rename(s) for s in both], axis=1).dropna()
            m, lo, hi = boot(d.mean(axis=1), new.recording_group.reindex(d.index).to_numpy() if grouped else None)
            r.update(n=len(d), diff=m, lo=lo, hi=hi, new_paired=np.mean([b[s].mean() for s in both]), diff_min=d.mean().min(), diff_max=d.mean().max())
        if a or b: rows.append(r)
save(pd.DataFrame(rows), 'three_run_means')

rows = []
for n in LMK:
    d = pd.concat([(col(('benchmark', n, s), 'landmarks_never_seen', 'landmark_error_px') - col(('paper', n, s), 'landmarks_never_seen', 'landmark_error_px')).rename(s) for s in SEEDS], axis=1).dropna()
    m, lo, hi = boot(d.mean(axis=1)); rows.append(dict(network=name(n), n=len(d), diff=m, lo=lo, hi=hi))
save(pd.DataFrame(rows), 'unseen_three_runs')

D = pd.DataFrame({n: pd.concat([(col(('benchmark', n, s), 'masks_independent', 'dice') - col(('paper', n, s), 'masks_independent', 'dice')).rename(s) for s in SEEDS], axis=1).mean(axis=1) for n in MASK}).dropna()
g, sm, rel = new.recording_group.reindex(D.index).to_numpy(), sim.reindex(D.index).to_numpy(), D.index.get_level_values(0).to_numpy()
who = np.array([patient.get(video(i[1])) for i in D.index], object)
old['patient'] = old.image.map(video).map(patient); seen = set(old[(old.split == 'train') & old.patient.notna()].patient); known = np.array([x in seen for x in who])
m = pd.read_csv(REL + '/overlap/image_matches.csv.gz'); m = m[(m.dataset == 'PSFHS') & (m['other dataset'] == 'JNU-IFM') & (m.correlation >= .99)]
shown = {os.path.splitext(os.path.basename(i))[0]: patient[video(j)] for i, j in zip(m.image, m['closest image there'])}      # PSFHS images whose duplicate shows a patient
twin = np.array([r == 'PSFHS' and shown.get(str(i[1])) in seen | {shown[x] for x in old[(old.split == 'train') & (old.dataset == 'PSFHS')].id.astype(str) if x in shown} for r, i in zip(rel, D.index)])
groups = [('All common images', np.ones(len(D), bool))] + [(r, rel == r) for r in ('JNU-IFM', 'PSFHS', 'MF-Video')] + [('All but PSFHS', rel != 'PSFHS')]
groups += [(f'r below {c:.2f}', sm < c) for c in (.97, .95, .93, .90)] + [('Patient in earlier training part', known), ('All others', ~known), ('All others but PSFHS images of a patient known through a duplicate', ~known & ~twin)]
one_psfhs = np.where(rel == 'PSFHS', 'PSFHS', g.astype(object))       # PSFHS names no patients, so its images also count as one group
rows = []
for lab, m in groups:
    for more, h in (('', g), (', PSFHS as one group', one_psfhs)):
        if more and lab not in ('All common images', 'All others'): continue
        a, lo, hi = boot(D[m].mean(axis=1), h[m]); rows.append(dict(images=lab + more, n=int(m.sum()), groups=len(set(h[m])), gap=a, lo=lo, hi=hi))
save(pd.DataFrame(rows), 'dice_gap_three_runs')
