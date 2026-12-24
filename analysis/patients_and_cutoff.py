"""patients_and_cutoff.py - four checks on released files, no training needed.

    python3 -I patients_and_cutoff.py BUILD RETRAINING_ZIPS OUT_DIR

BUILD holds release/ and scripts/compare_protocols.py, RETRAINING_ZIPS the result archives (results_*.zip).
Writes one CSV per check to OUT_DIR and prints what the paper quotes.

  patients      how many patients have videos in more than one part of each split (release/split/jnu_ifm_patients.csv holds the
             video-to-patient table of the JNU-IFM corrigendum, 10.1016/j.dib.2022.108128)
  dice_gap   the Dice gap between the splits on the common images of patients who are in neither training set
  own_test   Dice on the test part of the de-duplicated split with and without those patients
  cutoff     sensitivity and specificity at 120 degrees for the same networks trained on each split
  spread     median, quartiles and extremes of the AoP error of the four models with final checkpoints
  causes     which points cause the AoP errors above 20 degrees
"""
import glob, importlib.util, os, re, sys
import numpy as np, pandas as pd

BUILD, ZIPS, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
spec = importlib.util.spec_from_file_location('cp', BUILD + '/scripts/compare_protocols.py')
cp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cp)
REL = BUILD + '/release'
B = 5000


def boot(d, groups=None):
    """mean and 95% percentile interval; resamples whole groups when they are given"""
    d = np.asarray(d, float); rng = np.random.default_rng(0)
    if groups is None: m = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)])
    else:
        g = np.asarray(groups); ix = [np.nonzero(g == k)[0] for k in pd.unique(g)]
        s = np.array([d[i].sum() for i in ix]); n = np.array([len(i) for i in ix]); p = rng.integers(0, len(ix), (B, len(ix))); m = s[p].sum(1) / n[p].sum(1)
    return (d.mean(), *np.percentile(m, [2.5, 97.5]))


def save(df, name): df.to_csv(f'{OUT}/{name}.csv', index=False, float_format='%.5f'); print(f'\n== {name}\n' + df.round(4).to_string(index=False))


video = lambda s: (re.search(r'(20\d{6}T\d{6})', str(s)) or [None, None])[1]
patient = pd.read_csv(REL + '/split/jnu_ifm_patients.csv').set_index('video').patient.to_dict()
new = pd.read_csv(REL + '/split/benchmark_split.csv'); old = pd.read_csv(REL + '/split/paper_split.csv')
new['image_id'] = new.image.map(cp.stem); old['image_id'] = old.image.map(cp.stem); old['release'] = old.dataset.map(lambda d: cp.RELEASE.get(d, d))
for d in (new, old): d['patient'] = d.image.map(video).map(patient)

# ---------------------------------------------------------------- patients
rows = []
for name, d in (('earlier', old), ('de-duplicated', new)):
    q = d[d.patient.notna()]; tr = set(q[q.split == 'train'].patient); parts = q.groupby('patient').split.agg(set)
    for r, t in q[q.split == 'test'].groupby('release'):
        x = t.patient.isin(tr); rows.append({'split': name, 'release': r, 'test_images': len(t), 'test_patients': t.patient.nunique(), 'patients_also_in_training': t[x].patient.nunique(), 'their_test_images': int(x.sum()), 'share': x.mean()})
    print(name, 'patients in one part only', int((parts.map(len) == 1).sum()), 'in train and test', int(parts.map(lambda s: {'train', 'test'} <= s).sum()), 'of', len(parts))
save(pd.DataFrame(rows), 'patients')
mv = new[new.subset == 'MFV-train']; jv = set(new[new.release == 'JNU-IFM'].image.map(video)); print('MF-Video training frames', len(mv), 'with the recording time of a JNU-IFM video', int(mv.image.map(video).isin(jv).sum()), 'videos', mv.image.map(video).nunique())

# ---------------------------------------------------------------- Dice without patients who are in a training set
frames = {(('paper' if p == 'paperscore' else p), n, s): cp.run_frame(v) for (p, n, s), v in cp.read_results(ZIPS).items()}
for k, v in cp.stored_paper_runs(REL).items(): frames.setdefault(k, v)
by = {}
for (p, n, s), df in frames.items(): by.setdefault((p, n), {})[s] = df
sets = cp.common_sets(REL); SEG = [s for s in ('main', 'abl_A4', 'seg_unet', 'seg_nnunet', 'seg_transunet', 'seg_vmunet') if ('paper', s) in by and ('benchmark', s) in by]
D = {}
for n in SEG:
    v = {p: cp.seed_mean_per_image(by[(p, n)], sets['masks_independent'], 'dice') for p in ('benchmark', 'paper')}
    j = pd.concat([v['benchmark'].rename('b'), v['paper'].rename('p')], axis=1, join='inner').dropna(); D[n] = j.b - j.p
D = pd.DataFrame(D); who = new.drop_duplicates(['release', 'image_id']).set_index(['release', 'image_id'])
w = who.patient.reindex(D.index).to_numpy(); g = who.recording_group.reindex(D.index).to_numpy()
tn, to = set(new[(new.split == 'train') & new.patient.notna()].patient), set(old[(old.split == 'train') & old.patient.notna()].patient)
inn, ino = np.array([x in tn for x in w]), np.array([x in to for x in w]); rows = []
for lab, m in (('all common images', np.ones(len(D), bool)), ('patient not in the de-duplicated training part', ~inn), ('patient not in the earlier training part', ~ino), ('patient in neither training part', ~inn & ~ino), ('patient in the earlier training part', ino)):
    if m.sum(): a, lo, hi = boot(D[m].mean(axis=1), g[m]); rows.append({'images': lab, 'n': int(m.sum()), 'recordings': len(set(g[m])), 'patients_known': int(pd.Series(w[m]).nunique()), 'mean_gap': a, 'lo': lo, 'hi': hi, **{cp.model_name(n): D[n][m].mean() for n in SEG}})
save(pd.DataFrame(rows), 'dice_gap_patients')
bad = new[(new.split == 'test') & new.patient.isin(tn)]; bad = set(zip(bad.release, bad.image_id)); rows = []
for n in SEG:
    a = cp.seed_mean_per_image(by[('benchmark', n)], sets['benchmark_test'], 'dice').dropna(); m = np.array([k in bad for k in a.index]); rows.append({'network': cp.model_name(n), 'n': len(a), 'dice': a.mean(), 'n_without': int((~m).sum()), 'dice_without': a[~m].mean(), 'dice_of_those_left_out': a[m].mean()})
save(pd.DataFrame(rows), 'own_test_patients')

# ---------------------------------------------------------------- the 120 degree cut-off under each split
one = pd.read_csv(BUILD + '/figures/plot_data/A_decoders_per_image.csv'); one = one[one.decoder.str.startswith('soft-argmax')].rename(columns={'id': 'image'})
held = {}
for (p, n), runs in by.items():
    for s, df in runs.items():
        if 'aop_pred' not in df: continue
        x = df[pd.MultiIndex.from_frame(df[['release', 'image']]).isin(list(sets['landmarks_heldout']))].dropna(subset=['aop_true', 'aop_pred']).drop_duplicates('image')
        if len(x) == 501: held[(p, n, s)] = x.set_index('image')[['aop_true', 'aop_pred']]
for n in one.model.unique(): held[('paper', n, 42)] = one[one.model == n].drop_duplicates('image').set_index('image')[['aop_true', 'aop_pred']]
rows, pos, neg, pooled = [], None, None, {'found': [], 'kept': []}
for n in ('main', 'abl_A4', 'lmk_phdnet', 'lmk_hrnet_w32'):
    r = {'network': cp.model_name(n)}; part = {}
    for p in ('paper', 'benchmark'):
        xs = [v.sort_index() for (a, b, s), v in held.items() if (a, b) == (p, n)]; t = xs[0].aop_true.to_numpy(); hi = t >= 120
        ok = np.mean([(x.aop_pred.to_numpy() >= 120) == hi for x in xs], axis=0); part[p] = ok; tag = 'earlier' if p == 'paper' else 'new'
        r.update({tag + '_runs': len(xs), tag + '_sens': ok[hi].mean(), tag + '_spec': ok[~hi].mean()})
    d = part['benchmark'] - part['paper']; a, lo, up = boot(d[hi]); c, cl, cu = boot(d[~hi]); pooled['found'].append(d[hi]); pooled['kept'].append(d[~hi])
    r.update({'sens_change': a, 'sens_lo': lo, 'sens_hi': up, 'spec_change': c, 'spec_lo': cl, 'spec_hi': cu, 'positives': int(hi.sum())}); rows.append(r)
a, lo, up = boot(np.mean(pooled['found'], axis=0)); c, cl, cu = boot(np.mean(pooled['kept'], axis=0)); rows.append({'network': 'mean of the four', 'sens_change': a, 'sens_lo': lo, 'sens_hi': up, 'spec_change': c, 'spec_lo': cl, 'spec_hi': cu, 'positives': int(hi.sum())})
save(pd.DataFrame(rows), 'cutoff')

# ---------------------------------------------------------------- spread and causes of the AoP error, four models with final checkpoints
aop = lambda a, b, f: np.degrees(np.arccos(np.clip(np.dot(a - b, f - b) / np.linalg.norm(a - b) / np.linalg.norm(f - b), -1, 1)))
rows, big = [], []
for f in sorted(glob.glob(REL + '/audit_out/step5/aop/*.csv')):
    x = pd.read_csv(f); x = x[x.set.str.contains('held')]; e = x.aop_error_deg.to_numpy(float); a = np.abs(e); q = np.percentile(a, [25, 50, 75, 95]); hi = x.aop_true_deg.to_numpy(float) >= 120; n = cp.model_name(os.path.basename(f)[:-4])
    rows.append({'network': n, 'n': len(x), 'mean': a.mean(), 'sd': a.std(ddof=1), 'median': q[1], 'q25': q[0], 'q75': q[2], 'p95': q[3], 'max': a.max(), 'median_at_least_120': np.median(a[hi]), 'median_below_120': np.median(a[~hi]), 'above_20': int((a > 20).sum())})
    for r in x[a > 20].itertuples():
        P = {k: np.array([getattr(r, f'{k}_pred_x'), getattr(r, f'{k}_pred_y')], float) for k in ('PS1', 'PS2', 'FH2')}; T = {k: np.array([getattr(r, f'{k}_true_x'), getattr(r, f'{k}_true_y')], float) for k in P}; t = r.aop_true_deg
        big.append({'network': n, 'image': r.id, 'aop_true': t, 'error': r.aop_error_deg, 'error_with_true_head_point': aop(P['PS1'], P['PS2'], T['FH2']) - t, 'error_with_true_symphysis': aop(T['PS1'], T['PS2'], P['FH2']) - t, **{f'{k}_px': np.linalg.norm(P[k] - T[k]) for k in P},
                    'ends_swapped': bool(np.linalg.norm(P['PS1'] - T['PS2']) + np.linalg.norm(P['PS2'] - T['PS1']) < np.linalg.norm(P['PS1'] - T['PS1']) + np.linalg.norm(P['PS2'] - T['PS2']))})
save(pd.DataFrame(rows), 'spread'); big = pd.DataFrame(big); save(big, 'causes')
h, s = big.error_with_true_head_point.abs() <= 20, big.error_with_true_symphysis.abs() <= 20
print('errors above 20:', len(big), 'on', big.image.nunique(), 'images, of which in two or more models', int((big.groupby('image').size() > 1).sum()), '| true AoP at least 120:', int((big.aop_true >= 120).sum()), '| fixed by the true head point', int(h.sum()), 'by the true symphysis ends', int(s.sum()), 'by either', int((h & s).sum()), 'by neither', int((~h & ~s).sum()), '| ends swapped', int(big.ends_swapped.sum()), '| read too narrow', int((big.error < 0).sum()), '| images with true AoP >= 120', big[big.aop_true >= 120].image.nunique())
