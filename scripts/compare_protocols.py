#!/usr/bin/env python
"""Compare the two training protocols on the same independent test images, from the scores of the Kaggle runs.

    python scripts/compare_protocols.py --results /path/to/results_zips --out protocol_comparison

Runs on a laptop in a few minutes and needs no GPU, images or weights. --results is a folder holding the
results_<notebook>.zip files of kaggle/run_jobs.py (or their unpacked folders). The main runs of the paper (the earlier
split, seed 42, and DescentNet seeds 1 and 2), trained by the same code and settings after the BatchNorm fix, come
from release/runs/ unless E2 scored them again on Kaggle, and count as seeds of the paper protocol. Their outline HD95
per image is stored only for DescentNet and A4 (seed 42).

The common test images (from release/overlap/twins_exact.csv and release/split/benchmark_split.csv):
  masks_independent      156 images with masks that are in the test split of the benchmark and have no near-copy
                         (r >= 0.99) among the training images of the paper's split, so neither protocol trained on them
  masks_independent_r095 the 107 of them without even a looser match (r >= 0.95)
  landmarks_heldout      the 501 IUGC 2025 test images; 388 of them were unlabelled training images of the paper's split
  landmarks_never_seen   the 113 of them that were not
  paper_test_masks       the 763 test images of the paper's split with masks (the in-split test the paper reported),
                         for runs of the paper's split only
  paper_test_landmarks   the IUGC 2025 test images of the paper's split with landmarks, for runs of the paper's split only
  benchmark_test         every test image of the benchmark, for runs of the benchmark split only

Files written to --out:
  per_run.csv          one row per run and test set: Dice, HD95 (px), landmark error (px) and the AoP agreement
                       (MAE, bias, 95% limits of agreement, slope of the difference on the mean, ICC(A,1), share within
                       5 and 10 degrees, sensitivity and specificity at 120 degrees, bias in each third of the true AoP)
  per_model.csv        the same over seeds: mean, standard deviation and number of seeds
  protocol_delta.csv   benchmark minus paper protocol for each network, paired on the same images (each image
                       averaged over seeds first): mean difference, bootstrap 95% CI, Wilcoxon p
  ranking.csv          rank of every network under each protocol, and the Spearman correlation between protocols
  optimism.csv         how far each protocol's own test set overstates the score on the independent images: Dice,
                       HD95 and landmark error on the own test minus the same on masks_independent or
                       landmarks_heldout, per run and as mean and SD over seeds
  size_control.csv     the same-size control (notebook F1): U-Net and PHD-Net trained on the paper split cut to the
                       benchmark's number of training images per release (protocol papersmall), against the paper and
                       benchmark runs of the same network on the independent images, paired per image
  run_info.csv         training images, epochs trained and best validation value of every Kaggle run, from its log
                       (the validation images of the paper's split include near-copies of training images)
  zoom.csv             change in Dice and AoP error when the test images are zoomed by 0.8 and 1.25
  scale_augmentation.csv  A4 against A4 trained with scale augmentation, paired per image
  checks.md            coverage of every run, runs missing from the plan, and stored against re-scored paper runs
  REPORT.md            the main tables in plain text
  tables.tex           LaTeX rows of the main tables
"""
import argparse
import glob
import io
import json
import os
import re
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
NAMES = {'main': 'DescentNet', 'abl_A4': 'A4', 'abl_A4_scale': 'A4 + scale aug.', 'seg_unet': 'U-Net',
         'seg_nnunet': 'nnU-Net-style', 'seg_transunet': 'TransUNet-style', 'seg_vmunet': 'VM-UNet-style',
         'lmk_phdnet': 'PHD-Net-style', 'lmk_hrnet_w32': 'HRNet-style', 'joint_dtnet': 'DTNet-style'}
ORDER = list(NAMES)
RELEASE = {'IUGC2024': 'IUGC 2025'}
PLAN_BENCHMARK = ['main', 'abl_A4', 'abl_A4_scale', 'seg_unet', 'seg_nnunet', 'seg_transunet', 'seg_vmunet',
                  'lmk_phdnet', 'lmk_hrnet_w32']
PLAN_PAPER = ['abl_A4', 'seg_unet', 'seg_nnunet', 'seg_transunet', 'seg_vmunet', 'lmk_phdnet', 'lmk_hrnet_w32']
PLAN_SMALL = ['seg_unet', 'lmk_phdnet']        # the same-size control (protocol papersmall, notebook F1)
SETS_MASK = ['masks_independent', 'masks_independent_r095', 'paper_test_masks', 'benchmark_test']
SETS_LMK = ['landmarks_heldout', 'landmarks_never_seen', 'paper_test_landmarks', 'benchmark_test']
LOWER_BETTER = {'hd95_px', 'landmark_error_px', 'aop_mae'}
RNG_SEED = 0
Z975 = 1.959964


def md(df, nd=3, index=False):
    """a pandas frame as a Markdown table (no extra package needed)"""
    df = df.reset_index() if index else df
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return '' if np.isnan(v) else f'{v:.{nd}f}'
        return str(v)
    cols = [' '.join(str(x) for x in c if str(x)) if isinstance(c, tuple) else str(c) for c in df.columns]
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    lines += ['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in df.itertuples(index=False)]
    return '\n'.join(lines)


def stem(p):
    return os.path.splitext(os.path.basename(str(p).replace('\\', '/')))[0]


def model_name(n):
    return NAMES.get(n, n)


# ------------------------------------------------------------------------------------------------ inputs
def common_sets(release, strict=None, strict_threshold=0.90):
    """{set name: set of (release, image)}; with strict (test_neighbours.csv of audit/leak_check.py), also the
    independent mask set and the benchmark test set without the test images that have a training or validation
    image at r >= strict_threshold"""
    t = pd.read_csv(os.path.join(release, 'overlap', 'twins_exact.csv'))
    b = pd.read_csv(os.path.join(release, 'split', 'benchmark_split.csv'))
    t['release'] = t.dataset.map(lambda d: RELEASE.get(d, d))
    t['image'] = t.id.astype(str)
    b['image'] = b.image.map(stem)
    t = t.merge(b[['release', 'image', 'split']], on=['release', 'image'], how='left')
    key = lambda d: set(zip(d.release, d.image))
    ins = t[(t.set == 'in-split test') & (t.has_seg == 1)]
    ins_l = t[(t.set == 'in-split test') & (t.has_lmk == 1) & (t.release == 'IUGC 2025')]
    held = t[t.set != 'in-split test']
    bt = b[b.split == 'test']
    out = {
        'masks_independent': key(ins[(ins.best_corr < 0.99) & (ins.split == 'test')]),
        'masks_independent_r095': key(ins[(ins.best_corr < 0.95) & (ins.split == 'test')]),
        'paper_test_masks': key(ins),
        'paper_test_landmarks': key(ins_l),
        'landmarks_heldout': key(held),
        'landmarks_never_seen': key(held[held.self_in_training == 0]),
        'benchmark_test': set(zip(bt.release, bt.image)),
    }
    if strict:
        n = pd.read_csv(strict)
        if not {'release', 'image', 'best_r'} <= set(n.columns):
            raise SystemExit(f'{strict} is not a test_neighbours.csv of audit/leak_check.py')
        n = n[n.best_r >= strict_threshold]
        excl = set(zip(n.release, n.image.map(stem)))
        unknown = excl - out['benchmark_test']
        if unknown:
            raise SystemExit(f'{len(unknown)} images of {strict} are not test images of the benchmark split')
        out['excluded_strict'] = excl
        out['masks_independent_strict'] = out['masks_independent'] - excl
        out['benchmark_test_strict'] = out['benchmark_test'] - excl
    return out


def read_results(folder):
    """{(protocol, name, seed): {'per_image': df, 'zoom': df or None, 'paper_test': df or None, 'summary': dict}}
    from results_*.zip files and unpacked folders"""
    runs, logs = {}, {}

    def add(jid, files):
        try:
            proto, name, s = jid.split('__')
            key = (proto, name, int(s.lstrip('s')))
        except ValueError:
            return
        if 'DONE' not in files or 'per_image.csv' not in files:
            return
        rd = lambda f: pd.read_csv(io.BytesIO(files[f])) if f in files else None
        runs[key] = dict(per_image=rd('per_image.csv'), zoom=rd('zoom.csv'), paper_test=rd('per_image_paper_test.csv'),
                         summary=json.loads(files['summary.json']) if 'summary.json' in files else {},
                         log=logs.get(jid))

    for z in sorted(glob.glob(os.path.join(folder, '**', '*.zip'), recursive=True)):
        with zipfile.ZipFile(z) as f:
            by = {}
            for n in f.namelist():
                if n.startswith('__MACOSX/') or os.path.basename(n).startswith('._'):
                    continue                         # files a Mac adds when it zips a folder again
                parts = n.split('/')
                if len(parts) >= 3 and parts[-3] == 'eval':
                    by.setdefault(parts[-2], {})[parts[-1]] = f.read(n)
                elif len(parts) >= 2 and parts[-2] == 'logs' and parts[-1].endswith('.log'):
                    logs[parts[-1][:-4]] = f.read(n).decode('utf-8', 'replace')
            for jid, files in by.items():
                add(jid, files)
    for lp in sorted(glob.glob(os.path.join(folder, '**', 'logs', '*__*__s*.log'), recursive=True)):
        logs.setdefault(os.path.basename(lp)[:-4], open(lp, errors='replace').read())
    for d in sorted(glob.glob(os.path.join(folder, '**', 'eval', '*__*__s*'), recursive=True)):
        if os.path.isdir(d):
            add(os.path.basename(d), {f: open(os.path.join(d, f), 'rb').read() for f in os.listdir(d)
                                      if os.path.isfile(os.path.join(d, f))})
    return runs


def log_info(text):
    """training images and epochs trained from the log of one Kaggle job (training and scoring share the log)"""
    if not text:
        return {}
    train = text.split('protocol_eval.py')[0]          # the scoring part prints the split again
    out = {}
    m = re.search(r'(?:benchmark split|split): train=(\d+) val=(\d+) test=(\d+)', train)
    if m:
        out.update(train_images=int(m.group(1)), val_images=int(m.group(2)))
    stops = re.findall(r'Early stop (?:at epoch|ep) (\d+)', train)
    eps = re.findall(r'Ep\s+(\d+)/(\d+)', train)
    if stops:
        out['epochs_trained'] = int(stops[-1])
    elif eps:
        out['epochs_trained'] = int(eps[-1][0])
    if eps:
        out['max_epochs'] = int(eps[-1][1])
    out['early_stopped'] = bool(stops) and out.get('epochs_trained', 0) < out.get('max_epochs', 10 ** 9)
    vals = re.findall(r'\b(va(?:_[A-Za-z]+)?)=([\d.]+)(mm)?\s+best=([\d.]+)', train)
    if vals:
        out.update(val_metric=vals[-1][0] + (' (mm)' if vals[-1][2] else ''), best_val=float(vals[-1][3]))
    return out


def stored_paper_runs(release):
    """the paper's runs from release/runs/ as {(paper, name, seed): per-image frame}. The HD95 in
    release/runs/eval/per_image.csv is the old definition (from every pixel inside the masks), so it is dropped; the
    outline HD95 per image comes from audit_out/step4/coverage_per_image.csv, which holds DescentNet and A4. AoP is
    stored for seed 42 of four runs only. An image in both the in-split and the held-out set appears once."""
    out = {}
    ins = pd.read_csv(os.path.join(release, 'runs', 'eval', 'per_image.csv'))
    held = pd.read_csv(os.path.join(release, 'runs', 'eval_iugc_test', 'per_image.csv'))
    aop_path = os.path.join(release, 'audit_out', 'step3', 'aop_per_image.csv')
    cov_path = os.path.join(release, 'audit_out', 'step4', 'coverage_per_image.csv')
    aop = pd.read_csv(aop_path) if os.path.exists(aop_path) else None
    cov = pd.read_csv(cov_path) if os.path.exists(cov_path) else None
    for df in [x for x in (ins, held, aop, cov) if x is not None]:
        df['release'] = df.dataset.map(lambda d: RELEASE.get(d, d))
        df['image'] = df.id.astype(str)
    for df in (ins, held):
        df['landmark_error_px'] = df.mre_mm / df.pixel_size
    for label in sorted(set(ins.model) | set(held.model)):
        name, _, s = label.partition('@')
        seed = int(s) if s else 42
        if name not in NAMES:
            continue
        a = ins[ins.model == label][['release', 'image', 'dice', 'landmark_error_px']]
        b = held[held.model == label][['release', 'image', 'landmark_error_px']]
        df = pd.concat([b, a], ignore_index=True).groupby(['release', 'image'], as_index=False).first()
        if cov is not None and label in set(cov.model):
            c = cov[cov.model == label].drop_duplicates(['release', 'image'])
            df = df.merge(c[['release', 'image', 'hd95_outline_px']].rename(columns={'hd95_outline_px': 'hd95_px'}),
                          on=['release', 'image'], how='left')
        if aop is not None and seed == 42 and name in set(aop.model):
            g = aop[aop.model == name].copy()
            g['held'] = g.set.str.startswith('IUGC')
            g = g.sort_values('held', ascending=False).drop_duplicates(['release', 'image'])
            g = g.rename(columns={'aop_true_deg': 'aop_true', 'aop_pred_deg': 'aop_pred'})
            df = df.merge(g[['release', 'image', 'aop_true', 'aop_pred']], on=['release', 'image'], how='left')
        df['source'] = 'stored'
        out[('paper', name, seed)] = df
    return out


def run_frame(r):
    """one frame per run: every scored image once (the benchmark test first, then the paper's own test)"""
    parts = [r['per_image']]
    if r.get('paper_test') is not None:
        parts.append(r['paper_test'])
    df = pd.concat(parts, ignore_index=True).drop_duplicates(['release', 'image'], keep='first')
    df['image'] = df.image.astype(str)
    df['source'] = 'kaggle'
    return df


# ------------------------------------------------------------------------------------------------ statistics
def icc_a1(y1, y2):
    """ICC(A,1): two-way, absolute agreement, single measurement (McGraw and Wong 1996)"""
    Y = np.column_stack([y1, y2]).astype(float)
    n, k = Y.shape
    gm = Y.mean()
    msr = k * ((Y.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((Y.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def aop_stats(t, p, thirds):
    d = p - t
    out = dict(n_aop=len(d), aop_mae=np.abs(d).mean(), aop_bias=d.mean())
    if len(d) >= 3:
        sd = d.std(ddof=1)
        out.update(aop_loa_low=d.mean() - Z975 * sd, aop_loa_high=d.mean() + Z975 * sd,
                   aop_slope=np.polyfit((p + t) / 2, d, 1)[0], aop_icc_a1=icc_a1(t, p))
    out.update(aop_within_5=np.mean(np.abs(d) <= 5), aop_within_10=np.mean(np.abs(d) <= 10),
               aop_n_over_20=int((np.abs(d) > 20).sum()))
    tt, pp = t >= 120, p >= 120
    if tt.any():
        out['aop_sens_120'] = (pp & tt).sum() / tt.sum()
    if (~tt).any():
        out['aop_spec_120'] = (~pp & ~tt).sum() / (~tt).sum()
    for name, lo, hi in (('low', -np.inf, thirds[0]), ('mid', thirds[0], thirds[1]), ('high', thirds[1], np.inf)):
        sel = (t >= lo) & (t < hi)
        if sel.any():
            out[f'aop_bias_{name}_third'] = d[sel].mean()
    return out


def run_metrics(df, keys, thirds, masks=True, landmarks=True):
    sub = df[pd.MultiIndex.from_frame(df[['release', 'image']]).isin(list(keys))] if keys is not None else df
    out = dict(n_images=len(sub))
    if not landmarks:
        sub = sub.drop(columns=[c for c in ('landmark_error_px', 'aop_true', 'aop_pred') if c in sub])
    if not masks:
        sub = sub.drop(columns=[c for c in ('dice', 'hd95_px') if c in sub])
    if 'dice' in sub and sub.dice.notna().any():
        out.update(n_masks=int(sub.dice.notna().sum()), dice=sub.dice.mean())
        if 'hd95_px' in sub and sub.hd95_px.notna().any():
            out.update(n_hd95=int(sub.hd95_px.notna().sum()), hd95_px=sub.hd95_px.mean())
    if 'landmark_error_px' in sub and sub.landmark_error_px.notna().any():
        out.update(n_landmarks=int(sub.landmark_error_px.notna().sum()), landmark_error_px=sub.landmark_error_px.mean())
    if 'aop_pred' in sub and 'aop_true' in sub:
        a = sub.dropna(subset=['aop_true', 'aop_pred'])
        if len(a):
            out.update(aop_stats(a.aop_true.to_numpy(float), a.aop_pred.to_numpy(float), thirds))
    return out


def bootstrap_ci(x, n=2000):
    x = np.asarray(x, float)
    rng = np.random.default_rng(RNG_SEED)
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def wilcoxon_p(d):
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return float('nan')
    d = np.asarray(d, float)
    d = d[d != 0]
    return float(wilcoxon(d).pvalue) if len(d) > 10 else float('nan')


def spearman(a, b):
    ra, rb = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else float('nan')


def seed_mean_per_image(frames, keys, col):
    """per-image value averaged over the seeds of one network and protocol, on the images every seed has"""
    cols = []
    for s, df in frames.items():
        sub = df[pd.MultiIndex.from_frame(df[['release', 'image']]).isin(list(keys))]
        if col not in sub:
            continue
        v = sub.set_index(['release', 'image'])[col].dropna()
        v = v[~v.index.duplicated()]
        if len(v):
            cols.append(v.rename(s))
    if not cols:
        return None
    return pd.concat(cols, axis=1, join='inner').mean(1)


# ------------------------------------------------------------------------------------------------ main
def fmt(v, nd):
    return '' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:.{nd}f}'


def pm(row, col, nd):
    m, s, n = row.get(f'{col}_mean'), row.get(f'{col}_sd'), row.get(f'{col}_nseeds')
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return '--'
    if n is None or n < 2 or s is None or np.isnan(s):
        return f'{m:.{nd}f}' + (' (1 seed)' if n == 1 else '')
    return f'{m:.{nd}f} ± {s:.{nd}f}'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--results', required=True, help='folder with the results_*.zip files of the Kaggle runs')
    ap.add_argument('--release', default=os.path.join(ROOT, 'release'))
    ap.add_argument('--out', default='protocol_comparison')
    ap.add_argument('--no-stored', action='store_true', help='use only runs scored on Kaggle')
    ap.add_argument('--strict', default=None, help='test_neighbours.csv of audit/leak_check.py: adds strict test sets')
    ap.add_argument('--strict-threshold', type=float, default=0.90)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    sets = common_sets(a.release, a.strict, a.strict_threshold)
    strict = 'excluded_strict' in sets
    sets_mask = SETS_MASK + (['masks_independent_strict', 'benchmark_test_strict'] if strict else [])
    sets_lmk = SETS_LMK + (['benchmark_test_strict'] if strict else [])
    found = read_results(a.results)
    if any(p == 'paper' and (n, sd) in {(n2, s2) for (p2, n2, s2) in found if p2 == 'paperscore'}
           for (p, n, sd) in found):
        raise SystemExit('a run of the paper split was both retrained and re-scored under the same seed')
    new = {('paper' if p == 'paperscore' else p, n, sd): v for (p, n, sd), v in found.items()}
    frames = {k: run_frame(v) for k, v in new.items()}
    stored = {} if a.no_stored else stored_paper_runs(a.release)
    checks = ['# Checks', '',
              'Seed 42 of the paper split (and DescentNet seeds 1 and 2) are the paper\'s own runs from release/runs/, '
              'trained by the same code and settings; the other paper-split seeds were retrained on Kaggle.', '']
    if strict:
        checks += [f'Strict sets from {a.strict} at r >= {a.strict_threshold:.2f}: {len(sets["excluded_strict"])} '
                   f'benchmark test images removed; masks_independent_strict {len(sets["masks_independent_strict"])}, '
                   f'benchmark_test_strict {len(sets["benchmark_test_strict"])} images.', '']

    # stored against re-scored paper runs
    rows = []
    for k, sdf in stored.items():
        if k in frames:
            m = frames[k].merge(sdf, on=['release', 'image'], suffixes=('', '_stored'))
            r = dict(run='__'.join(map(str, k)), images=len(m))
            for c in ('dice', 'landmark_error_px'):
                if c in m and f'{c}_stored' in m:
                    d = (m[c] - m[f'{c}_stored']).abs().dropna()
                    r[f'max_abs_diff_{c}'] = d.max() if len(d) else np.nan
            rows.append(r)
    if rows:
        checks += ['Paper runs scored again on Kaggle against the stored scores (same weights, same images; the '
                   'differences should be about zero):', '', md(pd.DataFrame(rows), 5), '']
    for k, sdf in stored.items():
        frames.setdefault(k, sdf)

    # thirds of the true AoP on each landmark set (the reference angles are the same for every run)
    thirds = {}
    for sname in sets_lmk:
        vals = pd.concat([df[pd.MultiIndex.from_frame(df[['release', 'image']]).isin(list(sets[sname]))]
                          .set_index(['release', 'image'])['aop_true'].dropna()
                          for df in frames.values() if 'aop_true' in df])
        vals = vals[~vals.index.duplicated()] if len(vals) else vals
        thirds[sname] = tuple(np.quantile(vals, [1 / 3, 2 / 3])) if len(vals) else (np.nan, np.nan)

    # per run
    per_run = []
    for (proto, name, seed), df in sorted(frames.items()):
        for sname in sorted(set(sets_mask + sets_lmk)):
            if ((sname.startswith('paper_test') and proto not in ('paper', 'papersmall'))
                    or (sname.startswith('benchmark_test') and proto != 'benchmark')):
                continue                      # each protocol's own test; the paper's runs trained on benchmark test images
            r = run_metrics(df, sets[sname], thirds.get(sname, (np.nan, np.nan)),
                            masks=not sname.startswith('landmarks'), landmarks='masks' not in sname)
            if len(r) > 1:
                per_run.append(dict(protocol=proto, model=name, network=model_name(name), seed=seed, test_set=sname,
                                    set_size=len(sets[sname]), source=df.source.iloc[0], **r))
    per_run = pd.DataFrame(per_run)
    per_run.to_csv(os.path.join(a.out, 'per_run.csv'), index=False, float_format='%.5f')

    # coverage: a run that lacks images of a set is not comparable on that set
    cov = []
    for _, r in per_run.iterrows():
        c = 'n_masks' if 'masks' in r.test_set else ('n_landmarks' if r.test_set.startswith('landmarks') else None)
        if c and c in r and not np.isnan(r[c]) and r[c] < r.set_size:
            cov.append(f'- {r.protocol} {r.model} s{r.seed}: {int(r[c])} of {r.set_size} images in {r.test_set}')
    checks += ['Runs that lack images of a common test set:', ''] + (cov or ['- none']) + ['']
    have = {(p, n, s) for (p, n, s) in frames}
    missing = [f'- benchmark {n} s{s}' for n in PLAN_BENCHMARK for s in (42, 1, 2) if ('benchmark', n, s) not in have]
    missing += [f'- paper {n} s{s}' for n in PLAN_PAPER for s in (42, 1, 2) if ('paper', n, s) not in have]
    if any(p == 'papersmall' for (p, n, s) in have):          # the same-size control, notebook F1
        missing += [f'- papersmall {n} s{s}' for n in PLAN_SMALL for s in (1, 2) if ('papersmall', n, s) not in have]
    checks += ['Runs of the plan without scores (paper seed 42 comes from release/runs/):', ''] + (missing or ['- none'])
    # is the stored seed-42 run of the paper split in line with the seeds retrained on Kaggle?
    cons = []
    for name in PLAN_PAPER + ['main']:
        for sname, col in (('masks_independent', 'dice'), ('landmarks_heldout', 'landmark_error_px')):
            g = per_run[(per_run.protocol == 'paper') & (per_run.model == name) & (per_run.test_set == sname)]
            if col not in g or g[col].isna().all():
                continue
            st = g[g.source == 'stored'][col].dropna()
            kg = g[g.source == 'kaggle'][col].dropna()
            if len(st) and len(kg):
                cons.append(dict(network=model_name(name), test_set=sname, metric=col,
                                 stored_seed42=float(st.iloc[0]) if len(st) == 1 else float(st.mean()),
                                 retrained_seeds=', '.join(f'{v:.4f}' for v in kg)))
    if cons:
        checks += ['', 'The stored paper-split runs against the retrained seeds of the same network:', '',
                   md(pd.DataFrame(cons), 4)]

    # over seeds
    metrics = [c for c in per_run.columns if c not in ('protocol', 'model', 'network', 'seed', 'test_set', 'set_size',
                                                      'source', 'n_images')]
    agg = []
    for (proto, name, sname), g in per_run.groupby(['protocol', 'model', 'test_set']):
        r = dict(protocol=proto, model=name, network=model_name(name), test_set=sname, seeds=','.join(map(str, sorted(g.seed))))
        for c in metrics:
            v = g[c].dropna()
            r[f'{c}_mean'] = v.mean() if len(v) else np.nan
            r[f'{c}_sd'] = v.std(ddof=1) if len(v) > 1 else np.nan
            r[f'{c}_nseeds'] = len(v)
        agg.append(r)
    agg = pd.DataFrame(agg)
    agg.to_csv(os.path.join(a.out, 'per_model.csv'), index=False, float_format='%.5f')

    # optimism: the protocol's own test set against the independent images, per run, then over seeds
    own = {'paper': {'masks': 'paper_test_masks', 'landmarks': 'paper_test_landmarks'},
           'papersmall': {'masks': 'paper_test_masks', 'landmarks': 'paper_test_landmarks'},
           'benchmark': {'masks': 'benchmark_test', 'landmarks': 'benchmark_test'}}
    indep = {'masks': 'masks_independent', 'landmarks': 'landmarks_heldout'}
    opt, partial = [], []
    ncol = {'masks': 'n_masks', 'landmarks': 'n_landmarks'}
    full = {k: per_run.groupby('test_set')[c].max() if c in per_run else pd.Series(dtype=float)
            for k, c in ncol.items()}                # the most images any run scored on each set
    for (proto, name, seed), g in per_run.groupby(['protocol', 'model', 'seed']):
        if proto not in own:
            continue
        by = g.set_index('test_set')
        for kind, cols in (('masks', ('dice', 'hd95_px')), ('landmarks', ('landmark_error_px',))):
            o, i = own[proto][kind], indep[kind]
            if o not in by.index or i not in by.index or ncol[kind] not in by:
                continue
            if any(not (by.at[t, ncol[kind]] >= 0.99 * full[kind].get(t, np.inf)) for t in (o, i)):
                partial.append(f'- {proto} {name} s{seed}: {kind} of {o} or {i} only partly scored, left out')
                continue                         # a run that scored only part of a set would bias the difference
            for c in cols:
                if c in by and pd.notna(by.at[o, c]) and pd.notna(by.at[i, c]):
                    opt.append(dict(protocol=proto, model=name, network=model_name(name), seed=seed, metric=c,
                                    own_test=o, own_value=by.at[o, c], independent_test=i, independent_value=by.at[i, c],
                                    own_minus_independent=by.at[o, c] - by.at[i, c]))
    opt = pd.DataFrame(opt)
    if len(opt):
        opt_m = (opt.groupby(['protocol', 'model', 'network', 'metric', 'own_test', 'independent_test'])
                 .agg(own_mean=('own_value', 'mean'), independent_mean=('independent_value', 'mean'),
                      own_minus_independent_mean=('own_minus_independent', 'mean'),
                      own_minus_independent_sd=('own_minus_independent', 'std'), seeds=('seed', 'count'))
                 .reset_index())
    else:
        opt_m = pd.DataFrame()
    pd.concat([opt.assign(level='run'), opt_m.assign(level='over seeds')], ignore_index=True).to_csv(
        os.path.join(a.out, 'optimism.csv'), index=False, float_format='%.5f')
    checks += ['', 'Runs left out of optimism.csv because they scored only part of a test set:', ''] + (partial or ['- none'])

    # training images and epochs of the Kaggle runs, from their logs
    info = []
    for (proto, name, seed), v in sorted(new.items()):
        li = log_info(v.get('log'))
        info.append(dict(protocol=proto, model=name, network=model_name(name), seed=seed, **li))
    info = pd.DataFrame(info)
    info.to_csv(os.path.join(a.out, 'run_info.csv'), index=False)

    # benchmark minus paper, paired per image
    deltas = []
    by_run = {}
    for (proto, name, seed), df in frames.items():
        by_run.setdefault((proto, name), {})[seed] = df
    for name in ORDER:
        if ('benchmark', name) not in by_run or ('paper', name) not in by_run:
            continue
        for sname, col in (('masks_independent', 'dice'), ('masks_independent', 'hd95_px'),
                           ('masks_independent_r095', 'dice'), ('landmarks_heldout', 'landmark_error_px'),
                           ('landmarks_never_seen', 'landmark_error_px'), ('landmarks_heldout', 'aop_abs_error'),
                           ('landmarks_never_seen', 'aop_abs_error')) + (
                (('masks_independent_strict', 'dice'), ('masks_independent_strict', 'hd95_px')) if strict else ()):
            vals = {}
            for proto in ('benchmark', 'paper'):
                fr = {}
                for s, df in by_run[(proto, name)].items():
                    df = df.copy()
                    if col == 'aop_abs_error':
                        if 'aop_pred' not in df or 'aop_true' not in df:
                            continue
                        df[col] = (df.aop_pred - df.aop_true).abs()
                    fr[s] = df
                vals[proto] = seed_mean_per_image(fr, sets[sname], col) if fr else None
            if vals['benchmark'] is None or vals['paper'] is None:
                continue
            j = pd.concat([vals['benchmark'].rename('b'), vals['paper'].rename('p')], axis=1, join='inner').dropna()
            if len(j) < 5:
                continue
            d = (j.b - j.p).to_numpy()
            lo, hi = bootstrap_ci(d)
            deltas.append(dict(model=name, network=model_name(name), test_set=sname, metric=col, images=len(j),
                               benchmark=j.b.mean(), paper=j.p.mean(), difference=d.mean(), ci_low=lo, ci_high=hi,
                               wilcoxon_p=wilcoxon_p(d),
                               seeds_benchmark=len(by_run[('benchmark', name)]), seeds_paper=len(by_run[('paper', name)])))
    deltas = pd.DataFrame(deltas)
    deltas.to_csv(os.path.join(a.out, 'protocol_delta.csv'), index=False, float_format='%.5f')

    # same-size control: the paper split cut to the benchmark's number of training images per release
    def per_image(proto, name, sname, col):
        fr = {}
        for s_, df in by_run.get((proto, name), {}).items():
            df = df.copy()
            if col == 'aop_abs_error':
                if 'aop_pred' not in df or 'aop_true' not in df:
                    continue
                df[col] = (df.aop_pred - df.aop_true).abs()
            if col in df:
                fr[s_] = df
        return seed_mean_per_image(fr, sets[sname], col) if fr else None

    size = []
    for name in ORDER:
        if ('papersmall', name) not in by_run:
            continue
        for sname, col in (('masks_independent', 'dice'), ('masks_independent', 'hd95_px'),
                           ('landmarks_heldout', 'landmark_error_px'), ('landmarks_never_seen', 'landmark_error_px'),
                           ('landmarks_heldout', 'aop_abs_error')) + (
                (('masks_independent_strict', 'dice'),) if strict else ()):
            v = {p_: per_image(p_, name, sname, col) for p_ in ('paper', 'papersmall', 'benchmark')}
            if v['papersmall'] is None or v['papersmall'].dropna().empty:
                continue
            row = dict(model=name, network=model_name(name), test_set=sname, metric=col)
            for p_ in ('paper', 'papersmall', 'benchmark'):
                row[f'{p_}_mean'] = v[p_].mean() if v[p_] is not None else np.nan
                row[f'{p_}_seeds'] = len(by_run.get((p_, name), {}))
            for tag, x, y in (('small_minus_paper', 'papersmall', 'paper'),
                              ('benchmark_minus_small', 'benchmark', 'papersmall')):
                if v[x] is None or v[y] is None:
                    continue
                j = pd.concat([v[x].rename('x'), v[y].rename('y')], axis=1, join='inner').dropna()
                if len(j) < 5:
                    continue
                d = (j.x - j.y).to_numpy()
                lo, hi = bootstrap_ci(d)
                row.update({f'{tag}': d.mean(), f'{tag}_ci_low': lo, f'{tag}_ci_high': hi,
                            f'{tag}_p': wilcoxon_p(d), 'images': len(j)})
            size.append(row)
    size = pd.DataFrame(size)
    if len(size):
        size.to_csv(os.path.join(a.out, 'size_control.csv'), index=False, float_format='%.5f')

    # rankings
    rk, rho = [], []
    comparisons = [('masks_independent', 'dice', 'benchmark', 'masks_independent', 'dice', 'paper'),
                   ('landmarks_heldout', 'landmark_error_px', 'benchmark', 'landmarks_heldout', 'landmark_error_px', 'paper'),
                   ('benchmark_test', 'dice', 'benchmark', 'paper_test_masks', 'dice', 'paper')]
    for s1, c1, p1, s2, c2, p2 in comparisons:
        x = agg[(agg.test_set == s1) & (agg.protocol == p1)].set_index('model').get(f'{c1}_mean')
        y = agg[(agg.test_set == s2) & (agg.protocol == p2)].set_index('model').get(f'{c2}_mean')
        if x is None or y is None:
            continue
        j = pd.concat([x.rename('x'), y.rename('y')], axis=1, join='inner').dropna()
        if len(j) < 2:
            continue
        asc = c1 in LOWER_BETTER
        for m in j.index:
            rk.append(dict(comparison=f'{p1} on {s1} vs {p2} on {s2}', metric=c1, model=m, network=model_name(m),
                           value_1=j.x[m], rank_1=int(j.x.rank(ascending=asc)[m]), value_2=j.y[m],
                           rank_2=int(j.y.rank(ascending=asc)[m])))
        rho.append(dict(comparison=f'{p1} on {s1} vs {p2} on {s2}', metric=c1, networks=len(j),
                        spearman=spearman(j.x, j.y)))
    pd.DataFrame(rk).to_csv(os.path.join(a.out, 'ranking.csv'), index=False, float_format='%.5f')
    rho = pd.DataFrame(rho)

    # zoom
    zrows = []
    for (proto, name, seed), r in sorted(new.items()):
        z = r.get('zoom')
        if z is None or not len(z):
            continue
        base = r['per_image'].copy()
        base['image'] = base.image.astype(str)
        z = z.copy()
        z['image'] = z.image.astype(str)
        for level, g in z.groupby('zoom'):
            m = g.merge(base, on=['release', 'image'], suffixes=('_zoom', ''))
            row = dict(protocol=proto, model=name, network=model_name(name), seed=seed, zoom=level)
            if 'dice_zoom' in m and m.dice_zoom.notna().any():
                mm = m.dropna(subset=['dice_zoom', 'dice'])
                row.update(n_masks=len(mm), dice=mm.dice.mean(), dice_zoom=mm.dice_zoom.mean(),
                           dice_change=(mm.dice_zoom - mm.dice).mean())
            if 'aop_error_zoom' in m:
                held = m[pd.MultiIndex.from_frame(m[['release', 'image']]).isin(list(sets['landmarks_heldout']))]
                held = held.dropna(subset=['aop_error_zoom', 'aop_error'])
                if len(held):
                    row.update(n_aop=len(held), aop_mae=held.aop_error.abs().mean(),
                               aop_mae_zoom=held.aop_error_zoom.abs().mean(),
                               aop_mae_change=(held.aop_error_zoom.abs() - held.aop_error.abs()).mean(),
                               aop_bias_zoom=held.aop_error_zoom.mean())
            zrows.append(row)
    zoom = pd.DataFrame(zrows)
    zoom.to_csv(os.path.join(a.out, 'zoom.csv'), index=False, float_format='%.5f')

    # A4 against A4 with scale augmentation (benchmark split)
    sa = []
    if ('benchmark', 'abl_A4') in by_run and ('benchmark', 'abl_A4_scale') in by_run:
        for level in (1.0, 0.8, 1.25):
            for col, sname in (('aop_abs_error', 'landmarks_heldout'), ('dice', 'benchmark_test')):
                vals = {}
                for name in ('abl_A4', 'abl_A4_scale'):
                    fr = {}
                    for s in by_run[('benchmark', name)]:
                        r = new.get(('benchmark', name, s))
                        if r is None:
                            continue
                        if level == 1.0:
                            df = run_frame(r)
                        else:
                            if r.get('zoom') is None:
                                continue
                            df = r['zoom'][r['zoom'].zoom == level].copy()
                            df['image'] = df.image.astype(str)
                        if col == 'aop_abs_error':
                            if 'aop_error' not in df:
                                continue
                            df = df.assign(aop_abs_error=df.aop_error.abs())
                        fr[s] = df
                    vals[name] = seed_mean_per_image(fr, sets[sname], col) if fr else None
                if vals['abl_A4'] is None or vals['abl_A4_scale'] is None:
                    continue
                j = pd.concat([vals['abl_A4'].rename('a'), vals['abl_A4_scale'].rename('s')], axis=1, join='inner').dropna()
                if len(j) < 5:
                    continue
                d = (j.s - j.a).to_numpy()
                lo, hi = bootstrap_ci(d)
                sa.append(dict(zoom=level, metric=col, test_set=sname, images=len(j), A4=j.a.mean(), A4_scale=j.s.mean(),
                               difference=d.mean(), ci_low=lo, ci_high=hi, wilcoxon_p=wilcoxon_p(d)))
    sa = pd.DataFrame(sa)
    sa.to_csv(os.path.join(a.out, 'scale_augmentation.csv'), index=False, float_format='%.5f')
    open(os.path.join(a.out, 'checks.md'), 'w').write('\n'.join(checks) + '\n')

    # report and LaTeX rows
    def table(sname_m, sname_l, protos=('paper', 'benchmark'), tex_protos=('paper', 'benchmark')):
        lines, tex = [], []
        for name in ORDER:
            cells, tcells, any_val = [model_name(name)], [model_name(name)], False
            for sname, col, nd in ((sname_m, 'dice', 3), (sname_m, 'hd95_px', 2), (sname_l, 'landmark_error_px', 2),
                                   (sname_l, 'aop_mae', 2)):
                for proto in protos:
                    g = agg[(agg.model == name) & (agg.protocol == proto) & (agg.test_set == sname)]
                    v = pm(g.iloc[0].to_dict(), col, nd) if len(g) else '--'
                    any_val |= v != '--'
                    cells.append(v)
                    if proto in tex_protos:
                        tcells.append(v.replace('±', r'$\pm$').replace(' (1 seed)', r'$^\dagger$'))
            if any_val:
                lines.append('| ' + ' | '.join(cells) + ' |')
                tex.append(' & '.join(tcells) + r' \\')
        label = {'paper': 'paper split', 'benchmark': 'benchmark'}
        heads = [f'{m} {label[p]}' for m in ('Dice', 'HD95 (px)', 'Landmark error (px)', 'AoP MAE (°)') for p in protos]
        head = '| Network | ' + ' | '.join(heads) + ' |\n|' + '---|' * (len(heads) + 1)
        return head + '\n' + '\n'.join(lines), '\n'.join(tex)

    md1, tex1 = table('masks_independent', 'landmarks_heldout')
    md2, tex2 = table('masks_independent_r095', 'landmarks_never_seen')
    rep = ['# Paper protocol against benchmark protocol', '',
           f'Runs read: {len(new)} scored on Kaggle, {sum(1 for k in stored if k not in new)} stored paper runs. '
           'Values are the mean ± SD over training seeds; "(1 seed)" marks a single run. Seed 42 of the paper split '
           'is the paper\'s own run.', '',
           f'## Masks on the {len(sets["masks_independent"])} independent images, landmarks and AoP on the '
           f'{len(sets["landmarks_heldout"])} held-out IUGC 2025 images', '', md1, '',
           f'## Stricter sets: {len(sets["masks_independent_r095"])} mask images (no match at r >= 0.95), '
           f'{len(sets["landmarks_never_seen"])} landmark images never used in training', '', md2, '']
    if len(deltas):
        d = deltas.copy()
        d['network'] = d.model.map(model_name)
        rep += ['## Benchmark minus paper protocol, paired per image (each image averaged over seeds)', '',
                md(d[['network', 'test_set', 'metric', 'images', 'paper', 'benchmark', 'difference', 'ci_low', 'ci_high',
                      'wilcoxon_p']], 4), '']
    if len(rho):
        rep += ['## Do the protocols rank the networks the same way?', '', md(rho, 3), '']
    if len(size):
        cols = [c for c in ('network', 'test_set', 'metric', 'images', 'paper_mean', 'papersmall_mean', 'benchmark_mean',
                            'small_minus_paper', 'small_minus_paper_ci_low', 'small_minus_paper_ci_high',
                            'benchmark_minus_small', 'benchmark_minus_small_ci_low', 'benchmark_minus_small_ci_high')
                if c in size]
        rep += ['## Same-size control: the paper split cut to the benchmark\'s number of training images',
                '(papersmall: the paper split with as many training images per release as the benchmark split, seeds '
                '1 and 2; each image averaged over seeds. If papersmall scores like paper, the smaller training set '
                'does not explain the benchmark\'s scores)', '', md(size[cols], 4), '']
    if len(opt_m):
        om = opt_m.copy()
        rep += ['## How far each protocol\'s own test set overstates the independent score',
                '(own test minus independent images; for Dice a positive value flatters, for HD95 and landmark error '
                'a negative value flatters)', '',
                md(om[['protocol', 'network', 'metric', 'own_test', 'own_mean', 'independent_mean',
                       'own_minus_independent_mean', 'own_minus_independent_sd', 'seeds']], 4), '']
    if len(info) and 'train_images' in info:
        agg_cols = dict(runs=('seed', 'count'), train_images=('train_images', 'max'),
                        epochs_min=('epochs_trained', 'min'), epochs_max=('epochs_trained', 'max'))
        if 'best_val' in info:
            agg_cols.update(val_metric=('val_metric', 'first'), best_val_mean=('best_val', 'mean'))
        ii = info.groupby(['protocol', 'network']).agg(**agg_cols).reset_index()
        rep += ['## Training images and epochs trained (Kaggle runs, from their logs)',
                '(the paper split\'s validation images include near-copies of training images, so its early stopping '
                'waits longer; report these next to every protocol difference)', '', md(ii, 3), '']
    if len(zoom):
        zz = zoom.groupby(['protocol', 'network', 'zoom'])[[c for c in ('dice_change', 'aop_mae_change', 'aop_bias_zoom')
                                                          if c in zoom]].agg(['mean', 'std'])
        rep += ['## Zoom test: change from the unzoomed images (mean and SD over seeds)', '',
                md(zz, 3, index=True), '']
    if len(sa):
        rep += ['## Scale augmentation: A4 + scale minus A4 (benchmark split, paired per image)', '',
                md(sa, 4), '']
    agg_l = agg[(agg.test_set == 'landmarks_heldout')]
    cols = [c for c in ('aop_mae_nseeds', 'aop_bias_mean', 'aop_bias_low_third_mean', 'aop_bias_mid_third_mean', 'aop_bias_high_third_mean',
                        'aop_slope_mean', 'aop_icc_a1_mean', 'aop_sens_120_mean') if c in agg_l]
    if cols and len(agg_l):
        t3 = thirds['landmarks_heldout']
        rep += [f'## AoP bias by thirds of the true angle on the held-out images (cuts at {t3[0]:.1f}° and {t3[1]:.1f}°)',
                '', md(agg_l[['protocol', 'network', 'seeds'] + cols], 2), '']
    if strict:
        st = []
        for name in ORDER:
            g = agg[(agg.protocol == 'benchmark') & (agg.model == name)].set_index('test_set')
            if 'benchmark_test' not in g.index or 'benchmark_test_strict' not in g.index:
                continue
            for c in ('dice', 'hd95_px', 'landmark_error_px', 'aop_mae'):
                f, s_ = g.at['benchmark_test', f'{c}_mean'] if f'{c}_mean' in g else np.nan, \
                    g.at['benchmark_test_strict', f'{c}_mean'] if f'{c}_mean' in g else np.nan
                if pd.notna(f) and pd.notna(s_):
                    st.append(dict(network=model_name(name), metric=c, full_test=f, strict_test=s_, strict_minus_full=s_ - f,
                                   seeds=g.at['benchmark_test', 'seeds']))
        nm = len(sets['masks_independent']) - len(sets['masks_independent_strict'])
        rep += [f'## Strict test sets: test images with a training or validation image at r >= {a.strict_threshold:.2f} '
                'removed',
                f'({len(sets["excluded_strict"])} of {len(sets["benchmark_test"])} benchmark test images removed, '
                f'{nm} of them from the {len(sets["masks_independent"])} independent mask images, which leaves '
                f'{len(sets["masks_independent_strict"])}; benchmark runs on the full and on the strict test set, '
                'mean over seeds; the benchmark-minus-paper and same-size rows on masks_independent_strict are in the '
                'tables above)', '', md(pd.DataFrame(st), 4) if st else '- no benchmark runs', '']
    rep += ['See checks.md before using these numbers.']
    open(os.path.join(a.out, 'REPORT.md'), 'w').write('\n'.join(rep) + '\n')
    open(os.path.join(a.out, 'tables.tex'), 'w').write(
        '% Network & Dice paper & Dice benchmark & HD95 paper & HD95 benchmark & landmark error paper & benchmark '
        '& AoP MAE paper & benchmark\n% masks_independent / landmarks_heldout\n' + tex1 +
        '\n% masks_independent_r095 / landmarks_never_seen\n' + tex2 + '\n')
    print(open(os.path.join(a.out, 'REPORT.md')).read())
    print(open(os.path.join(a.out, 'checks.md')).read())


if __name__ == '__main__':
    main()
