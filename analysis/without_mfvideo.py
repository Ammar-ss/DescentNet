#!/usr/bin/env python3
"""What the duplicates in MF-Video are worth to a network: training with and without MF-Video (Finding 1, Tables 7 and S35).

    python3 analysis/without_mfvideo.py                                  the stored runs of release/without_mfvideo
    python3 analysis/without_mfvideo.py --results results_M1.zip results_M2.zip --out every_run.csv      your own runs

DescentNet (ablation D3), A4 and the nnU-Net-style network were trained without MF-Video, three seeds each. Each run is compared
with the run of the same network and seed on the whole earlier split. The test images are the 582 in-split images of JNU-IFM with
masks, of which 364 have their duplicate in MF-Video and 218 have no duplicate in training. If the images with a duplicate were
only easier, the Dice would fall equally on both. Intervals are 95% bootstrap intervals over whole recordings (5,000 resamples).

Columns of the output: dice_with, dice_without, change, low and high for each group of images and run, larger_loss with its interval
for how much more Dice the first group loses than the second, and the landmark error on the 501 held-out images (px_with, px_without).
"""
import argparse
import csv
import glob
import io
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
NAMES = {'main': 'DescentNet', 'abl_A4': 'A4', 'seg_nnunet': 'nnU-Net-style'}
SEEDS = (42, 1, 2)
DUP, NONE = 'duplicate in MF-Video', 'no duplicate'


def read(paths, table, wanted):
    """{(network, seed): rows of eval/<protocol>__<network>__s<seed>/<table>} of the zips or folders in `paths`"""
    out = {}

    def keep(folder, handle):
        m = re.fullmatch(r'([a-z]+)__(.+)__s(\d+)', folder)
        if m and (m[1], m[2]) in wanted:
            out[wanted[m[1], m[2]], int(m[3])] = pd.read_csv(handle, dtype={'image': str}, low_memory=False)
    for p in paths:
        if os.path.isfile(p):
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    if n.endswith('/' + table) and '__MACOSX' not in n:
                        keep(n.split('/')[-2], io.BytesIO(z.read(n)))
        else:
            for f in glob.glob(os.path.join(p, '**', table), recursive=True):
                keep(os.path.basename(os.path.dirname(f)), f)
    return out


def dice(d):
    d = d[(d.release == 'JNU-IFM') & d.dice.notna()].drop_duplicates('image')
    return d.set_index('image').dice


def interval(values, videos):
    """95% interval of the mean over resampled videos"""
    parts = [np.flatnonzero(videos == v) for v in pd.unique(videos)]
    total, count = np.array([values[i].sum() for i in parts]), np.array([len(i) for i in parts])
    pick = np.random.default_rng(0).integers(0, len(parts), (5000, len(parts)))
    return np.percentile(total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])


def interval_of_difference(a, va, b, vb):
    """95% interval of mean(a) - mean(b), with the videos of both groups resampled together"""
    videos = sorted(set(va) | set(vb))
    sums = lambda x, v: np.array([[x[v == k].sum(), (v == k).sum()] for k in videos])
    pick = np.random.default_rng(0).integers(0, len(videos), (5000, len(videos)))
    p, q = sums(a, va)[pick].sum(1), sums(b, vb)[pick].sum(1)
    ok = (p[:, 1] > 0) & (q[:, 1] > 0)
    return np.percentile(p[ok, 0] / p[ok, 1] - q[ok, 0] / q[ok, 1], [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--release', default=os.path.join(ROOT, 'release'))
    ap.add_argument('--results', nargs='*', help='zips or folders of the runs without MF-Video (default: release/without_mfvideo)')
    ap.add_argument('--out')
    a = ap.parse_args()
    rel = a.release
    results = a.results or sorted(glob.glob(os.path.join(rel, 'without_mfvideo', '*.zip')))
    zips = sorted(glob.glob(os.path.join(rel, 'retraining', '*.zip')))

    # Dice per image, with and without MF-Video
    e = pd.read_csv(os.path.join(rel, 'runs', 'eval', 'per_image.csv'), low_memory=False)
    e = e[(e.dataset == 'JNU-IFM') & e.dice.notna()]
    one = lambda m: e[e.model == m].drop_duplicates('id').set_index('id').dice
    full = {('main', 42): one('main'), ('main', 1): one('main@1'), ('main', 2): one('main@2'), ('abl_A4', 42): one('abl_A4'),
            ('seg_nnunet', 42): one('seg_nnunet')}
    full.update({k: dice(v) for k, v in read(zips, 'per_image_paper_test.csv', {('paper', n): n for n in ('abl_A4', 'seg_nnunet')}).items()})
    new = {('paperwithoutmfvideo', n): n for n in NAMES} | {('paper', 'abl_D3'): 'main'}
    cut = {('main', 42): one('abl_D3')} | {k: dice(v) for k, v in read(results, 'per_image_paper_test.csv', new).items()}

    # landmark error on the 501 held-out images
    split = pd.read_csv(os.path.join(rel, 'split', 'benchmark_split.csv'), dtype=str)
    ids = split[split.subset == 'IUGC25-test'].image.str.rsplit('.', n=1).str[0]
    px = lambda d: d[(d.release == 'IUGC 2025') & d.landmark_error_px.notna()].drop_duplicates('image').set_index('image').landmark_error_px.reindex(ids).mean()
    t = pd.read_csv(os.path.join(rel, 'runs', 'eval_iugc_test', 'per_image.csv'), dtype={'id': str}, low_memory=False)
    stored = lambda m: float(t[(t.model == m) & t.id.isin(set(ids))].drop_duplicates('id').mre_mm.mean() * 2)      # one mm is two pixels
    px_full = {('main', 42): stored('main'), ('main', 1): stored('main@1'), ('main', 2): stored('main@2'), ('abl_A4', 42): stored('abl_A4')}
    px_full.update({k: px(v) for k, v in read(zips, 'per_image.csv', {('paper', 'abl_A4'): 'abl_A4'}).items()})
    px_cut = {('main', 42): stored('abl_D3')} | {k: px(v) for k, v in read(results, 'per_image.csv', new).items() if k[0] != 'seg_nnunet'}

    # the two groups of images
    w = pd.read_csv(os.path.join(rel, 'overlap', 'twins_exact.csv'))
    w = w[(w.set == 'in-split test') & (w.dataset == 'JNU-IFM') & (w.has_seg == 1)].drop_duplicates('id').set_index('id')
    video = pd.Series(w.index.str.rsplit('_', n=1).str[0], index=w.index)
    sets = {DUP: w.index[(w.best_corr >= 0.99) & (w.train_dataset == 'MF-Video')], NONE: w.index[w.best_corr < 0.99]}

    rows = []
    for name in NAMES:
        seeds = [s for s in SEEDS if (name, s) in cut and (name, s) in full]
        for label, use in [(str(s), [s]) for s in seeds] + ([('mean', seeds)] if len(seeds) > 1 else []):
            lost = {}
            for which, i in sets.items():
                with_, without = (np.mean([src[name, s].reindex(i).to_numpy() for s in use], axis=0) for src in (full, cut))
                if np.isnan(with_).any() or np.isnan(without).any():
                    sys.exit(f'{NAMES[name]}, run {label}: images without a score')
                v = video.reindex(i).to_numpy()
                lost[which] = (without - with_, v)
                sd = lambda src: np.std([src[name, s].reindex(i).mean() for s in use], ddof=1) if len(use) > 1 else np.nan
                lo, hi = interval(*lost[which])
                rows.append(dict(network=NAMES[name], seed=label, images=which, n=len(i), videos=len(set(v)), dice_with=with_.mean(), sd_with=sd(full),
                                 dice_without=without.mean(), sd_without=sd(cut), change=(without - with_).mean(), low=lo, high=hi))
            d, (lo, hi) = lost[DUP][0].mean() - lost[NONE][0].mean(), interval_of_difference(*lost[DUP], *lost[NONE])
            p = {k: np.mean([src[name, s] for s in use]) if all((name, s) in src for s in use) else np.nan for k, src in (('px_with', px_full), ('px_without', px_cut))}
            for r in rows[-2:]:
                r.update(larger_loss=-d, larger_low=-hi, larger_high=-lo, **p)
    t = pd.DataFrame(rows).round(6)
    print(t.round(4).to_string(index=False))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        t.to_csv(a.out, index=False, quoting=csv.QUOTE_MINIMAL)


if __name__ == '__main__':
    main()
