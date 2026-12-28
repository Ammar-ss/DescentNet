#!/usr/bin/env python
"""Compare the runs trained in the true shape with the same network trained on squeezed frames (Finding 3).

    python scripts/shape_table.py --eval eval --out .
    python scripts/shape_table.py --eval release/shape/true_shape/*.zip --out release/shape/true_shape

--eval is one or more folders (or results_*.zip files) with the output of scripts/shape_eval.py. The runs on squeezed frames
come from release/shape/squeeze_points.csv.gz and release/retraining. Prints the tables and writes them to --out:
  shape_runs.csv     every run under every test condition
  shape_means.csv    mean and SD over the seeds, and the difference to the runs on squeezed frames, averaged over the seeds
                     that both have, with its 95% bootstrap interval over the test images (5,000 resamples). For Dice on the
                     156 common mask images the bootstrap resamples whole recordings
"""
import argparse
import csv
import glob
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')]
POINTS = ['PS1_x', 'PS1_y', 'PS2_x', 'PS2_y', 'FH2_x', 'FH2_y']
NAMES = {'abl_A4': 'A4', 'abl_A4_scale': 'A4 + scale augmentation', 'main': 'DescentNet', 'lmk_phdnet': 'PHD-Net-style',
         'lmk_hrnet_w32': 'HRNet-style', 'joint_dtnet': 'DTNet-style'}


def interval(d, groups=None, n=5000):
    """mean of d with its 95% bootstrap interval over images, or over whole groups"""
    d, rng = np.asarray(d, float), np.random.default_rng(0)
    if groups is None:
        m = np.concatenate([d[rng.integers(0, len(d), (500, len(d)))].mean(1) for _ in range(n // 500)])
    else:
        g = np.asarray(groups)
        ix = [np.nonzero(g == k)[0] for k in pd.unique(g)]
        s, c = np.array([d[i].sum() for i in ix]), np.array([len(i) for i in ix])
        p = rng.integers(0, len(ix), (n, len(ix)))
        m = s[p].sum(1) / c[p].sum(1)
    return float(d.mean()), *(float(v) for v in np.percentile(m, [2.5, 97.5]))


def read_runs(places):
    """{(shape, name, seed): {'per_image': ..., 'widths': ...}} from folders and zips"""
    runs = {}

    def add(folder, name, read):
        p = os.path.basename(folder.rstrip('/')).split('__')
        if len(p) == 3 and p[0] in ('benchmarkcrop', 'benchmarkpad') and p[2][:1] == 's':
            runs.setdefault((p[0][9:], p[1], int(p[2][1:])), {})[name[:-4]] = pd.read_csv(read(), dtype={'image': str})

    for place in places:
        if place.lower().endswith('.zip'):
            z = zipfile.ZipFile(place)
            for f in z.namelist():
                if os.path.basename(f) in ('per_image.csv', 'widths.csv'):
                    add(os.path.dirname(f), os.path.basename(f), lambda f=f: io.BytesIO(z.read(f)))
        else:
            for f in glob.glob(os.path.join(place, '**', '*.csv'), recursive=True):
                if os.path.basename(f) in ('per_image.csv', 'widths.csv') and os.path.exists(os.path.join(os.path.dirname(f), 'DONE')):
                    add(os.path.dirname(f), os.path.basename(f), lambda f=f: f)
    return runs


def squeezed_runs(rel):
    """points of the runs on squeezed frames of the de-duplicated split: {(name, seed, test image): frame by image}"""
    p = pd.read_csv(os.path.join(rel, 'shape', 'squeeze_points.csv.gz'), dtype={'image': str})
    p = p[p.split == 'de-duplicated']
    back = {v: k for k, v in NAMES.items()}
    back['A4 + scale aug.'] = 'abl_A4_scale'
    return {(back.get(n, n), int(s), t): g.set_index('image')[POINTS] for (n, s, t), g in p.groupby(['network', 'seed', 'test_image'])}


def truth(rel):
    d = pd.read_csv(os.path.join(rel, 'shape', 'labels_shape.csv'), dtype={'image': str})
    return d[d.release == 'IUGC 2025 Testing'].set_index('image')[POINTS] / 2                # 512 to 256 pixels


def per_image(points, true):
    """landmark error and absolute AoP error of every held-out image"""
    from protocol_eval import aop
    p, t = (x.loc[true.index].to_numpy(float).reshape(-1, 3, 2) for x in (points, true))
    return dict(landmark_error_px=np.linalg.norm(p - t, axis=-1).mean(1),
                aop_error_deg=abs(aop(p[:, 0], p[:, 1], p[:, 2]) - aop(t[:, 0], t[:, 1], t[:, 2])))


def common_masks(rel):
    """the 156 mask images that both splits test on, with their recording group"""
    import compare_protocols as cp
    keys = cp.common_sets(rel, os.path.join(rel, 'split', 'test_closest_train.csv'))['masks_independent']
    b = pd.read_csv(os.path.join(rel, 'split', 'benchmark_split.csv'))
    b['id'] = b.image.map(cp.stem)
    group = b.drop_duplicates(['release', 'id']).set_index(['release', 'id']).recording_group
    old = {k: cp.run_frame(v) for k, v in cp.read_results(os.path.join(rel, 'retraining')).items() if k[0] == 'benchmark'}
    return sorted(keys), group, old                # a fixed order, since the last digit of the bootstrap interval depends on it


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--eval', nargs='+', required=True)
    ap.add_argument('--release', default=os.path.join(ROOT, 'release'), help='folder with the results of the other runs')
    ap.add_argument('--out', default='.')
    a = ap.parse_args()
    from shape_eval import scores
    runs, old, true = read_runs(sorted(a.eval)), squeezed_runs(a.release), truth(a.release)
    if not runs:
        sys.exit('no finished run of scripts/shape_eval.py found in ' + ' '.join(a.eval))
    batch = np.array([i[0] for i in true.index])
    T = true.to_numpy(float).reshape(-1, 3, 2)
    rows = []

    def add(trained, name, seed, cond, sx, sy, pts):
        rows.append(dict(network=NAMES.get(name, name), trained_on=trained, seed=seed, test_image=cond, width_scale=sx, height_scale=sy,
                         **scores(pts.loc[true.index].to_numpy(float).reshape(-1, 3, 2), T, batch)))

    points = {}
    for (shape, name, seed), r in sorted(runs.items()):
        for (cond, sx, sy), g in r['widths'].groupby(['test_image', 'width_scale', 'height_scale'], sort=False):
            g = g.set_index('image')[POINTS]
            add('true shape, ' + shape, name, seed, cond, sx, sy, g)
            if cond in ('as released', 'squeezed', 'full size'):
                points[shape, name, seed, cond] = g
    names = {k[1] for k in runs}
    for (name, seed, cond), g in sorted(old.items()):
        if name in names and cond in ('as released', 'squeezed'):
            add('squeezed frames', name, seed, cond, 1026 / 1295 if cond == 'squeezed' else 1.0, 1.0, g)
    R = pd.DataFrame(rows)
    means = []
    measures = ['landmark_error_px', 'aop_error_deg', 'bias_widest_third', 'sensitivity_120', 'specificity_120']
    for (name, trained, cond), g in R[R.test_image != 'width only'].groupby(['network', 'trained_on', 'test_image'], sort=False):
        m = dict(network=name, trained_on=trained, test_image=cond, runs=len(g))
        for c in measures:
            m[c], m[c + '_sd'] = g[c].mean(), g[c].std(ddof=1) if len(g) > 1 else np.nan
        means.append(m)
    M = pd.DataFrame(means)
    diff = []
    for shape, name in sorted({k[:2] for k in runs}):
        seeds = [s for s in (42, 1, 2) if (shape, name, s) in runs and (name, s, 'as released') in old]
        if not seeds:
            continue
        for label, cond in (('squeezed training, true test image', 'as released'), ('squeezed training, squeezed test image', 'squeezed')):
            for c in ('landmark_error_px', 'aop_error_deg'):
                d = np.mean([per_image(points[shape, name, s, 'as released'], true)[c] - per_image(old[name, s, cond], true)[c] for s in seeds], 0)
                mean, lo, hi = interval(d)
                diff.append(dict(network=NAMES.get(name, name), trained_on='true shape, ' + shape, against=label, measure=c,
                                 seeds=len(seeds), images=len(d), difference=mean, low=lo, high=hi))
    keys, group, before = common_masks(a.release)
    for (shape, name) in sorted({k[:2] for k in runs}):
        if shape != 'pad' or name.startswith('lmk_'):              # a cropped frame does not show the whole mask
            continue
        d, new, seeds = [], [], []
        for s in (42, 1, 2):
            if (shape, name, s) not in runs or ('benchmark', name, s) not in before:
                continue
            u = runs[shape, name, s]['per_image'].drop_duplicates(['release', 'image']).set_index(['release', 'image']).dice.reindex(keys)
            v = before['benchmark', name, s].drop_duplicates(['release', 'image']).set_index(['release', 'image']).dice.reindex(keys)
            d.append(u - v)
            new.append(u.mean())
            seeds.append(s)
        if d:
            d = pd.concat(d, axis=1).mean(axis=1).dropna()
            mean, lo, hi = interval(d, group.reindex(d.index).to_numpy())
            diff.append(dict(network=NAMES.get(name, name), trained_on='true shape, ' + shape, against='squeezed training',
                             measure='dice, common mask images', seeds=len(seeds), images=len(d), difference=mean, low=lo, high=hi,
                             new_mean=np.mean(new), new_sd=np.std(new, ddof=1) if len(new) > 1 else np.nan))
    D = pd.DataFrame(diff)
    os.makedirs(a.out, exist_ok=True)
    R.to_csv(os.path.join(a.out, 'shape_runs.csv'), index=False, float_format='%.4f')
    M.to_csv(os.path.join(a.out, 'shape_means.csv'), index=False, float_format='%.4f')
    D.to_csv(os.path.join(a.out, 'shape_differences.csv'), index=False, float_format='%.4f')
    show = lambda d: print(d.to_string(index=False, float_format=lambda v: f'{v:.3f}'), flush=True)
    print('\nEvery run on the 501 official test images of IUGC 2025')
    show(R[['network', 'trained_on', 'seed', 'test_image', 'width_scale', 'height_scale', 'landmark_error_px', 'aop_error_deg', 'bias_widest_third', 'sensitivity_120']])
    print('\nMean and SD over the seeds')
    show(M[['network', 'trained_on', 'test_image', 'runs', 'landmark_error_px', 'landmark_error_px_sd', 'aop_error_deg', 'aop_error_deg_sd', 'bias_widest_third', 'sensitivity_120']])
    if len(D):
        print('\nTraining in the true shape minus training on squeezed frames, with the 95% interval')
        show(D)


if __name__ == '__main__':
    main()
