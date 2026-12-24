#!/usr/bin/env python
"""The out-of-range zoom test: DescentNet, A4 and A4 with scale augmentation (all trained on the de-duplicated split)
scored on test images zoomed about the centre by 0.6 to 1.5, from the results of the Kaggle zoom notebooks ZA to ZE.

    python scripts/zoom_range.py --results /path/to/results_Z*.zip --out zoom_range
    python scripts/zoom_range.py --results zips/ --reference retraining_zips/ --out zoom_range

The scale augmentation of A4 draws zooms between 0.8 and 1.25, so 0.8 and 1.25 lie inside its training range and 0.6,
0.7, 1.35 and 1.5 outside it. For every run and zoom level:

  AoP     on the 501 held-out IUGC 2025 images whose three AoP points stay inside the zoomed frame: the AoP error at the
          zoom (points mapped back to the original frame), and its change from the same images unzoomed
  Dice    on the test images with masks of the de-duplicated split (the zoomed truth against the zoomed prediction),
          and its change from the same images unzoomed

Writes to --out:
  zoom_per_run.csv   one row per run and zoom level
  zoom_summary.csv   mean and SD over the seeds of each network
  zoom_paired.csv    A4 + scale aug. against A4 and against DescentNet at each level, each image averaged over seeds,
                     with 95% bootstrap intervals (AoP: images resampled; Dice: recordings resampled)
  reference.csv      with --reference: the unzoomed scores of each run against its first scoring (should be ~0)
  ZOOM_RANGE.md      the tables in plain text
"""
import argparse
import importlib.util
import os

import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
NETS = ['main', 'abl_A4', 'abl_A4_scale']
TRAIN_RANGE = (0.8, 1.25)


def load_cp():
    spec = importlib.util.spec_from_file_location('compare_protocols', os.path.join(ROOT, 'scripts', 'compare_protocols.py'))
    cp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp)
    return cp


def inside(level):
    return TRAIN_RANGE[0] <= level <= TRAIN_RANGE[1]


def boot(d, groups=None, n=5000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    if groups is None:
        m = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    else:
        g = np.asarray(groups)
        u = pd.unique(g)
        idx = {k: np.nonzero(g == k)[0] for k in u}
        m = np.array([d[np.concatenate([idx[u[k]] for k in rng.integers(0, len(u), len(u))])].mean() for _ in range(n)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def per_run_rows(runs, held):
    """one row per run and level, plus the per-image values used for the paired comparisons"""
    rows, img = [], []
    for (proto, name, seed), r in sorted(runs.items()):
        base, z = r['per_image'].copy(), r.get('zoom')
        if z is None or not len(z):
            continue
        base['image'], z = base.image.astype(str), z.copy()
        z['image'] = z.image.astype(str)
        b = base.set_index(['release', 'image'])
        b = b[~b.index.duplicated()]
        for level, zz in z.groupby('zoom'):
            zz = zz.set_index(['release', 'image'])
            zz = zz[~zz.index.duplicated()]
            row = dict(network=NAMES.get(name, name), model=name, seed=seed, zoom=float(level),
                       inside_training_range=inside(float(level)))
            if 'aop_error' in zz:
                k = [i for i in zz.index[zz.aop_error.notna()]
                     if i in held and i in b.index and 'aop_error' in b and pd.notna(b.at[i, 'aop_error'])]
                if k:
                    ez, e0 = zz.loc[k, 'aop_error'].abs(), b.loc[k, 'aop_error'].abs()
                    row.update(n_aop=len(k), aop_mae_unzoomed=e0.mean(), aop_mae_zoom=ez.mean(),
                               aop_mae_change=(ez - e0).mean(), aop_bias_zoom=zz.loc[k, 'aop_error'].mean())
                    img += [dict(model=name, seed=seed, zoom=float(level), release=i[0], image=i[1], kind='aop',
                                 value=float(v)) for i, v in ez.items()]
            if 'dice' in zz and 'dice' in b:
                k = [i for i in zz.index[zz.dice.notna()] if i in b.index and pd.notna(b.at[i, 'dice'])]
                if k:
                    dz, d0 = zz.loc[k, 'dice'], b.loc[k, 'dice']
                    row.update(n_dice=len(k), dice_unzoomed=d0.mean(), dice_zoom=dz.mean(), dice_change=(dz - d0).mean())
                    img += [dict(model=name, seed=seed, zoom=float(level), release=i[0], image=i[1], kind='dice',
                                 value=float(v)) for i, v in dz.items()]
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(img)


def summary(per_run):
    cols = [c for c in ('aop_mae_zoom', 'aop_mae_change', 'aop_bias_zoom', 'dice_zoom', 'dice_change') if c in per_run]
    out = []
    for (net, level), g in per_run.groupby(['network', 'zoom']):
        r = dict(network=net, zoom=level, inside_training_range=inside(level), seeds=len(g),
                 n_aop=int(g.n_aop.max()) if 'n_aop' in g and g.n_aop.notna().any() else 0,
                 n_dice=int(g.n_dice.max()) if 'n_dice' in g and g.n_dice.notna().any() else 0)
        for c in cols:
            v = g[c].dropna()
            r[f'{c}_mean'] = v.mean() if len(v) else np.nan
            r[f'{c}_sd'] = v.std(ddof=1) if len(v) > 1 else np.nan
        out.append(r)
    return pd.DataFrame(out)


def paired(img, groups):
    """seed-averaged per image, then one network minus another on the images both have"""
    out = []
    if img.empty:
        return pd.DataFrame(out)
    m = img.groupby(['kind', 'zoom', 'model', 'release', 'image']).value.mean().reset_index()
    for (kind, level), g in m.groupby(['kind', 'zoom']):
        p = g.pivot_table(index=['release', 'image'], columns='model', values='value')
        for a, b in (('abl_A4_scale', 'abl_A4'), ('abl_A4_scale', 'main'), ('main', 'abl_A4')):
            if a not in p or b not in p:
                continue
            j = p[[a, b]].dropna()
            if len(j) < 5:
                continue
            d = (j[a] - j[b]).to_numpy()
            gr = None
            if kind == 'dice' and groups is not None:
                gr = [groups.get(i, f'{i[0]}:{i[1]}') for i in j.index]
            lo, hi = boot(d, gr)
            out.append(dict(metric='aop_abs_error' if kind == 'aop' else 'dice', zoom=level,
                            inside_training_range=inside(level), comparison=f'{NAMES[a]} minus {NAMES[b]}',
                            images=len(j), first=j[a].mean(), second=j[b].mean(), difference=d.mean(), ci_low=lo,
                            ci_high=hi, resampled='recordings' if gr is not None else 'images'))
    return pd.DataFrame(out)


def reference_check(runs, ref):
    out = []
    for (proto, name, seed), r in sorted(runs.items()):
        k = ('benchmark', name, seed)
        if k not in ref:
            out.append(dict(run=f'{name} s{seed}', found=False))
            continue
        a, b = r['per_image'].copy(), ref[k]['per_image'].copy()
        for x in (a, b):
            x['image'] = x.image.astype(str)
        j = a.merge(b, on=['release', 'image'], suffixes=('', '_ref'))
        row = dict(run=f'{name} s{seed}', found=True, images=len(j))
        for c in ('dice', 'landmark_error_px', 'aop_error'):
            if c in j and f'{c}_ref' in j:
                d = (j[c] - j[f'{c}_ref']).abs().dropna()
                row[f'max_abs_diff_{c}'] = d.max() if len(d) else np.nan
        out.append(row)
    return pd.DataFrame(out)


def md(df, nd=3):
    if df is None or not len(df):
        return '- none'
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return '' if np.isnan(v) else f'{v:.{nd}f}'
        return str(v)
    lines = ['| ' + ' | '.join(map(str, df.columns)) + ' |', '|' + '---|' * len(df.columns)]
    lines += ['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in df.itertuples(index=False)]
    return '\n'.join(lines)


NAMES = {}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--results', required=True, help='folder with the results_Z*.zip files (or their unpacked folders)')
    ap.add_argument('--reference', default=None, help='folder with the retraining results, to check the checkpoints')
    ap.add_argument('--release', default=os.path.join(ROOT, 'release'))
    ap.add_argument('--out', default='zoom_range')
    a = ap.parse_args(argv)
    cp = load_cp()
    NAMES.update(cp.NAMES)
    os.makedirs(a.out, exist_ok=True)
    found = cp.read_results(a.results)
    runs = {k: v for k, v in found.items() if k[0] == 'zoom' and k[1] in NETS}
    if not runs:
        raise SystemExit(f'no zoom runs of {NETS} found in {a.results}')
    held = cp.common_sets(a.release)['landmarks_heldout']
    b = pd.read_csv(os.path.join(a.release, 'split', 'benchmark_split.csv'))
    groups = (dict(zip(zip(b.release, b.image.map(cp.stem)), b.recording_group)) if 'recording_group' in b else None)

    per_run, img = per_run_rows(runs, held)
    per_run.to_csv(os.path.join(a.out, 'zoom_per_run.csv'), index=False, float_format='%.5f')
    summ = summary(per_run)
    summ.to_csv(os.path.join(a.out, 'zoom_summary.csv'), index=False, float_format='%.5f')
    pr = paired(img, groups)
    pr.to_csv(os.path.join(a.out, 'zoom_paired.csv'), index=False, float_format='%.5f')
    ref = None
    if a.reference:
        ref = reference_check(runs, {k: v for k, v in cp.read_results(a.reference).items() if k[0] == 'benchmark'})
        ref.to_csv(os.path.join(a.out, 'reference.csv'), index=False, float_format='%.6f')

    have = sorted((NAMES[n], s) for (_, n, s) in runs)
    missing = [f'{NAMES[n]} s{s}' for n in NETS for s in (42, 1, 2) if (NAMES[n], s) not in have]
    show = summ.copy()
    for c in ('aop_mae_zoom', 'aop_mae_change', 'dice_change'):
        if f'{c}_mean' in show:
            show[c] = [('' if np.isnan(m) else f'{m:.3f}' + ('' if np.isnan(s) else f' ± {s:.3f}'))
                       for m, s in zip(show[f'{c}_mean'], show[f'{c}_sd'])]
    show['zoom'] = show.zoom.map(lambda v: f'{v:g}')
    prs = pr.copy()
    if len(prs):
        prs['zoom'] = prs.zoom.map(lambda v: f'{v:g}')
    keep = [c for c in ('network', 'zoom', 'inside_training_range', 'seeds', 'n_aop', 'aop_mae_zoom', 'aop_mae_change',
                        'n_dice', 'dice_change') if c in show]
    rep = ['# Out-of-range zoom test', '',
           f'Runs read: {len(runs)} ({", ".join(f"{n} s{s}" for n, s in have)}). '
           + (f'Missing: {", ".join(missing)}.' if missing else 'All nine runs are present.'), '',
           f'Training range of the scale augmentation: {TRAIN_RANGE[0]} to {TRAIN_RANGE[1]}. Mean ± SD over seeds. AoP '
           'on the held-out IUGC 2025 images whose AoP points stay inside the zoomed frame; change is from the same '
           'images unzoomed (degrees, lower is better). Dice change on the test images with masks.', '',
           md(show[keep]), '',
           '## Paired comparisons (each image averaged over seeds; 95% bootstrap intervals)', '',
           md(prs, 4) if len(prs) else '- none']
    if ref is not None:
        rep += ['', '## Checkpoint check: unzoomed scores against the first scoring of each run', '',
                '(differences near zero show that the zoom notebook scored the same checkpoint)', '', md(ref, 6)]
    open(os.path.join(a.out, 'ZOOM_RANGE.md'), 'w').write('\n'.join(rep) + '\n')
    print('\n'.join(rep))


if __name__ == '__main__':
    main()
