#!/usr/bin/env python
"""Rise in AoP and landmark error under zooms of 0.6 to 1.5, per network, from the Kaggle zoom notebooks ZA to ZE.

    python scripts/zoom_change.py --results /path/to/results_Z --out release/zoom_range

For every zoom level, on the held-out IUGC 2025 images whose AoP points stay inside the zoomed frame: the change of each
image from its unzoomed error, averaged over the three runs of a network, its mean over the images and a 95% bootstrap
interval (5,000 resamples of images). zoom_change.csv has one row per network and level, zoom_change_pairs.csv the paired
differences, zoom_change_runs.csv every run by itself.
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_protocols as cp

NETS = ['main', 'abl_A4', 'abl_A4_scale']


def boot(d, n=5000, seed=0):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1); return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--results', required=True); ap.add_argument('--out', default='zoom_range')
    ap.add_argument('--release', default=os.path.join(cp.ROOT if hasattr(cp, 'ROOT') else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'), 'release'))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    runs = {k: v for k, v in cp.read_results(a.results).items() if k[0] == 'zoom' and k[1] in NETS}
    held = cp.common_sets(a.release)['landmarks_heldout']; img = []
    for (_, n, s), r in sorted(runs.items()):
        b, z = r['per_image'].copy(), r['zoom'].copy()
        for x in (b, z): x['image'] = x.image.astype(str)
        b = b.drop_duplicates(['release', 'image'])[['release', 'image', 'aop_error', 'landmark_error_px']]
        j = z.drop_duplicates(['release', 'image', 'zoom']).merge(b, on=['release', 'image'], suffixes=('', '_0')).dropna(subset=['aop_error', 'aop_error_0'])
        j = j[[i in held for i in zip(j.release, j.image)]]
        img.append(pd.DataFrame({'network': n, 'seed': s, 'zoom': j.zoom.astype(float), 'image': j.image, 'aop_true': j.aop_true, 'aop0': j.aop_error_0.abs(), 'aop': j.aop_error.abs(), 'px0': j.landmark_error_px_0, 'px': j.landmark_error_px}))
    d = pd.concat(img); d['daop'], d['dpx'] = d.aop - d.aop0, d.px - d.px0
    g = d.groupby(['network', 'seed', 'zoom'])[['aop0', 'aop', 'daop', 'px0', 'px', 'dpx']].mean().reset_index(); g['network'] = g.network.map(cp.NAMES)
    g.to_csv(os.path.join(a.out, 'zoom_change_runs.csv'), index=False, float_format='%.5f')
    m = d.groupby(['network', 'zoom', 'image'])[['aop_true', 'aop0', 'aop', 'daop', 'px0', 'px', 'dpx']].mean().reset_index(); rows, pair = [], []
    for z, q in m.groupby('zoom'):
        P = {n: q[q.network == n].set_index('image') for n in NETS}
        for n in NETS:
            x = P[n]; ad, l, h = boot(x.daop); pd_, l1, h1 = boot(x.dpx)
            rows.append(dict(zoom=z, network=cp.NAMES[n], runs=d[(d.network == n) & (d.zoom == z)].seed.nunique(), images=len(x), mean_aop=x.aop_true.mean(), aop_before=x.aop0.mean(), aop_after=x.aop.mean(), daop=ad, lo=l, hi=h, px_before=x.px0.mean(), px_after=x.px.mean(), dpx=pd_, px_lo=l1, px_hi=h1))
        for u, v in (('main', 'abl_A4'), ('main', 'abl_A4_scale'), ('abl_A4_scale', 'abl_A4')):
            for c in ('daop', 'dpx'):
                e, l, h = boot((P[u][c] - P[v][c]).dropna()); pair.append(dict(zoom=z, difference=f'{cp.NAMES[u]} minus {cp.NAMES[v]}', unit='AoP' if c == 'daop' else 'px', images=len(P[u]), mean=e, lo=l, hi=h))
    r, p = pd.DataFrame(rows), pd.DataFrame(pair)
    r.to_csv(os.path.join(a.out, 'zoom_change.csv'), index=False, float_format='%.5f'); p.to_csv(os.path.join(a.out, 'zoom_change_pairs.csv'), index=False, float_format='%.5f')
    w = r.pivot(index='zoom', columns='network', values='daop'); w['removed vs A4 (%)'] = 100 * (1 - w['A4 + scale aug.'] / w['A4']); w['removed vs DescentNet (%)'] = 100 * (1 - w['A4 + scale aug.'] / w['DescentNet'])
    print(r.round(2).to_string(index=False)); print(p.round(2).to_string(index=False)); print(w.round(1).to_string()); print(g.pivot_table(index=['network', 'seed'], columns='zoom', values='daop').round(1).to_string())


if __name__ == '__main__': main()
