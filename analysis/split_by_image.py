#!/usr/bin/env python3
"""Numbers of the test "split by image against patients kept apart" (Finding 1), from release/random_split.

    python analysis/split_by_image.py

Tables 10 and S36 of the paper. analysis/paper_tables.py uses the same functions to compare them with the print.
Differences are split by image minus patients kept apart. Intervals are 95% bootstrap intervals (5,000 resamples of whole groups,
where a group holds all images linked by a near-copy or a JNU-IFM patient, the same groups in all three draws)."""
import csv
import glob
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'release', 'random_split')
DRAWS, NETS = (1, 2, 3), (('A4', 'A4'), ('nnunet', 'nnU-Net-style'))
SCORES = ('dice_both', 'dice_symphysis', 'dice_head', 'hd95_both', 'hd95_symphysis', 'hd95_head')


def read(p):
    with open(p, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


R = {}


def load(folder=D):
    """read the scores per image of all runs below folder/runs"""
    R.clear()
    for p in glob.glob(os.path.join(folder, 'runs', '*', 'per_image.csv')):
        for r in read(p):
            R.setdefault((r['net'], int(r['draw']), r['side']), {})[r['image']] = r
    return R


def labelled_twice(folder=D):
    """the images that carry masks of PSFHS and of JNU-IFM"""
    q = [r for r in read(os.path.join(folder, 'mask_agreement.csv')) if r['release'] == 'PSFHS']
    return {r['image'] for r in q} | {r['jnu_ifm_image'] for r in q}


def part(net, score, draws=DRAWS, keep=lambda r: True):
    """[(image split, apart, group)] of every test image, one array per draw"""
    out = []
    for d in draws:
        a, b = R[net, d, 'random'], R[net, d, 'grouped']
        assert set(a) == set(b)
        q = [(float(a[i][score]), float(b[i][score]), int(a[i]['group'])) for i in a if keep(a[i])]
        out.append(np.array(q, float).reshape(-1, 3))
    return out


def interval(parts, n=5000, seed=0):
    """of the mean over draws of the mean difference"""
    groups = np.unique(np.concatenate([p[:, 2] for p in parts]))
    at = {g: k for k, g in enumerate(groups)}
    S, N = np.zeros((len(parts), len(groups))), np.zeros((len(parts), len(groups)))
    for k, p in enumerate(parts):
        ix = np.array([at[g] for g in p[:, 2]])
        np.add.at(S[k], ix, p[:, 0] - p[:, 1])
        np.add.at(N[k], ix, 1)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), n).astype(float)
    return np.percentile(((w @ S.T) / np.maximum(w @ N.T, 1)).mean(1), [2.5, 97.5])


def line(name, parts, f='{:.4f}'):
    a, b = np.array([p[:, 0].mean() for p in parts]), np.array([p[:, 1].mean() for p in parts])
    lo, hi = interval(parts)
    sd = lambda x: x.std(ddof=1) if len(x) > 1 else float('nan')
    print(f'{name:42s} n={sum(len(p) for p in parts):5d}  ' + '  '.join(f.format(v) for v in (a.mean(), sd(a), b.mean(), sd(b))) + '  diff ' + '  '.join(f.format(v) for v in ((a - b).mean(), sd(a - b), lo, hi))
          + '  higher in %.1f%%' % (100 * np.mean(np.concatenate([p[:, 0] > p[:, 1] for p in parts]))))


if __name__ == '__main__':
    load()
    print('columns: by image, SD over draws, apart, SD over draws, difference, its SD, 95% interval')
    for net, label in NETS:
        print('\n' + label)
        for s in SCORES:
            line(s, part(net, s))
            for d in DRAWS:
                line(f'   draw {d}', part(net, s, (d,)))
        dup, near, pat = (lambda r, k=k: r[k] == '1' for k in ('duplicate_in_random', 'near_copy_in_random', 'group_in_random'))
        for rel in ('JNU-IFM', 'PSFHS'):
            line(rel, part(net, 'dice_both', keep=lambda r: r['release'] == rel))
            line(rel + ', duplicate', part(net, 'dice_both', keep=lambda r: r['release'] == rel and dup(r)))
            line(rel + ', near-copy only', part(net, 'dice_both', keep=lambda r: r['release'] == rel and near(r) and not dup(r)))
            line(rel + ', same group only', part(net, 'dice_both', keep=lambda r: r['release'] == rel and pat(r) and not near(r))) if rel == 'JNU-IFM' else None
            line(rel + ', no near-copy', part(net, 'dice_both', keep=lambda r: r['release'] == rel and not near(r)))
            if rel == 'PSFHS':
                line(rel + ', no link', part(net, 'dice_both', keep=lambda r: r['release'] == rel and not pat(r)))
    print('\nA4 minus nnU-Net-style, mean per draw')
    for side in ('random', 'grouped'):
        print(side, [round(float(np.mean([float(R['A4', d, side][i]['dice_both']) - float(R['nnunet', d, side][i]['dice_both']) for i in R['A4', d, side]])), 4) for d in DRAWS])
    M = read(os.path.join(D, 'mask_agreement.csv'))
    for rel in ('PSFHS', 'MF-Video'):
        q = [r for r in M if r['release'] == rel]
        print(f'masks of {rel} and JNU-IFM, {len(q)} pairs:', {k: round(float(np.mean([float(r[k]) for r in q])), 4) for k in ('dice_both', 'dice_symphysis', 'dice_head')})
    shared = labelled_twice()
    for net, label in NETS:
        line(label + ', images that both releases label', part(net, 'dice_both', keep=lambda r: r['image'] in shared))
    print('different images among them', len({i for d in DRAWS for i in R['A4', d, 'random'] if i in shared}))
    print('splits:', [dict(r) for r in read(os.path.join(D, 'split_facts.csv'))])
