#!/usr/bin/env python3
"""Figure: the head point read from the network's own mask, on its largest held-out AoP errors.

Takes the six held-out images on which DescentNet's heatmap reading errs most, in order of error, so none is picked
by hand, and draws the truth, the heatmap reading and the outline reading (audit/tangent_from_mask.py).
IMAGES is an npz with the 256 x 256 test images as `x`, in the order of images.csv, or the folder with the images of
the official IUGC 2025 test set.

  python3 figures/make_outline_figure.py release/outline_reading IMAGES OUT_DIR
"""
import csv
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'audit'))
from tangent_from_mask import WORK, head_outline  # noqa: E402

HEAT, OUTL, MASK, TRUTH = '#E8213B', '#2FD3E6', '#FFD23F', '#FFFFFF'
READING, N, FULL = 'far-side', 6, 6.875


def main(folder, images, out):
    S = list(csv.DictReader(open(os.path.join(folder, 'images.csv'))))
    where = {s['id']: i for i, s in enumerate(S) if s['set'] == 'held-out'}
    R = [r for r in csv.DictReader(open(os.path.join(folder, 'per_image.csv'))) if r['model'] == 'main' and r['set'] == 'held-out']
    R.sort(key=lambda r: -abs(float(r['heatmap_aop_err'])))
    z = np.load(os.path.join(folder, 'main.npz'))
    X = np.load(images)['x'] if images.endswith('.npz') else None

    def picture(i):
        if X is not None:
            return X[where[i]]
        from PIL import Image
        return np.array(Image.open(os.path.join(images, i + '.jpg')).convert('L').resize((WORK, WORK), Image.BILINEAR))

    plt.rcParams.update({'font.family': ['Liberation Sans', 'DejaVu Sans'], 'font.size': 7, 'pdf.fonttype': 42, 'savefig.dpi': 400})
    gap, top = 0.045, 0.36
    w = (FULL - gap * (N - 1)) / N
    fig = plt.figure(figsize=(FULL, w + top))
    for k, r in enumerate(R[:N]):
        ax = fig.add_axes([k * (w + gap) / FULL, 0, w / FULL, w / (w + top)])
        s, p = S[where[r['id']]], lambda a: np.array([float(r[a + '_x']), float(r[a + '_y'])])
        g = {a: np.array([float(s[a + '_x']), float(s[a + '_y'])]) for a in ('PS1', 'PS2', 'FH2')}
        ax.imshow(picture(r['id']), cmap='gray', vmin=0, vmax=255, interpolation='bilinear')
        o = head_outline(np.unpackbits(z['mask'][where[r['id']]]).reshape(WORK, WORK).astype(bool), p('PS1'), p('PS2'))
        ax.plot(o[:, 0], o[:, 1], '.', ms=0.7, color=MASK, mec='none')
        L = lambda c: (zip(*[tuple(q) for q in c]))
        ax.plot(*L([g['PS1'], g['PS2'], g['FH2']]), '--', color=TRUTH, lw=0.9)
        ax.plot(*L([p('PS1'), p('PS2'), p(READING)]), '-', color=OUTL, lw=1.1)
        ax.plot(*L([p('PS2'), p('heatmap')]), '-', color=HEAT, lw=1.1)
        ax.plot(*g['FH2'], 'o', ms=4.2, mfc='none', mec=TRUTH, mew=0.9)
        ax.plot(*p(READING), '+', ms=5.5, color=OUTL, mew=1.2)
        ax.plot(*p('heatmap'), '+', ms=5.5, color=HEAT, mew=1.2)
        for y, c, v in ((205, HEAT, 'heatmap'), (238, OUTL, READING)):
            e = float(r[v + '_aop_err'])
            ax.text(8, y, f"{'heatmap' if v == 'heatmap' else 'outline'} {'−' if e < 0 else '+'}{abs(e):.1f}°", color=c, fontsize=7,
                    va='center', bbox=dict(boxstyle='square,pad=0.12', fc='black', ec='none', alpha=0.72))
        ax.set_title(f"true AoP {float(r['aop_true']):.1f}°", fontsize=7, pad=2.5)
        ax.set_xlim(-0.5, WORK - 0.5), ax.set_ylim(WORK - 0.5, -0.5), ax.axis('off')
    h = [Line2D([], [], color='0.35', ls='--', lw=0.9, marker='o', mfc='none', ms=4), Line2D([], [], color=HEAT, lw=1.3, marker='+', ms=5.5, mew=1.2),
         Line2D([], [], color=OUTL, lw=1.3, marker='+', ms=5.5, mew=1.2), Line2D([], [], color='#D9A400', lw=1.3, ls=':')]
    fig.legend(h, ['ground truth', 'head point from the heatmap', 'head point from the outline of the mask', 'outline of the predicted head'],
               ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.02), frameon=False, fontsize=7, handlelength=2.2, columnspacing=1.8)
    os.makedirs(out, exist_ok=True)
    for e in ('pdf', 'png'):
        fig.savefig(os.path.join(out, 'fig_outline.' + e))
    print([(r['id'], r['aop_true'], r['heatmap_aop_err'], r[READING + '_aop_err']) for r in R[:N]])


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
