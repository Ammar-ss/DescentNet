#!/usr/bin/env python3
"""Figure of the finding on squeezed images.

    python3 make_shape_figure.py SHAPE_DIR PAIR_DIR OUT

SHAPE_DIR  release/shape (image_shape.csv from audit/image_shape.py, squeeze_runs.csv from audit/squeeze_test.py)
PAIR_DIR   one frame in two releases, 00_jnu.png and 00_mfv.png, with 00.json (landmarks of the MF-Video label and the fitted arcs).
           The images belong to the two releases and are not in the repository.
OUT        folder for fig_shape.pdf
"""
import json
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Arc  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402
from PIL import Image  # noqa: E402

S, PAIR, OUT = sys.argv[1:4]
FULL = 7.16
_have = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(f for f in ('Helvetica', 'Arial', 'Liberation Sans', 'DejaVu Sans') if f in _have)
plt.rcParams.update({'font.family': FONT, 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
                     'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.major.size': 2.4, 'ytick.major.size': 2.4, 'xtick.minor.size': 1.3, 'ytick.minor.size': 1.3, 'xtick.direction': 'in', 'ytick.direction': 'in',
                     'xtick.top': True, 'ytick.right': True, 'axes.labelpad': 2.5, 'xtick.major.pad': 2.5, 'ytick.major.pad': 2.5, 'pdf.fonttype': 42, 'mathtext.default': 'regular', 'axes.unicode_minus': True})
K, MID, RED, BLUE, GREEN = '#000000', '#8A8A8A', '#C8102E', '#2A78D6', '#0F7A55'
CY, RD, YE = '#4FA3FF', '#FF5A5A', '#FFD400'

fig = plt.figure(figsize=(FULL, 2.12))
H = 1.60 / 2.12
y0 = 0.135
wa, wb = 1.60 * 1295 / 1026 / FULL, 1.60 / FULL
ax = fig.add_axes([0.0035, y0, wa, H])
bx = fig.add_axes([0.0035 + wa + 0.0075, y0, wb, H])
j = json.load(open(os.path.join(PAIR, '00.json')))
P = np.array(j['points']).reshape(3, 2)


def angle(p):
    a, b = p[0] - p[1], p[2] - p[1]
    return np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))


def panel(a, png, fit, base, kx, ky):
    im = np.asarray(Image.open(os.path.join(PAIR, png)).convert('L'))
    h, w = im.shape
    a.imshow(im, cmap='gray', vmin=0, vmax=255, extent=(0, w, h, 0), interpolation='lanczos', aspect='auto')
    x = np.linspace(0, base[0], 500)
    for R in (fit['R1'], fit['R2']):
        y = fit['yc'] + np.sqrt(np.clip(R * R - fit['s'] ** 2 * (x - fit['xc']) ** 2, 0, None))
        a.plot(x * w / base[0], y * h / base[1], color=YE, lw=0.9)
    q = P * [w / 512, h / 512]
    a.plot(*q[:2].T, color=CY, lw=1.3, solid_capstyle='round')
    a.plot(*q[1:].T, color=RD, lw=1.3, solid_capstyle='round')
    t = [np.degrees(np.arctan2(*(v - q[1])[::-1])) for v in (q[2], q[0])]
    r = 0.13 * h
    a.add_patch(Arc(q[1], 2 * r, 2 * r, theta1=t[0], theta2=t[1] % 360, color='white', lw=0.9))
    a.set_xlim(0, w)
    a.set_ylim(h, 0)
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    v = angle(q)
    a.text(0.035, 0.62, f'AoP {v:.0f}\N{DEGREE SIGN}', transform=a.transAxes, color='white', fontsize=7.5, fontweight='bold', va='center', ha='left')
    a.text(0.035, 0.53, f'factor {fit["s"]:.2f}', transform=a.transAxes, color=YE, fontsize=6.8, va='center', ha='left')
    return v


va = panel(ax, '00_jnu.png', j['jnu_fit'], (648, 513), 1, 1)
vb = panel(bx, '00_mfv.png', j['mfv_fit'], (512, 512), 1, 1)


def tag(a, s):
    a.annotate(s, (0, 1), xycoords='axes fraction', xytext=(0, 3.5), textcoords='offset points', ha='left', va='baseline', fontsize=7)


tag(ax, '(a) JNU-IFM, 1295 \N{MULTIPLICATION SIGN} 1026')
tag(bx, '(b) Same frame in MF-Video, 512 \N{MULTIPLICATION SIGN} 512')

# (c) measured factor per release subset
d = pd.read_csv(os.path.join(S, 'image_shape.csv'))
d = d[d.clean == 1]
rows = [('JNU-IFM', ['JNU-IFM']), ('PSFHS', ['PSFHS']), ('MF-Video', ['MF-Video train', 'MF-Video val', 'MF-Video test']),
        ('IUGC 2025 lab.', ['Training/Labeled cases batch 2', 'Training/Labeled cases batch 3']), ('IUGC 2025 val.', ['Validation batch 2', 'Validation batch 4']),
        ('IUGC 2025 test', ['Testing batch 1', 'Testing batch 4'])]
x0 = 0.0035 + wa + 0.0075 + wb
cx = fig.add_axes([x0 + 0.110, y0 + 0.045, 0.137, H - 0.045])
rng = np.random.default_rng(0)
cx.axvline(1, color=K, lw=0.5, zorder=1)
for i, (lab, sets) in enumerate(rows):
    v = d[d.set.isin(sets)].width_factor.to_numpy()
    cx.scatter(np.clip(v, 0.93, 1.47), i + rng.uniform(-0.26, 0.26, len(v)), s=2.2, color='#6F7F95', lw=0, alpha=0.55, zorder=2, rasterized=False)
    for q in ([sets] if lab != 'IUGC 2025 val.' else [[s] for s in sets]):
        m = d[d.set.isin(q)].width_factor.median()
        cx.plot([m, m], [i - 0.38, i + 0.38], color=RED, lw=1.4, zorder=4)
        print(lab, q, len(d[d.set.isin(q)]), round(m, 3))
cx.set_ylim(len(rows) - 0.5, -0.5)
cx.set_xlim(0.92, 1.48)
cx.set_yticks(range(len(rows)))
cx.set_yticklabels([r[0] for r in rows])
cx.tick_params(axis='y', length=0)
cx.set_xticks([1.0, 1.2, 1.4])
cx.xaxis.set_minor_locator(MultipleLocator(0.1))
cx.set_xlabel('Width factor that makes\nthe sector round', linespacing=0.98)
tag(cx, '(c) Measured shape')

# (d) error against the shape of the test image
e = pd.read_csv(os.path.join(S, 'squeeze_runs.csv'))
dx = fig.add_axes([x0 + 0.110 + 0.137 + 0.050, y0 + 0.045, 1 - 0.006 - (x0 + 0.110 + 0.137 + 0.050), H - 0.045])
dx.axvspan(0.775, 0.81, color='#E4E4E4', lw=0, zorder=0)
for n, c, mk, seed in (('HRNet-style', MID, 'v', 1), ('PHD-Net-style', GREEN, 'D', 1)):
    q = e[(e.split == 'earlier') & (e.network == n) & (e.seed == seed) & (e.height_scale == 1)].sort_values('width_scale')
    dx.plot(q.width_scale, q.landmark_error_px, color=c, lw=0.9, ls=(0, (3, 1.6)), marker=mk, ms=2.8, mfc='white', mew=0.7, zorder=3)
    print('earlier', n, q.landmark_error_px.round(2).tolist())
for n, c, mk in (('HRNet-style', MID, 'v'), ('PHD-Net-style', GREEN, 'D'), ('A4', BLUE, 's')):
    q = e[(e.split == 'de-duplicated') & (e.network == n) & (e.seed == 42)]
    u = q[q.height_scale < 1]
    q = q[q.height_scale == 1].sort_values('width_scale')
    dx.plot(q.width_scale, q.landmark_error_px, color=c, lw=1.1, marker=mk, ms=3, zorder=5)
    print('new', n, q.landmark_error_px.round(2).tolist(), 'both axes', u.landmark_error_px.round(2).tolist())
dx.set_xlim(0.67, 1.475)
dx.set_ylim(6, 13)
dx.set_xticks([0.7, 0.8, 0.9, 1.0, 1.1])
dx.yaxis.set_major_locator(MultipleLocator(2))
dx.yaxis.set_minor_locator(MultipleLocator(1))
dx.set_xlabel('Width of the test image\n(1 = as released)', linespacing=0.98)
dx.set_ylabel('Held-out error (px)')
dx.text(0.792, 12.72, 'shape in\ntraining', fontsize=5.9, ha='center', va='top', linespacing=1.0)
for y, t, c in ((12.14, 'HRNet-style', '#5A5A5A'), (9.54, 'PHD-Net-style', GREEN), (8.36, 'A4', BLUE)):
    dx.text(1.15, y, t, fontsize=5.8, ha='left', va='center', color=c)
tag(dx, '(d) Error against shape')
fig.savefig(os.path.join(OUT, 'fig_shape.pdf'), dpi=300)
fig.savefig(os.path.join(OUT, 'fig_shape.png'), dpi=220)
print('AoP', round(va, 2), round(vb, 2))
