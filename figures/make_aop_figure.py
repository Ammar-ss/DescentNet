"""Draw Fig. 1 of the paper (fig_aop_geometry_col.pdf): what the angle of progression is.

(a) a held-out IUGC 2025 image (4_286, the typical image of the landmark figure) with its true landmarks,
(b) the same points as a drawing, (c) the same points with the two symphysis ends swapped.
The image is the unmarked panel image stored inside fig_qual_landmarks.pdf (audit/step7.py), read out with pdfimages (poppler).
The points are the true landmarks of that image on the 256 x 256 grid (PS1_true, PS2_true and FH2_true in
aop_per_image.csv). Both angles are computed from the points, not typed in. The head outline is a circle that
touches the line from PS2 at FH2, with a radius that follows the skull echo in the image.

Usage: python3 -I figures/make_aop_figure.py FIG_QUAL_LANDMARKS.pdf OUTDIR
"""
import os
import subprocess
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch

LANDMARKS, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
_fonts = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ('Helvetica', 'Arial', 'Liberation Sans', 'DejaVu Sans') if f in _fonts), 'DejaVu Sans')
plt.rcParams.update({'font.family': FONT, 'font.size': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'text.color': '#111111'})

# true landmarks of image 4_286 on the 256 x 256 grid (y grows downwards) and the crop shown in the paper
PS1, PS2, FH2 = np.array([51.0, 60.0]), np.array([126.0, 32.5]), np.array([175.5, 115.5])
X0, Y0, SIDE = 21.871, 0.0, 179.629
HEAD_R = 62.0
INK, GREY, AXIS, RED = '#1f1f1f', '#9a9a9a', '#2f5fb3', '#c0392b'


def angle(at, a, b):
    u, v = a - at, b - at
    return np.degrees(np.arccos(u @ v / (np.linalg.norm(u) * np.linalg.norm(v))))


def arc(ax, at, a, b, r, colour, lw=1.0):
    t = sorted(np.degrees(np.arctan2((p - at)[1], (p - at)[0])) for p in (a, b))
    if t[1] - t[0] > 180:
        t = [t[1], t[0] + 360]
    ax.add_patch(Arc(at, 2 * r, 2 * r, theta1=t[0], theta2=t[1], color=colour, lw=lw, zorder=5))
    m = np.radians(sum(t) / 2)
    return np.array([np.cos(m), np.sin(m)])


def frame(ax, letter, title):
    ax.set_xlim(X0, X0 + SIDE)
    ax.set_ylim(Y0 + SIDE, Y0)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.5)
        s.set_color('#b5b5b5')
    ax.text(0.0, 1.03, letter, transform=ax.transAxes, fontsize=7, fontweight='bold', ha='left', va='bottom')
    ax.text(0.17, 1.03, title, transform=ax.transAxes, fontsize=7, ha='left', va='bottom')


def drawing(ax):
    d = (FH2 - PS2) / np.linalg.norm(FH2 - PS2)
    n = np.array([-d[1], d[0]])                       # points from the tangent line into the head
    c = FH2 + HEAD_R * n
    ax.add_patch(Circle(c, HEAD_R, fc='#efefef', ec=GREY, lw=0.8, zorder=1))
    ax.text(c[0] - 4, c[1] + 6, 'fetal head', ha='center', va='center', fontsize=6.5, color='#555555')
    mid, ax_len = (PS1 + PS2) / 2, np.linalg.norm(PS2 - PS1)
    rot = np.degrees(np.arctan2(*(PS2 - PS1)[::-1]))
    ax.add_patch(Ellipse(mid, ax_len + 4, 23, angle=rot, fc='#e2e2e2', ec=GREY, lw=0.8, zorder=1))
    ax.plot(*zip(PS1, PS2), color=AXIS, lw=1.2, zorder=3)


fig = plt.figure(figsize=(3.5, 1.36))
W, GAP = 1.112, 0.076
axs = [fig.add_axes([i * (W + GAP) / 3.5 + 0.002, 0.012, W / 3.5, W / 1.36]) for i in range(3)]

# (a) the image
with tempfile.TemporaryDirectory() as t:
    subprocess.run(['pdfimages', '-png', '-f', '1', '-l', '1', LANDMARKS,
                    os.path.join(t, 'x')], check=True)
    im = plt.imread(os.path.join(t, 'x-000.png'))
ax = axs[0]
ax.imshow(im if im.ndim == 2 else im[..., :3], cmap='gray', extent=(X0, X0 + SIDE, Y0 + SIDE, Y0),
          interpolation='lanczos')
frame(ax, '(a)', 'Ultrasound image')
WHITE = '#ffffff'
ax.plot(*zip(PS1, PS2), color='#7fb2ff', lw=1.1, zorder=3)
ax.plot(*zip(PS2, FH2), color='#ff8f80', lw=1.1, ls=(0, (3, 1.6)), zorder=3)
arc(ax, PS2, PS1, FH2, 17, WHITE)
for p in (PS1, PS2, FH2):
    ax.plot(*p, 'o', ms=3.0, mfc=WHITE, mec='black', mew=0.4, zorder=6)
ax.text(28, 76, 'pubic\nsymphysis', fontsize=6, color=WHITE, ha='left', va='top', linespacing=0.95)
ax.text(104, 135, 'fetal head', fontsize=6, color=WHITE, ha='center', va='center')

# (b) the angle
ax = axs[1]
drawing(ax)
frame(ax, '(b)', 'The angle (AoP)')
ax.plot(*zip(PS2, FH2), color=RED, lw=1.1, ls=(0, (3, 1.6)), zorder=3)
m = arc(ax, PS2, PS1, FH2, 15, INK)
true = angle(PS2, PS1, FH2)
ax.text(*(PS2 + 28 * m + [3, 1]), f'{true:.0f}\u00b0', fontsize=7, fontweight='bold', ha='center', va='center', zorder=7)

# (c) the ends swapped
ax = axs[2]
drawing(ax)
frame(ax, '(c)', 'Ends swapped')
ax.plot(*zip(PS1, FH2), color=RED, lw=1.1, ls=(0, (3, 1.6)), zorder=3)
arc(ax, PS1, PS2, FH2, 24, RED)
swapped = angle(PS1, PS2, FH2)
ax.text(80, 87, f'{swapped:.0f}\u00b0', fontsize=7, fontweight='bold', color=RED, ha='center', va='center', zorder=7)

for ax, (l1, l2) in ((axs[1], ('PS1', 'PS2')), (axs[2], ('PS2', 'PS1'))):
    for p in (PS1, PS2, FH2):
        ax.plot(*p, 'o', ms=3.0, color=INK, zorder=6)
    ax.text(PS1[0] - 4, PS1[1] + 15, l1, fontsize=6.5, fontweight='bold', ha='center', va='center')
    ax.text(PS2[0] + 6, PS2[1] - 14, l2, fontsize=6.5, fontweight='bold', ha='center', va='center')
    ax.text(FH2[0] + 12, FH2[1] - 14, 'FH2', fontsize=6.5, fontweight='bold', ha='center', va='center')

fig.savefig(os.path.join(OUT, 'fig_aop_geometry_col.pdf'), dpi=600)
fig.savefig(os.path.join(OUT, 'fig_aop_geometry_col.png'), dpi=400)
print(f'AoP at the lower end {true:.1f} deg, with the ends swapped {swapped:.1f} deg')
