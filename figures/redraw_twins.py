"""Recompose the step 7 twin figure with clearer labels.
Input: the ten image panels extracted with `pdfimages -png fig_qual_twins.pdf tw` (column-major: top, bottom).
Usage: python3 -I redraw_twins.py <panel_dir> <out_base>
"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

src, out = sys.argv[1], sys.argv[2]
have = {f.name for f in font_manager.fontManager.ttflist}
font = next((f for f in ('Liberation Sans', 'Helvetica', 'Arial', 'DejaVu Sans') if f in have), 'DejaVu Sans')
plt.rcParams.update({'font.family': font, 'font.size': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42})
DN, MID, INK = '#C8102E', '#5B6670', '#1E1E1E'
W = 7.16                                    # IEEE two-column text width (in)

cols = [  # (r, test image release, closest training image release)
    (0.9904, 'JNU-IFM', 'MF-Video, train folder'),
    (0.9937, 'PSFHS', 'JNU-IFM'),
    (0.9917, 'MF-Video, val. folder', 'PSFHS'),
    (1.0000, 'IUGC 2025, labelled', 'MF-Video, test folder'),
    (0.9641, 'JNU-IFM', 'MF-Video, train folder'),
]
nc = len(cols)
left, gap = 0.30, 0.05
cell = (W - left - 0.04 - gap * (nc - 1)) / nc
top_pad, mid_pad, bot_pad = 0.24, 0.30, 0.20
H = top_pad + 2 * cell + mid_pad + bot_pad
fig = plt.figure(figsize=(W, H))
for c, (r, tname, bname) in enumerate(cols):
    for row, name in enumerate((tname, bname)):
        im = np.asarray(Image.open(os.path.join(src, f'tw-{2 * c + row:03d}.png')).convert('L'))
        x0 = left + c * (cell + gap)
        y0 = H - top_pad - (row + 1) * cell - row * mid_pad
        ax = fig.add_axes([x0 / W, y0 / H, cell / W, cell / H])
        ax.imshow(im, cmap='gray', vmin=0, vmax=255, interpolation='lanczos')
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.text(0.5, -0.035, name, transform=ax.transAxes, ha='center', va='top', fontsize=6.8, color=INK)
        if row == 0:
            kind = 'twin' if r >= 0.99 else 'near-copy'
            ax.set_title(f'{kind}, $r$ = {r:.3f}', fontsize=7.2, fontweight='bold',
                         color=DN if r >= 0.99 else MID, pad=3)
for row, lab in enumerate(('test image', 'closest training\nimage')):
    yc = H - top_pad - (row + 0.5) * cell - row * mid_pad
    fig.text(0.10 / W, yc / H, lab, rotation=90, ha='center', va='center', fontsize=7, fontweight='bold',
             linespacing=1.0)
fig.savefig(out + '.pdf')
fig.savefig(out + '.png', dpi=300)
print('saved', out, f'{W:.2f} x {H:.2f} in')
