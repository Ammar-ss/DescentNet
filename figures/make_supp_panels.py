"""Lay out the three supplementary ultrasound figures at the text width of the paper.

The ultrasound images and the drawn landmarks and outlines are those of the evaluation runs, cropped from their
renders. Only the arrangement and the lettering are new.

Usage: python3 -I figures/make_supp_panels.py STEP10_DIR TWIN_PNG OUT_DIR
  STEP10_DIR  D_gallery_{landmarks,masks}.{png,pdf} from audit/step10.py (part D)
  TWIN_PNG    examples.png of the overlap search over all releases (audit/dataset_overlap_audit.py)
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from matplotlib import font_manager
from matplotlib.lines import Line2D
from PIL import Image

S10, TWIN, OUT = sys.argv[1:4]
have = {f.name for f in font_manager.fontManager.ttflist}
font = next(f for f in ('Helvetica', 'Arial', 'Liberation Sans', 'DejaVu Sans') if f in have)
plt.rcParams.update({'font.family': font, 'font.size': 7, 'pdf.fonttype': 42, 'savefig.dpi': 600})
RED, BLUE, K, MID = '#C8102E', '#1F5FA8', '#1E1E1E', '#5B6670'
W = 7.16  # text width, in


def panel(fig, H, im, x, y, s):
    """One square panel with its top-left corner at (x, y) inches from the top left of the figure."""
    ax = fig.add_axes([x / W, 1 - (y + s) / H, s / W, s / H])
    ax.imshow(im, interpolation='none', aspect='auto')
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return ax


def gallery(kind):
    """The PNG render has three times the pixels of the PDF render but its labels are burned in, so the small box under
    each old label is filled from the PDF copy of the same panel, and the values are written under the image."""
    png = np.array(Image.open(os.path.join(S10, f'D_gallery_{kind}.png')).convert('RGB'))
    doc = pymupdf.open(os.path.join(S10, f'D_gallery_{kind}.pdf'))
    page = doc[0]
    k = png.shape[1] / page.rect.width
    found = {}
    for i in page.get_images():
        for r in page.get_image_rects(i[0]):
            if r.width > 60:
                found[tuple(round(v, 1) for v in r)] = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.Pixmap(doc, i[0]))
    rects = sorted(found, key=lambda r: (round(r[1] / 20), r[0]))
    assert len(rects) == 12, len(rects)
    words = [(pymupdf.Rect(l['bbox']), ''.join(q['text'] for q in l['spans'])) for bl in page.get_text('dict')['blocks']
             for l in bl.get('lines', [])]
    nc, gap, top, lab = 6, 0.045, 0.19, 0.27
    s = (W - gap * (nc - 1)) / nc
    H = top + 2 * (s + lab)
    fig = plt.figure(figsize=(W, H))
    for n, r in enumerate(rects):
        c, row = n % nc, n // nc
        R = pymupdf.Rect(r)
        inside = [(q, t) for q, t in words if R.contains(q)]
        above = [t for q, t in words if 0 < R.y0 - q.y1 + 4 < 9 and R.x0 - 25 < (q.x0 + q.x1) / 2 < R.x1 + 25
                 and abs((q.x0 + q.x1) / 2 - (R.x0 + R.x1) / 2) < 5]
        assert len(inside) == 2 and len(above) == 1, (inside, above)
        v = [t.split()[-1].replace('-', '\N{MINUS SIGN}') for _, t in sorted(inside, key=lambda q: q[0].y0)]
        name = above[0].strip()
        if kind == 'masks':  # the file names of JNU-IFM state the time of the examination, so a letter replaces them
            name = f"({'abcdefghijkl'[n]}) {name.split()[0]}"
        x0, y0, x1, y1 = (int(round(q * k)) for q in r)
        pm = found[r]
        low = Image.frombytes('RGB', (pm.width, pm.height), pm.samples).resize((x1 - x0, y1 - y0), Image.LANCZOS)
        im = png[y0:y1, x0:x1].copy()
        bx = pymupdf.Rect(inside[0][0]) | inside[1][0]
        u0, v0 = (max(0, int((bx.x0 - R.x0 - 3) * k)), int((bx.y0 - R.y0 - 3) * k))
        u1, v1 = (int((bx.x1 - R.x0 + 3) * k), int((bx.y1 - R.y0 + 3) * k))
        im[v0:v1, u0:u1] = np.asarray(low)[v0:v1, u0:u1]
        im = im[4:-4, 4:-4]  # the frame line of the old axes
        x, y = c * (s + gap), top + row * (s + lab)
        panel(fig, H, im, x, y, s)
        xc = (x + s / 2) / W
        fig.text(xc, 1 - (y + s + 0.03) / H, name, ha='center', va='top', fontsize=5.35 if len(name) > 20 else 6.3, color=K)
        for q, (t, col, ha, xx) in enumerate(((f'DescentNet {v[0]}', RED, 'right', xc + 0.115 / W), (f'A4 {v[1]}', BLUE, 'left', xc + 0.195 / W))):
            fig.text(xx, 1 - (y + s + 0.13) / H, t, ha=ha, va='top', fontsize=6.1, color=col)
    if kind == 'landmarks':
        hs = [Line2D([], [], color='#444444', ls='--', lw=1, marker='o', mfc='none', ms=4.5, label='ground truth (white)'),
              Line2D([], [], color=RED, lw=1.2, marker='x', ms=4.5, label='DescentNet'),
              Line2D([], [], color=BLUE, lw=1.2, marker='x', ms=4.5, label='A4')]
    else:
        hs = [Line2D([], [], color='#444444', lw=1.2, label='ground truth (white)'),
              Line2D([], [], color=RED, lw=1.2, label='DescentNet'), Line2D([], [], color=BLUE, lw=1.2, label='A4')]
    fig.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.5, 1.012), ncol=3, frameon=False, fontsize=6.6, handlelength=2.4,
               columnspacing=2.2, borderaxespad=0.1)
    fig.savefig(os.path.join(OUT, f'figS_gallery_{kind}.pdf'))
    plt.close(fig)
    print(kind, 'panels', len(rects), 'pixels per panel', im.shape[:2])


def twins():
    png = np.asarray(Image.open(TWIN).convert('RGB'))
    px, py = (8, 216, 448, 656), (38, 284, 530, 776)
    pairs = [(1.000, 'IUGC 2025, lab.', 'IUGC 2025, unlab.'), (0.980, 'IUGC 2025, unlab.', 'PSFHS'),
             (0.980, 'IUGC 2025, unlab.', 'MF-Video, test'), (0.980, 'IUGC 2025, unlab.', 'MF-Video, test'),
             (0.980, 'JNU-IFM', 'IUGC 2025, lab.'), (0.950, 'IUGC 2025, unlab.', 'IUGC 2025, lab.'),
             (0.950, 'IUGC 2025, unlab.', 'PSFHS'), (0.950, 'IUGC 2025, unlab.', 'PSFHS')]
    left, gap, top, lab = 0.15, 0.045, 0.17, 0.165
    s = (W - left - gap * 7) / 8
    H = top + 2 * (s + lab)
    fig = plt.figure(figsize=(W, H))
    for n, (r, a, b) in enumerate(pairs):
        y0, xs = py[n // 2], px[:2] if n % 2 == 0 else px[2:]
        x = left + n * (s + gap)
        fig.text((x + s / 2) / W, 1 - (top - 0.045) / H, f'$r$ = {r:.3f}' if r == 1 else f'$r$ = {r:.2f}', ha='center', va='baseline',
                 fontsize=7, fontweight='bold', color=RED if r >= 0.99 else MID)
        for row, (xp, t) in enumerate(zip(xs, (a, b))):
            y = top + row * (s + lab)
            panel(fig, H, png[y0:y0 + 200, xp:xp + 200], x, y, s)
            fig.text((x + s / 2) / W, 1 - (y + s + 0.025) / H, t, ha='center', va='top', fontsize=6.2, color=K)
    for row, t in enumerate(('image', 'its match')):
        fig.text(0.065 / W, 1 - (top + row * (s + lab) + s / 2) / H, t, rotation=90, ha='center', va='center', fontsize=7,
                 fontweight='bold')
    fig.savefig(os.path.join(OUT, 'figS_twin_gallery.pdf'))
    q = [png[284:484, x:x + 200] for x in (216, 656)]
    print('pairs 3 and 4 share the MF-Video frame:', np.array_equal(*q))


gallery('landmarks')
gallery('masks')
twins()
