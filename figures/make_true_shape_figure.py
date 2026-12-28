#!/usr/bin/env python3
"""Draw the frames in their true shape (Finding 3): Fig. 9 (fig_trueshape) and Fig. S12 (figS_frames_padded).

    python3 figures/make_true_shape_figure.py DATA release OUT

DATA is the folder with the four unpacked releases (scripts/get_data.py) and release/ the results of this repository. OUT gets
a PDF and a PNG of each figure. Fig. 9a shows five frames in the three versions that a network can be given, squeezed, cropped
and padded, and Fig. 9b and 9c the held-out error of A4 and PHD-Net-style against the width of the test image, for the runs
with seed 42. Fig. S12 shows eight frames per release as the padded version gives them to a network. The images were taken at
equal steps through the list of each release and are named below, with the landmarks of the label files on the 256 x 256 grid.
The geometry is that of src/descentnet/data.py (DN_SHAPE), drawn at twice the size for print.

The images are not part of this repository. It needs numpy, pandas, Pillow, OpenCV, SimpleITK and matplotlib, and no GPU.
"""
import glob
import os
import sys

import cv2
import matplotlib
import numpy as np
import pandas as pd
import SimpleITK as sitk
from PIL import Image

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

W, FULL = 1295 / 1026, 7.16                                              # true width of a frame over its height, page width in inches
YELLOW, LIGHTBLUE, RED = '#FFD400', '#4FA3FF', '#FF5A5A'
PSFHS = ['03744', '03913', '04082', '04251', '04420', '04589', '04758', '04927']
JNU = ['20190830T115515_329', '20190916T105641_439', '20190922T101601_1139', '20191115T105623_59', '20191127T113658_299',
       '20191205T103749_239', '20191218T104745_709', '20200103T102623_260']
# video, frame, and PS1, PS2, FH1, FH2
MFV = [('20190909T155747I1', 0, [(99, 34.5), (149.5, 42), (147, 73.5), (169.5, 87)]),
       ('20190918T120011I8', 9, [(103, 36.5), (153, 19), (146, 66.5), (183.5, 85)]),
       ('20191108T114950I7', 49, [(96, 30.5), (151.5, 32), (122, 61), (127, 122)]),
       ('20191127T112700I7', 39, [(113, 36), (156, 22), (131, 59.5), (163, 122.5)]),
       ('20191203T111627I1', 19, [(93, 32), (144, 51.5), (93, 83.5), (97.5, 163)]),
       ('20191212T103310I7', 49, [(113.5, 58), (160, 31), (146.5, 71.5), (175, 105.5)]),
       ('20200103T102623I6', 56, [(84, 38.5), (142.5, 37.5), (114.5, 72.5), (139, 128)]),
       ('20200103T104919I9', 39, [(97, 63.5), (140.5, 37), (139, 68.5), (179.5, 103)])]
# image, true width over height, and the points (IUGC 2025 has no FH1)
IUGC = [('Training/Labeled cases/2_1', W, [(99, 34.5), (149.5, 42), None, (169.5, 87)]),
        ('Training/Labeled cases/2_48', W, [(96, 32), (151.5, 32.5), None, (136.5, 117.5)]),
        ('Training/Labeled cases/3_125', W, [(87, 51.5), (136, 24.5), None, (175.5, 96)]),
        ('Training/Labeled cases/3_61', W, [(78.5, 66.5), (133.5, 23.5), None, (188, 96)]),
        ('Validation/4_109', 1.0, [(47, 59.5), (129.5, 40.5), None, (149.5, 136.5)]),
        ('Testing/4_1', 1.0, [(58.5, 53), (135, 34.5), None, (174, 97.5)]),
        ('Testing/4_258', 1.0, [(58, 50.5), (135.5, 43), None, (152, 124)]),
        ('Testing/4_388', 1.0, [(48, 53), (126.5, 30.5), None, (160.5, 107.5)])]

_have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({
    'font.family': next(f for f in ('Helvetica', 'Arial', 'Liberation Sans', 'DejaVu Sans') if f in _have), 'font.size': 7,
    'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5,
    'ytick.major.width': 0.5, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.major.size': 2.4, 'ytick.major.size': 2.4,
    'xtick.minor.size': 1.3, 'ytick.minor.size': 1.3, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True,
    'ytick.right': True, 'axes.labelpad': 2.5, 'xtick.major.pad': 2.5, 'ytick.major.pad': 2.5, 'pdf.fonttype': 42,
    'mathtext.default': 'regular'})


def find(data, pattern):
    hits = sorted(glob.glob(os.path.join(data, '**', pattern), recursive=True))
    if not hits:
        sys.exit(f'{pattern} not found under {data}')
    return hits[0]


def grey(path):
    return np.array(Image.open(path).convert('L'))


def load(data):
    """{release: [(image, mask or None, true width over height, points or None)]}"""
    out = {'PSFHS': [], 'JNU-IFM': [], 'MF-Video': [], 'IUGC 2025': []}
    for n in PSFHS:
        p = find(data, os.path.join('image_mha', n + '.mha'))
        a = sitk.GetArrayFromImage(sitk.ReadImage(p)).astype(np.float32)
        a = a[a.shape[0] // 2] if a.ndim == 3 else a
        a = ((a - a.min()) / (a.max() - a.min()) * 255).astype(np.uint8)
        out['PSFHS'].append((a, sitk.GetArrayFromImage(sitk.ReadImage(p.replace('image_mha', 'label_mha'))), W, None))
    for n in JNU:
        p = find(data, os.path.join('JNU_IFM_dataset', '**', 'image', n + '.png'))
        out['JNU-IFM'].append((grey(p), grey(os.path.join(os.path.dirname(os.path.dirname(p)), 'enhance_mask', n + '_mask.png')), W, None))
    for v, f, points in MFV:
        c = cv2.VideoCapture(find(data, os.path.join('train', 'videos', f'{v}__{v}.avi')))
        c.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, a = c.read()
        assert ok, f'frame {f} of {v} cannot be read'
        out['MF-Video'].append((cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), grey(find(data, os.path.join('train', 'seg', v, 'mask', f'{v}_{f}_6.png'))), W, points))
    for n, w, points in IUGC:
        out['IUGC 2025'].append((grey(find(data, os.path.join('Dataset', *(n + '.jpg').split('/')))), None, w, points))
    return out


def pad_columns(w):
    return min(256, int(round(203 * w)))


def canvas_map(w, shape):
    """the point (x, y) of the squeezed 256 x 256 image lies at (ax x + bx, ay y + by) on the canvas"""
    if shape == 'crop':
        return w, 127.5 * (1 - w), 1.0, 0.0
    if shape == 'pad':
        ax, ay = pad_columns(w) / 256, 203 / 256
        return ax, (256 - pad_columns(w)) // 2 + 0.5 * ax - 0.5, ay, 26 + 0.5 * ay - 0.5
    return 1.0, 0.0, 1.0, 0.0


def draw(a, w, shape, k=2):
    """the image on a canvas of 256 k pixels"""
    im, n, (h, wd) = Image.fromarray(a), 256 * k, a.shape
    if shape == 'crop':
        return np.array(im.resize((n, n), Image.LANCZOS, box=(wd / 2 - wd / w / 2, 0, wd / 2 + wd / w / 2, h)))
    if shape == 'pad':
        c = Image.new('L', (n, n), int(a.min()))
        c.paste(im.resize((pad_columns(w) * k, 203 * k), Image.LANCZOS), (((256 - pad_columns(w)) // 2) * k, 26 * k))
        return np.array(c)
    return np.array(im.resize((n, n), Image.LANCZOS))


def on_canvas(points, w, shape):
    ax, bx, ay, by = canvas_map(w, shape)
    return [None if p is None else (ax * p[0] + bx, ay * p[1] + by) for p in points]


def aop(p):
    a, b = np.subtract(p[0], p[1]), np.subtract(p[3], p[1])
    return np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))


def tile(ax, im):
    ax.imshow(im, cmap='gray', vmin=0, vmax=255, extent=(-.5, 255.5, 255.5, -.5), interpolation='none')
    ax.set_xlim(-.5, 255.5)
    ax.set_ylim(255.5, -.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def outline(ax, mask, w, shape, lw):
    """head and symphysis as smooth lines, so that they stay sharp in print"""
    h, wd = mask.shape
    a, b, c, d = canvas_map(w, shape)
    for v in [v for v in np.unique(mask) if v > 0]:
        for q in cv2.findContours((mask == v).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            if len(q) < 25:
                continue
            q = q[:, 0].astype(float)
            k = max(3, len(q) // 60) | 1
            q = np.concatenate([q[-k:], q, q[:k]])
            q = np.stack([np.convolve(q[:, i], np.ones(k) / k, 'same') for i in (0, 1)], 1)[k:-k + 1]
            x, y = (q[:, 0] + .5) * 256 / wd - .5, (q[:, 1] + .5) * 256 / h - .5
            ax.plot(a * x + b, c * y + d, color=YELLOW, lw=lw, solid_joinstyle='round')


def landmarks(ax, points, w, shape, lw, ms, mew):
    p = on_canvas(points, w, shape)
    ax.plot(*zip(p[0], p[1]), color=LIGHTBLUE, lw=lw, solid_capstyle='round')
    ax.plot(*zip(p[1], p[3]), color=RED, lw=lw, solid_capstyle='round')
    for q, c in ((p[0], LIGHTBLUE), (p[1], '#00E5E5'), (p[3], RED)):
        ax.plot(*q, 'o', ms=ms, color=c, mec='white', mew=mew)
    return aop(p)


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, name + '.pdf'), dpi=600)
    fig.savefig(os.path.join(out, name + '.png'), dpi=260)
    plt.close(fig)
    print('wrote', name)


def fig_trueshape(frames, release, out):
    pick = [('JNU-IFM', 3, 'JNU-IFM'), ('PSFHS', 2, 'PSFHS'), ('MF-Video', 7, 'MF-Video'), ('IUGC 2025', 3, 'IUGC 2025, labelled'),
            ('IUGC 2025', 7, 'IUGC 2025, test')]
    height, size, gap, x0 = 3.02, 0.905, 0.028, 0.19
    top = height - 0.17
    fig = plt.figure(figsize=(FULL, height))
    for j, (rel, i, title) in enumerate(pick):
        a, mask, w, points = frames[rel][i]
        for r, shape in enumerate(('', 'crop', 'pad')):
            ax = fig.add_axes([(x0 + j * (size + gap)) / FULL, (top - (r + 1) * size - r * gap) / height, size / FULL, size / height])
            tile(ax, draw(a, w, shape))
            if mask is not None:
                outline(ax, mask, w, shape, 0.7)
            if points is not None:
                angle = landmarks(ax, points, w, shape, 1.0, 2.3, 0.3)
                ax.text(9, 246, f'AoP {angle:.0f}\N{DEGREE SIGN}', color='white', fontsize=6.3, fontweight='bold', va='bottom', ha='left')
            if r == 0:
                ax.text(0.5, 1.03, title, transform=ax.transAxes, ha='center', va='bottom', fontsize=6.6)
    for r, t in enumerate(('squeezed', 'cropped', 'padded')):
        fig.text(0.115 / FULL, (top - (r + .5) * size - r * gap) / height, t, rotation=90, ha='center', va='center', fontsize=6.4, linespacing=0.95)
    fig.text(0.0, 1 - 0.012, '(a)', fontsize=7, ha='left', va='top')

    old = pd.read_csv(os.path.join(release, 'shape', 'squeeze_runs.csv'))
    new = pd.read_csv(os.path.join(release, 'shape', 'true_shape', 'shape_runs.csv'))
    left, ph = x0 + 5 * (size + gap) + 0.36, 1.13
    width = FULL - left - 0.03
    for r, (n, label) in enumerate((('A4', '(b) A4'), ('PHD-Net-style', '(c) PHD-Net-style'))):
        ax = fig.add_axes([left / FULL, (top - ph - r * (ph + 0.21)) / height, width / FULL, ph / height])
        ax.axvline(1026 / 1295, color='#BDBDBD', lw=0.6, zorder=0)
        ax.axvline(1, color='#BDBDBD', lw=0.6, zorder=0)
        for shape, c, mk, ls in (('squeezed', '#7A7A7A', 'v', (0, (3, 1.4))), ('crop', '#C8102E', 'o', '-'), ('pad', '#2A78D6', 's', '-')):
            q = old[old.split == 'de-duplicated'] if shape == 'squeezed' else new[(new.trained_on == 'true shape, ' + shape) & (new.test_image != 'full size')]
            q = q[(q.network == n) & (q.seed == 42) & (q.height_scale == 1)].sort_values('width_scale')
            ax.plot(q.width_scale, q.landmark_error_px, color=c, lw=1.1, ls=ls, marker=mk, ms=3, zorder=4 if shape == 'squeezed' else 5)
        ax.set_xlim(0.67, 1.155)
        ax.set_ylim(6.5, 11.8)
        ax.set_xticks([0.7, 0.8, 0.9, 1.0, 1.1])
        ax.yaxis.set_major_locator(MultipleLocator(2))
        ax.yaxis.set_minor_locator(MultipleLocator(1))
        ax.annotate(label, (0, 1), xycoords='axes fraction', xytext=(0, 3), textcoords='offset points', fontsize=7, va='baseline')
        ax.set_ylabel('Held-out error (px)')
        if r == 0:
            ax.set_xticklabels([])
            y = 11.35
            ax.text(1.14, y, 'trained on frames that are', fontsize=5.9, ha='right', va='center', bbox=dict(fc='white', ec='none', pad=0.8), zorder=8)
            for t, c in (('squeezed', '#5A5A5A'), ('cropped', '#C8102E'), ('padded', '#2A78D6')):
                y -= 0.55
                ax.text(1.14, y, t, fontsize=6.1, ha='right', va='center', color=c, fontweight='bold', bbox=dict(fc='white', ec='none', pad=0.6), zorder=8)
        else:
            ax.set_xlabel('Width of the test image\n(1 = true shape)', linespacing=0.98)
    save(fig, out, 'fig_trueshape')


def fig_frames_padded(frames, out):
    size, gap, x0 = 0.868, 0.02, 0.17
    height, less = 4 * (size + gap) + 0.03, 0.0145
    fig = plt.figure(figsize=(FULL, height))
    for r, rel in enumerate(('PSFHS', 'JNU-IFM', 'MF-Video', 'IUGC 2025')):
        y = height - 0.01 - (r + 1) * size - r * gap
        fig.text(0.105 / FULL, (y + size / 2) / height, rel, rotation=90, ha='center', va='center', fontsize=6.6)
        for j, (a, mask, w, points) in enumerate(frames[rel]):
            ax = fig.add_axes([(x0 + j * (size + gap - less)) / FULL, y / height, (size - less) / FULL, size / height])
            tile(ax, draw(a, w, 'pad'))
            ax.set_aspect('equal')
            if mask is not None:
                outline(ax, mask, w, 'pad', 0.6)
            if points is not None:
                angle = landmarks(ax, points, w, 'pad', 0.8, 1.9, 0.25)
                ax.text(8, 248, f'{angle:.0f}\N{DEGREE SIGN}', color='white', fontsize=6, fontweight='bold', va='bottom')
    save(fig, out, 'figS_frames_padded')


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    data, release, out = sys.argv[1:]
    frames = load(data)
    fig_trueshape(frames, release, out)
    fig_frames_padded(frames, out)


if __name__ == '__main__':
    main()
