#!/usr/bin/env python3
"""DescentNet step 8: maps for the qualitative results (heatmaps, attention, Grad-CAM).

Nothing is trained and no GPU is needed. The script loads the data and the four checkpoints that step 5
found (DescentNet, A4, DTNet-style, PHD-Net-style), runs them on the images of step 7 and draws three figures:

  fig_maps_landmarks  three held-out IUGC 2025 images (typical, DescentNet better, DescentNet fails):
                      the landmark heatmaps (PS1, PS2, FH2) of all four models, and the Grad-CAM of DescentNet and A4
                      for the three landmarks, each with its model-randomisation check (Spearman rho)
  fig_maps_masks      three in-split images: DescentNet's mask probability, its uncertainty (binary entropy) and the
                      spatial attention of DPAF at the four decoder stages (16, 32, 64 and 128 px grids)
  fig_maps_encoder    one image per release: how much the Mamba branch of each DescentNet encoder stage adds to the
                      output of the convolution block, pixel by pixel (|Mamba| / |CNN|)

Every number drawn goes to values_maps.csv, and every map to maps.npz, so the figures can be redrawn
without the images and the models:  python3 step8.py --redraw maps.npz

Needs:  step5.py in the same folder as this file, and step 5's checkpoint list
        ($DESCENTNET_WORK/out/step5/checkpoints.json).
Run:    python audit/step8.py
Output: $DESCENTNET_WORK/out/step8.zip (PDF and PNG of each figure, maps.npz, values_maps.csv, step8.log)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import csv  # noqa: E402
import datetime as dt  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import zipfile  # noqa: E402

VERSION = '2026-12-07'
HOME = os.path.expanduser('~')
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root: src/, configs/, runs/, cache/
WORK = os.environ.get('DESCENTNET_WORK', os.path.join(HOME, 'descentnet_work'))  # data/ and out/
S8 = os.path.join(WORK, 'out', 'step8')
PACK = os.path.join(WORK, 'out', 'step8.zip')

# ------------------------------------------------------------------ images (the same as step 7)
LANDMARK_ROWS = [('4_286', 'typical'), ('4_271', 'DescentNet better'), ('4_351', 'DescentNet fails')]
MASK_ROWS = [('JNU-IFM', '20191208T170945_719', 'JNU-IFM\n(DescentNet misses\nthe symphysis)'),
             ('PSFHS', '04831', 'PSFHS'),
             ('MF-Video', 'test_32_42', 'MF-Video')]
MODELS = [('main', 'DescentNet'), ('abl_A4', 'A4 (fully conv.)'), ('joint_dtnet', 'DTNet-style'), ('lmk_phdnet', 'PHD-Net-style')]
CAM_MODELS = ['main', 'abl_A4']             # same code family, so the same Grad-CAM layer (ld3) exists
LMK = [(0, 'PS1'), (1, 'PS2'), (3, 'FH2')]  # FH1 is not labelled on IUGC 2025 images

# ------------------------------------------------------------------ style (same as step 7)
FULL = 6.875
DN, A4C, INK, MID = '#C8102E', '#1F5FA8', '#1E1E1E', '#5B6670'
LMK_COL = {0: '#00E5FF', 1: '#FFD400', 3: '#FF3DF2'}
TRUTH = '#FFFFFF'
PS_COL, FH_COL = '#FFD23F', '#FFFFFF'


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, s):
        self.stream.write(s)
        self.log.write(s)
        self.log.flush()

    def flush(self):
        self.stream.flush()

    def isatty(self):
        return False


def say(msg=''):
    print(msg, flush=True)


def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ('Liberation Sans', 'Helvetica', 'Arial', 'DejaVu Sans') if f in have), 'DejaVu Sans')
    plt.rcParams.update({'font.family': font, 'font.size': 7, 'axes.titlesize': 7, 'pdf.fonttype': 42,
                         'savefig.dpi': 400, 'axes.titlepad': 3})
    return plt


# ------------------------------------------------------------------ small helpers (numpy only)
def norm01(a):
    import numpy as np
    a = np.asarray(a, dtype=np.float32)
    lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)


def spearman(a, b):
    import numpy as np
    a, b = np.ravel(a), np.ravel(b)
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    d = math.sqrt(float((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / d) if d > 0 else float('nan')


def down(a, n=64):
    """block-average a square map to n x n (for the randomisation check)"""
    import numpy as np
    a = np.asarray(a, dtype=np.float32)
    k = a.shape[0] // n
    return a[:k * n, :k * n].reshape(n, k, n, k).mean((1, 3)) if k >= 1 else a


def aop_deg(p1, p2, fh):
    v1 = (p1[0] - p2[0], p1[1] - p2[1])
    v2 = (fh[0] - p2[0], fh[1] - p2[1])
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        return float('nan')
    c = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(c))


def crop_box(points, size=256, margin=30, minside=120):
    import numpy as np
    p = np.asarray(points, float)
    x0, y0 = p.min(0) - margin
    x1, y1 = p.max(0) + margin
    side = min(max(x1 - x0, y1 - y0, minside), size)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0 = min(max(cx - side / 2, 0), size - side)
    y0 = min(max(cy - side / 2, 0), size - side)
    return x0, y0, side


def outline(mask):
    m = mask.astype(bool)
    e = m.copy()
    e[1:, :] &= m[:-1, :]
    e[:-1, :] &= m[1:, :]
    e[:, 1:] &= m[:, :-1]
    e[:, :-1] &= m[:, 1:]
    return m & ~e


def dilate(mask, n):
    """n steps of 4-neighbour dilation"""
    m = mask.astype(bool).copy()
    for _ in range(n):
        e = m.copy()
        e[1:, :] |= m[:-1, :]
        e[:-1, :] |= m[1:, :]
        e[:, 1:] |= m[:, :-1]
        e[:, :-1] |= m[:, 1:]
        m = e
    return m


def rgba(hexcol, alpha):
    from matplotlib.colors import to_rgba
    r, g, b, _ = to_rgba(hexcol)
    return (r, g, b, alpha)


def heat_extent(h):
    """imshow extent that puts heatmap cell i at 256-grid coordinate i * 256 / h, as soft-argmax does"""
    s = 256.0 / h
    return (-s / 2, (h - 0.5) * s, (h - 0.5) * s, -s / 2)


def spread_px(p):
    """spatial standard deviation (256-grid px) of one softmax heatmap"""
    import numpy as np
    h, w = p.shape
    ys, xs = np.mgrid[0:h, 0:w]
    mx, my = (p * xs).sum(), (p * ys).sum()
    return float(math.sqrt(max(((p * ((xs - mx) ** 2 + (ys - my) ** 2)).sum()), 0.0)) * 256.0 / h)


def mass_near_peak(p, r=2):
    """share of a softmax heatmap within r cells of its highest cell (low = spread or several peaks)"""
    import numpy as np
    h, w = p.shape
    iy, ix = np.unravel_index(int(np.argmax(p)), p.shape)
    ys, xs = np.mgrid[0:h, 0:w]
    return float(p[(ys - iy) ** 2 + (xs - ix) ** 2 <= r * r].sum())


def label_box(ax, text, fs=5.6):
    ax.text(0.03, 0.03, text, transform=ax.transAxes, fontsize=fs, color='white', ha='left', va='bottom',
            bbox=dict(boxstyle='round,pad=0.25', fc='black', ec='none', alpha=0.62), linespacing=1.1)


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


# ================================================================== drawing (from the arrays in maps.npz)
def draw_landmarks(D, out_base):
    import numpy as np
    plt = style()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    rows = D['lmk_rows']
    cols = [('hm', m, n) for m, n in MODELS] + [('cam', m, f'Grad-CAM, {n.split(" ")[0]}') for m, n in MODELS if m in CAM_MODELS]
    nr, nc = len(rows), len(cols)
    left, top, cell = 0.34, 0.42, (FULL - 0.34 - 0.04) / nc
    fig = plt.figure(figsize=(FULL, top + nr * cell + 0.04))
    H = fig.get_figheight()
    for r, row in enumerate(rows):
        gt, gv = row['gt'], row['gv']
        pts = [gt[k] for k, _ in LMK if gv[k]]
        for m, _ in MODELS:
            if m in row['pred']:
                pts += [row['pred'][m][k] for k, _ in LMK]
        x0, y0, side = crop_box(pts)
        for c, (kind, m, name) in enumerate(cols):
            ax = fig.add_axes([(left + c * cell + 0.012) / FULL, (H - top - (r + 1) * cell + 0.012) / H,
                               (cell - 0.024) / FULL, (cell - 0.024) / H])
            ax.imshow(row['image'], cmap='gray', vmin=0, vmax=1, interpolation='lanczos', extent=(-0.5, 255.5, 255.5, -0.5))
            bare(ax)
            if r == 0:
                col = DN if m == 'main' else (A4C if m == 'abl_A4' else INK)
                ax.set_title(name, fontweight='bold', color=col, fontsize=6.6)
            if kind == 'hm':
                hm = row['heat'].get(m)
                if hm is None:
                    ax.text(0.5, 0.5, 'no checkpoint', transform=ax.transAxes, ha='center', color='white', fontsize=6)
                else:
                    for k, _ in LMK:
                        p = hm[k] / max(float(hm[k].max()), 1e-12)
                        ov = np.zeros(p.shape + (4,))
                        ov[..., :3] = rgba(LMK_COL[k], 1)[:3]
                        ov[..., 3] = 0.9 * np.clip(p, 0, 1) ** 0.55
                        ax.imshow(ov, extent=heat_extent(hm.shape[-1]), interpolation='bilinear')
                    pr = row['pred'][m]
                    for k, _ in LMK:
                        ax.plot(*pr[k], marker='+', ms=5, color=LMK_COL[k], mew=1.1)
                    label_box(ax, f'FH2 spread {row["spread"][m][3]:.1f} px')
            else:
                cam = row['cam'].get(m)
                if cam is None:
                    ax.text(0.5, 0.5, 'not computed', transform=ax.transAxes, ha='center', color='white', fontsize=6)
                else:
                    cmap = plt.get_cmap('turbo')
                    ov = cmap(np.clip(cam, 0, 1))
                    ov[..., 3] = 0.65 * np.clip(cam, 0, 1) ** 0.8
                    ax.imshow(ov, extent=(-0.5, 255.5, 255.5, -0.5), interpolation='bilinear')
                    label_box(ax, f'rand. check\n$\\rho$ = {row["cam_rho"][m]:.2f}')
            for k, _ in LMK:
                if gv[k]:
                    ax.plot(*gt[k], 'o', ms=4.6, mfc='none', mec=TRUTH, mew=0.8)
            ax.set_xlim(x0, x0 + side)
            ax.set_ylim(y0 + side, y0)
        a_true = aop_deg(gt[0], gt[1], gt[3])
        fig.text(0.05 / FULL, (H - top - (r + 0.5) * cell) / H, f'{row["label"]}\n({row["id"]}, true\nAoP {a_true:.1f}°)',
                 rotation=90, ha='left', va='center', fontsize=6.2, color=INK, linespacing=1.1)
    handles = [Patch(fc=LMK_COL[k], ec='none', label=f'{n} heatmap') for k, n in LMK]
    handles += [Line2D([], [], marker='o', ls='none', mfc='none', mec='#444444', ms=4.6, label='truth'),
                Line2D([], [], marker='+', ls='none', color='#444444', ms=5, label='prediction')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(left / FULL, 1.0), ncol=5, frameon=False,
               fontsize=6.2, handlelength=1.2, columnspacing=1.2)
    fig.savefig(out_base + '.pdf')
    fig.savefig(out_base + '.png', dpi=300)
    plt.close(fig)


def draw_masks(D, out_base):
    import numpy as np
    plt = style()
    rows = D['mask_rows']
    stages = [('sd4', '16'), ('sd3', '32'), ('sd2', '64'), ('sd1', '128')]
    cols = [('truth', 'image and truth'), ('prob', 'DescentNet mask\nprobability'), ('ent', 'DescentNet\nuncertainty')]
    cols += [(s, f'DPAF attention\n{g}$\\times${g} grid') for s, g in stages]
    nr, nc = len(rows), len(cols)
    left, top, cb = 0.32, 0.34, 0.30
    cell = (FULL - left - 0.04) / nc
    fig = plt.figure(figsize=(FULL, top + nr * cell + cb))
    H = fig.get_figheight()
    cm_p, cm_e, cm_a = plt.get_cmap('magma'), plt.get_cmap('viridis'), plt.get_cmap('turbo')
    for r, row in enumerate(rows):
        for c, (key, name) in enumerate(cols):
            ax = fig.add_axes([(left + c * cell + 0.012) / FULL, (H - top - (r + 1) * cell + 0.012) / H,
                               (cell - 0.024) / FULL, (cell - 0.024) / H])
            ax.imshow(row['image'], cmap='gray', vmin=0, vmax=1, interpolation='lanczos', extent=(-0.5, 255.5, 255.5, -0.5))
            bare(ax)
            if r == 0:
                ax.set_title(name, fontweight='bold', fontsize=6.2, color=INK, linespacing=1.0)
            truth = row['truth']
            if key == 'truth':
                if row.get('ps') is not None:
                    for msk, col in ((row['fh'], FH_COL), (row['ps'], PS_COL)):
                        ov = np.zeros(msk.shape + (4,))
                        ov[outline(msk)] = rgba(col, 1.0)
                        ov[msk.astype(bool) & ~outline(msk)] = rgba(col, 0.22)
                        ax.imshow(ov, interpolation='nearest', extent=(-0.5, 255.5, 255.5, -0.5))
                else:
                    ov = np.zeros(truth.shape + (4,))
                    ov[outline(truth)] = rgba(TRUTH, 1.0)
                    ax.imshow(ov, interpolation='nearest', extent=(-0.5, 255.5, 255.5, -0.5))
                continue
            if key == 'prob':
                p = row['prob']
                ov = cm_p(np.clip(p, 0, 1))
                ov[..., 3] = 0.85 * np.clip(p, 0, 1) ** 0.5
                ax.imshow(ov, extent=(-0.5, 255.5, 255.5, -0.5), interpolation='bilinear')
                txt = f'Dice {row["dice"]:.3f}'
                if row.get('ps') is not None and row['ps'].sum() > 0:
                    txt += f'\nmax p on\nsymphysis {row["p_max_ps"]:.2f}'
                label_box(ax, txt, fs=5.2)
            elif key == 'ent':
                e = row['ent']
                ov = cm_e(np.clip(e, 0, 1))
                ov[..., 3] = 0.9 * np.clip(e, 0, 1) ** 0.6
                ax.imshow(ov, extent=(-0.5, 255.5, 255.5, -0.5), interpolation='bilinear')
                label_box(ax, f'mean {row["ent_mean"]:.3f} bit', fs=5.2)
            else:
                a = row['attn'].get(key)
                if a is None:
                    ax.text(0.5, 0.5, 'n/a', transform=ax.transAxes, ha='center', color='white', fontsize=6)
                    continue
                ov = cm_a(np.clip(a, 0, 1))
                ov[..., 3] = 0.6
                ax.imshow(ov, extent=(-0.5, 255.5, 255.5, -0.5), interpolation='bilinear')
                o = np.zeros(truth.shape + (4,))
                o[outline(truth)] = rgba(TRUTH, 0.9)
                ax.imshow(o, interpolation='nearest', extent=(-0.5, 255.5, 255.5, -0.5))
                label_box(ax, f'in/out {row["attn_ratio"][key]:.2f}', fs=5.2)
        fig.text(0.05 / FULL, (H - top - (r + 0.5) * cell) / H, row['label'], rotation=90, ha='left', va='center',
                 fontsize=6.0, color=INK, linespacing=1.05, multialignment='center')
    # colour bars
    import matplotlib as mpl
    y = (cb - 0.20) / H
    for (x0, x1, cmap, lab) in ((left + cell, left + 2 * cell, cm_p, 'probability'),
                                (left + 2 * cell, left + 3 * cell, cm_e, 'entropy (bit)'),
                                (left + 3 * cell, left + 7 * cell, cm_a, 'attention weight')):
        cax = fig.add_axes([(x0 + 0.10) / FULL, y, (x1 - x0 - 0.20) / FULL, 0.06 / H])
        mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=mpl.colors.Normalize(0, 1), orientation='horizontal')
        cax.tick_params(labelsize=5.5, length=2, pad=1)
        cax.set_xticks([0, 0.5, 1])
        cax.set_xticklabels(['0', '0.5', '1'])
        cax.set_title(lab, fontsize=5.8, pad=2)
    fig.savefig(out_base + '.pdf')
    fig.savefig(out_base + '.png', dpi=300)
    plt.close(fig)


def draw_encoder(D, out_base):
    import numpy as np
    plt = style()
    import matplotlib as mpl
    rows = D['enc_rows']
    stages = [('enc1', 'stage 1, 128$\\times$128'), ('enc2', 'stage 2, 64$\\times$64'),
              ('enc3', 'stage 3, 32$\\times$32'), ('enc4', 'stage 4, 16$\\times$16')]
    nr, nc = len(rows), len(stages) + 1
    left, top, cb = 0.30, 0.22, 0.30
    cell = min((FULL - left - 0.04) / nc, 1.15)
    width = left + nc * cell + 0.04
    fig = plt.figure(figsize=(width, top + nr * cell + cb))
    H = fig.get_figheight()
    vmax = float(np.percentile(np.concatenate([row['share'][s].ravel() for row in rows for s, _ in stages
                                               if s in row['share']]), 99))
    vmax = max(vmax, 1e-6)
    cm = plt.get_cmap('turbo')
    for r, row in enumerate(rows):
        for c in range(nc):
            ax = fig.add_axes([(left + c * cell + 0.012) / width, (H - top - (r + 1) * cell + 0.012) / H,
                               (cell - 0.024) / width, (cell - 0.024) / H])
            ax.imshow(row['image'], cmap='gray', vmin=0, vmax=1, interpolation='lanczos', extent=(-0.5, 255.5, 255.5, -0.5))
            bare(ax)
            if c == 0:
                if r == 0:
                    ax.set_title('image', fontweight='bold', fontsize=6.4)
                continue
            s, name = stages[c - 1]
            if r == 0:
                ax.set_title(name, fontweight='bold', fontsize=6.4)
            a = row['share'].get(s)
            if a is None:
                continue
            ov = cm(np.clip(a / vmax, 0, 1))
            ov[..., 3] = 0.65
            ax.imshow(ov, extent=(-0.5, 255.5, 255.5, -0.5), interpolation='bilinear')
            label_box(ax, f'mean {row["share_mean"][s]:.2f}', fs=5.4)
        fig.text(0.05 / width, (H - top - (r + 0.5) * cell) / H, row['label'], rotation=90, ha='left', va='center',
                 fontsize=6.0, color=INK, linespacing=1.05, multialignment='center')
    cax = fig.add_axes([(left + cell + 0.1) / width, (cb - 0.20) / H, (len(stages) * cell - 0.2) / width, 0.06 / H])
    mpl.colorbar.ColorbarBase(cax, cmap=cm, norm=mpl.colors.Normalize(0, vmax), orientation='horizontal')
    cax.tick_params(labelsize=5.5, length=2, pad=1)
    cax.set_title('|Mamba branch| / |convolution block|, per pixel', fontsize=5.8, pad=2)
    fig.savefig(out_base + '.pdf')
    fig.savefig(out_base + '.png', dpi=300)
    plt.close(fig)


# ================================================================== the release's own head and symphysis masks
def structure_masks(seg_path, size=256):
    import numpy as np
    from PIL import Image
    if not seg_path or not os.path.exists(seg_path):
        return None, None
    if seg_path.lower().endswith(('.mha', '.mhd', '.nii', '.nii.gz', '.nrrd')):
        import SimpleITK as sitk
        a = sitk.GetArrayFromImage(sitk.ReadImage(seg_path))
        if a.ndim == 3:
            a = a[a.shape[0] // 2]
        ps, fh = a == 1, a == 2
    else:
        a = np.asarray(Image.open(seg_path))
        if a.ndim == 3:
            ps = (a[..., 0] > 127) & (a[..., 1] < 128)
            fh = a[..., 1] > 127
        else:
            ps, fh = a == 7, a == 8
    if ps.sum() == 0 and fh.sum() == 0:
        return None, None
    rs = lambda m: np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((size, size), Image.NEAREST)) > 127
    return rs(ps), rs(fh)


# ================================================================== model side (torch)
def randomised_copy(torch, m):
    """model-randomisation check: same architecture, re-initialised weights (as scripts/explain.py)"""
    import copy
    r = copy.deepcopy(m)
    torch.manual_seed(0)
    for mod in r.modules():
        if hasattr(mod, 'reset_parameters') and mod is not r:
            try:
                mod.reset_parameters()
            except Exception:
                pass
    with torch.no_grad():
        for p in r.parameters():
            if p.dim() > 1:
                p.add_(torch.randn_like(p) * p.std().clamp(min=1e-3))
    return r.eval()


def gradcam(torch, m, layer, call, target):
    """Grad-CAM of a scalar target w.r.t. a layer's output, 256 x 256, in [0, 1] (as scripts/explain.py).
    The layer's output is cut from the graph and made the only tensor that needs a gradient, so the backward
    pass runs only through the layers after it: same map, a fraction of the memory (the CPU Mamba scan of the
    encoder would otherwise keep gigabytes for the backward pass)."""
    import torch.nn.functional as F
    store = {}

    def hook(_m, _i, out):
        t = out[0] if isinstance(out, (tuple, list)) else out
        t = t.detach().requires_grad_(True)
        store['a'] = t
        return (t,) + tuple(out[1:]) if isinstance(out, (tuple, list)) else t
    for p in m.parameters():
        p.requires_grad_(False)
    h = layer.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            o = call(m)
            target(o).backward()
        a, g = store['a'], store['a'].grad
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(256, 256), mode='bilinear', align_corners=False)[0, 0]
        return norm01(cam.detach().cpu().numpy())
    finally:
        h.remove()


def compute(S, state, models, ctx, iugc, values):
    """run the models with hooks; returns the dict of arrays that the drawing functions read"""
    import numpy as np
    torch = state['torch']
    from torch.utils.data import DataLoader
    from descentnet.data import DNDataset
    from descentnet.losses import soft_argmax
    D = {}

    def batch(samples):
        return next(iter(DataLoader(DNDataset(samples, augment=False), batch_size=len(samples), shuffle=False, num_workers=0)))

    def caller(m, b, k=None):
        mm, kw, use_label = models[m]
        sl = slice(None) if k is None else slice(k, k + 1)

        def call(net):
            return net(b['image'][sl], b['domain'][sl] if use_label else None, b['pixel_size'][sl], **kw)
        return call

    # ---------------- landmarks: heatmaps of four models, Grad-CAM of DescentNet and A4 with randomisation check
    t = time.time()
    by_id = {S.sample_id(s, i): s for i, s in enumerate(iugc)}
    miss = [i for i, _ in LANDMARK_ROWS if i not in by_id]
    if miss:
        raise SystemExit(f'held-out ids not found: {miss}')
    b = batch([by_id[i] for i, _ in LANDMARK_ROWS])
    rows = [dict(id=i, label=lab, image=b['image'][k, 0].numpy(), gt=b['lmk_tp'][k].numpy(),
                 gv=b['lmk_tp_valid'][k].numpy().astype(bool), heat={}, pred={}, spread={}, cam={}, cam_rho={})
            for k, (i, lab) in enumerate(LANDMARK_ROWS)]
    for m, _ in MODELS:
        if m not in models:
            continue
        with torch.no_grad():
            o = caller(m, b)(models[m][0])
        hm = o.get('heatmaps_tp')
        if hm is None:
            say(f'  {m}: no heatmaps in the output; skipped')
            continue
        prob = torch.softmax(hm.flatten(2), -1).view_as(hm).cpu().numpy()
        pred = (soft_argmax(hm) * (256.0 / hm.shape[-1])).cpu().numpy()
        for k, row in enumerate(rows):
            row['heat'][m] = prob[k].astype(np.float32)
            row['pred'][m] = pred[k]
            row['spread'][m] = {j: spread_px(prob[k, j]) for j, _ in LMK}
            for j, n in LMK:
                values.append(dict(figure='landmarks', image=row['id'], model=m, value=f'{n}_spread_px',
                                   number=round(row['spread'][m][j], 3)))
                values.append(dict(figure='landmarks', image=row['id'], model=m, value=f'{n}_mass_within_2_cells',
                                   number=round(mass_near_peak(prob[k, j]), 4)))
                values.append(dict(figure='landmarks', image=row['id'], model=m, value=f'{n}_error_px',
                                   number=round(float(np.hypot(*(pred[k, j] - row['gt'][j]))), 3)))
            err = aop_deg(pred[k][0], pred[k][1], pred[k][3]) - aop_deg(row['gt'][0], row['gt'][1], row['gt'][3])
            values.append(dict(figure='landmarks', image=row['id'], model=m, value='aop_error_deg', number=round(err, 3)))
    say(f'  heatmaps done ({time.time() - t:.0f} s)')
    for m in CAM_MODELS:
        if m not in models:
            continue
        net = models[m][0]
        layer = getattr(net, 'ld3', None)
        if layer is None:
            say(f'  {m}: no ld3 layer; Grad-CAM skipped')
            continue
        rnd = randomised_copy(torch, net)
        for k, row in enumerate(rows):
            call = caller(m, b, k)
            cams, rcams = [], []
            for j, n in LMK:
                cams.append(gradcam(torch, net, layer, call, lambda o, j=j: o['heatmaps_tp'][0, j].max()))
                rcams.append(gradcam(torch, rnd, rnd.ld3, call, lambda o, j=j: o['heatmaps_tp'][0, j].max()))
            cam, rcam = np.max(cams, 0), np.max(rcams, 0)
            row['cam'][m] = cam.astype(np.float32)
            row['cam_rho'][m] = spearman(down(cam), down(rcam))
            values.append(dict(figure='landmarks', image=row['id'], model=m, value='gradcam_rho_trained_vs_random',
                               number=round(row['cam_rho'][m], 4)))
            for (j, n), c in zip(LMK, cams):
                gx, gy = row['gt'][j]
                iy, ix = np.unravel_index(int(np.argmax(c)), c.shape)
                values.append(dict(figure='landmarks', image=row['id'], model=m, value=f'gradcam_{n}_peak_to_truth_px',
                                   number=round(float(math.hypot(ix - gx, iy - gy)), 2)))
        del rnd
        say(f'  Grad-CAM {m} done ({time.time() - t:.0f} s)')
    D['lmk_rows'] = rows

    # ---------------- masks: probability, entropy, DPAF spatial attention (DescentNet)
    t = time.time()
    te = ctx['te']
    by_key = {(s.get('dataset'), S.sample_id(s, i)): s for i, s in enumerate(te)}
    chosen = [(by_key.get((ds, i)), ds, i, lab) for ds, i, lab in MASK_ROWS]
    miss = [(ds, i) for s, ds, i, _ in chosen if s is None]
    if miss:
        raise SystemExit(f'in-split ids not found: {miss}')
    samples = [c[0] for c in chosen]
    b = batch(samples)
    net = models['main'][0]
    store, hooks = {}, []
    for sname in ('sd4', 'sd3', 'sd2', 'sd1'):
        blk = getattr(net, sname, None)
        sa = getattr(getattr(blk, 'mmaf', None), 'sa_conv', None)
        if sa is not None:
            hooks.append(sa.register_forward_hook(lambda _m, _i, out, sname=sname: store.__setitem__(sname, torch.sigmoid(out).detach())))
    try:
        with torch.no_grad():
            o = caller('main', b)(net)
    finally:
        for h in hooks:
            h.remove()
    probs = o['mask'][:, 0].cpu().numpy()
    rows = []
    for k, (s, ds, i, lab) in enumerate(chosen):
        p = probs[k].astype(np.float32)
        truth = b['mask'][k, 0].numpy() > 0.5
        pc = np.clip(p, 1e-6, 1 - 1e-6)
        ent = (-(pc * np.log2(pc) + (1 - pc) * np.log2(1 - pc))).astype(np.float32)
        pred = p > 0.5
        dsum = pred.sum() + truth.sum()
        d = float(2 * (pred & truth).sum() / dsum) if dsum else float('nan')
        ps, fh = structure_masks(s.get('segmentation_path') or s.get('mask_path'))
        row = dict(id=i, label=lab, image=b['image'][k, 0].numpy(), truth=truth, prob=p, ent=ent, dice=d,
                   ent_mean=float(ent.mean()), ps=ps, fh=fh, attn={}, attn_ratio={})
        if ps is not None and ps.sum() > 0:
            row['p_max_ps'] = float(p[ps].max())
            row['p_mean_ps'] = float(p[ps].mean())
            values.append(dict(figure='masks', image=i, model='main', value='max_prob_on_symphysis', number=round(row['p_max_ps'], 4)))
            values.append(dict(figure='masks', image=i, model='main', value='mean_prob_on_symphysis', number=round(row['p_mean_ps'], 4)))
            values.append(dict(figure='masks', image=i, model='main', value='mean_entropy_on_symphysis', number=round(float(ent[ps].mean()), 4)))
        elif ps is None:
            say(f'  {i}: could not split the truth into head and symphysis; drawing the merged outline')
        values.append(dict(figure='masks', image=i, model='main', value='dice', number=round(d, 4)))
        values.append(dict(figure='masks', image=i, model='main', value='mean_entropy_bit', number=round(row['ent_mean'], 5)))
        band = dilate(outline(truth), 3)
        values.append(dict(figure='masks', image=i, model='main', value='entropy_share_within_3px_of_true_outline',
                           number=round(float(ent[band].sum() / max(float(ent.sum()), 1e-9)), 4)))
        values.append(dict(figure='masks', image=i, model='main', value='area_share_within_3px_of_true_outline',
                           number=round(float(band.mean()), 4)))
        for sname, a in store.items():
            a = a[k, 0].cpu().numpy().astype(np.float32)
            g = a.shape[-1]
            tr = np.asarray(truth.reshape(g, 256 // g, g, 256 // g).mean((1, 3)) > 0.5)
            inside = float(a[tr].mean()) if tr.any() else float('nan')
            outside = float(a[~tr].mean()) if (~tr).any() else float('nan')
            row['attn'][sname] = a
            row['attn_ratio'][sname] = inside / outside if outside and outside == outside else float('nan')
            values.append(dict(figure='masks', image=i, model='main', value=f'dpaf_{sname}_mean_inside_truth', number=round(inside, 4)))
            values.append(dict(figure='masks', image=i, model='main', value=f'dpaf_{sname}_mean_outside_truth', number=round(outside, 4)))
            if ps is not None and ps.sum() > 0:
                pg = np.asarray(ps.reshape(g, 256 // g, g, 256 // g).mean((1, 3)) > 0.25)
                if pg.any():
                    values.append(dict(figure='masks', image=i, model='main', value=f'dpaf_{sname}_mean_on_symphysis',
                                       number=round(float(a[pg].mean()), 4)))
        rows.append(row)
    D['mask_rows'] = rows
    say(f'  masks and attention done ({time.time() - t:.0f} s)')

    # ---------------- encoder: share of the Mamba branch at each stage (DescentNet)
    t = time.time()
    enc_samples = [c[0] for c in chosen] + [by_id[LANDMARK_ROWS[0][0]]]
    enc_labels = [c[1] for c in chosen] + ['IUGC 2025\n(held out)']
    b = batch(enc_samples)
    store, hooks, patched = {}, [], []
    for sname in ('enc1', 'enc2', 'enc3', 'enc4'):
        blk = getattr(net, sname, None)
        if blk is None or not hasattr(blk, '_mamba_forward'):
            continue
        hooks.append(blk.cnn.register_forward_hook(lambda _m, _i, out, sname=sname: store.__setitem__(sname + '_cnn', out.detach())))
        orig = blk._mamba_forward

        def wrapped(x, pixel_sizes=None, orig=orig, sname=sname):
            y = orig(x, pixel_sizes=pixel_sizes)
            store[sname + '_ssm'] = y.detach()
            return y
        patched.append(blk)
        blk._mamba_forward = wrapped
    try:
        with torch.no_grad():
            caller('main', b)(net)
    finally:
        for h in hooks:
            h.remove()
        for blk in patched:
            del blk._mamba_forward
    rows = []
    for k, (s, lab) in enumerate(zip(enc_samples, enc_labels)):
        row = dict(label=lab, image=b['image'][k, 0].numpy(), share={}, share_mean={})
        for sname in ('enc1', 'enc2', 'enc3', 'enc4'):
            if sname + '_cnn' not in store:
                continue
            cnn = store[sname + '_cnn'][k]
            ssm = store[sname + '_ssm'][k]
            sh = (ssm.norm(dim=0) / cnn.norm(dim=0).clamp(min=1e-6)).cpu().numpy().astype(np.float32)
            tot = float(ssm.norm() / cnn.norm().clamp(min=1e-6))
            row['share'][sname] = sh
            row['share_mean'][sname] = tot
            values.append(dict(figure='encoder', image=lab.split('\n')[0], model='main', value=f'{sname}_mamba_over_cnn_norm',
                               number=round(tot, 4)))
        rows.append(row)
    D['enc_rows'] = rows
    say(f'  encoder maps done ({time.time() - t:.0f} s)')
    return D


# ================================================================== saving and redrawing
def save_npz(D, path):
    import numpy as np
    np.savez_compressed(path, maps=np.array([D], dtype=object))


def load_npz(path):
    import numpy as np
    return np.load(path, allow_pickle=True)['maps'][0]


def draw_all(D, outdir, status):
    for name, fn, key in (('fig_maps_landmarks', draw_landmarks, 'lmk_rows'), ('fig_maps_masks', draw_masks, 'mask_rows'),
                          ('fig_maps_encoder', draw_encoder, 'enc_rows')):
        if key not in D:
            status[name] = 'not computed'
            continue
        try:
            fn(D, os.path.join(outdir, name))
            status[name] = 'done'
            say(f'{name} drawn')
        except Exception as e:
            traceback.print_exc()
            status[name] = f'FAILED: {e}'


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--redraw':
        D = load_npz(sys.argv[2])
        status = {}
        draw_all(D, os.path.dirname(os.path.abspath(sys.argv[2])), status)
        print(status)
        return
    os.makedirs(S8, exist_ok=True)
    log = open(os.path.join(S8, 'step8.log'), 'a', encoding='utf-8')
    sys.stdout, sys.stderr = Tee(sys.__stdout__, log), Tee(sys.__stderr__, log)
    say(f'\n===== step8.py {VERSION}, started {dt.datetime.now():%Y-%m-%d %H:%M} =====')
    t_all = time.time()
    status = {}
    values = []
    try:
        try:
            import step5 as S
        except Exception as e:
            raise SystemExit(f'step5.py must sit next to this file ({HERE}): {e}')
        state = {'status': {}}
        torch = S.bootstrap(state)
        inv_path = os.path.join(S.S5, 'checkpoints.json')
        inv = json.load(open(inv_path)) if os.path.exists(inv_path) else {}
        paths = {m: inv.get(m, {}).get('path', '') for m, _ in MODELS}
        for m, p in paths.items():
            say(f'  {m:12s} {"ok  " + p if p and os.path.exists(p) else "MISSING"}')
        if not paths['main'] or not os.path.exists(paths['main']):
            raise SystemExit('no DescentNet checkpoint in step 5\'s list; run step 5 first')
        ctx = S.get_ctx(state)
        iugc = S.get_iugc(state)
        models = {}
        for m, _ in MODELS:
            if paths[m] and os.path.exists(paths[m]):
                mm, kw, use_label, miss, unexp = S.load_model(state, m, paths[m])
                if miss or unexp:
                    say(f'  {m}: {len(miss)} missing / {len(unexp)} unexpected weights; skipped')
                    continue
                models[m] = (mm, kw, use_label)
        D = compute(S, state, models, ctx, iugc, values)
        save_npz(D, os.path.join(S8, 'maps.npz'))
        status['compute'] = 'done'
        draw_all(D, S8, status)
    except BaseException as e:
        traceback.print_exc()
        status['compute'] = status.get('compute') or f'FAILED: {e}'
    with open(os.path.join(S8, 'values_maps.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['figure', 'image', 'model', 'value', 'number'])
        w.writeheader()
        w.writerows(values)
    say(f'\nstatus: {status}; {(time.time() - t_all) / 60:.1f} min')
    sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    log.close()
    os.makedirs(os.path.dirname(PACK), exist_ok=True)
    tmp = PACK + '.tmp'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(S8)):
            z.write(os.path.join(S8, f), os.path.join('step8', f))
    os.replace(tmp, PACK)
    print(f'PACKED: {PACK} ({os.path.getsize(PACK) / 1e6:.1f} MB).')
    print('ALL DONE' if all(v == 'done' for v in status.values()) else 'SOME PARTS FAILED')
    if any(v != 'done' for v in status.values()):
        sys.exit(1)


if __name__ == '__main__':
    main()
