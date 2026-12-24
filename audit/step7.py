#!/usr/bin/env python3
"""DescentNet step 7: the qualitative figures of the paper.

Nothing is trained. The script loads the data and the four checkpoints that step 5 already found
(DescentNet, A4, DTNet, PHD-Net), runs them on a handful of chosen images and draws three figures:

  fig_qual_landmarks  three held-out IUGC 2025 images (typical, DescentNet better than the baselines, DescentNet fails):
                      true and predicted points and AoP lines of DescentNet, A4, DTNet and PHD-Net
  fig_qual_masks      three in-split images: the truth (head and symphysis), the masks of DescentNet, A4 and DTNet,
                      and DescentNet with its decoder Mamba or its DPAF attention switched off
  fig_qual_twins      five in-split test images next to their closest training image

The images were chosen from the stored results (ids below), so the run takes only the 5 to 15 minutes
the earlier code needs to load the datasets, plus about a minute.

Needs:  step5.py in the same folder as this file (its helpers load data and models the same way),
        and step 5's checkpoint list in $DESCENTNET_WORK/out/step5/checkpoints.json.
Run:    python audit/step7.py
Output: $DESCENTNET_WORK/out/step7.zip (PDF and PNG of each figure, the values drawn, and a log)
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
S7 = os.path.join(WORK, 'out', 'step7')
PACK = os.path.join(WORK, 'out', 'step7.zip')

# ---------------------------------------------------------------------------- chosen images (from stored results)
# held-out IUGC 2025 test ids; absolute AoP error (deg) of DescentNet / A4 / DTNet / PHD-Net from step 5
LANDMARK_ROWS = [('4_286', 'typical', 'errors close to each model\'s median'),
                 ('4_271', 'DescentNet better', 'DescentNet 0.4°, baselines 6 to 9°'),
                 ('4_351', 'DescentNet fails', 'DescentNet 44.7°, A4 2.9°')]
# in-split test images: (dataset, id, row label)
MASK_ROWS = [('JNU-IFM', '20191208T170945_719', 'JNU-IFM: DescentNet misses the symphysis'),
             ('PSFHS', '04831', 'PSFHS'),
             ('MF-Video', 'test_32_42', 'MF-Video')]
# in-split test image and its closest training image (data/ paths relative to $DESCENTNET_WORK, cache/ paths to the repository), correlation of thumbnails
TWIN_PAIRS = [('JNU-IFM test', 'data/JNU_IFM_dataset/image/20191129T105514_739.png',
               'MF-Video train', 'cache/mfv_frames_train/20191129T105514I9_000099.png', 0.9904),
              ('PSFHS test', 'data/PSFHS_10969427/PSFHS/PSFHS/image_mha/05076.mha',
               'JNU-IFM train', 'data/JNU_IFM_dataset/image/20191220T113126_409.png', 0.9937),
              ('MF-Video test', 'cache/mfv_frames_val/test_25_70.png',
               'PSFHS train', 'data/PSFHS_10969427/PSFHS/PSFHS/image_mha/04891.mha', 0.9917),
              ('IUGC 2025 labelled', 'data/IUGC_Ultrasound_Dataset/Dataset/Training/Labeled cases/3_84.jpg',
               'MF-Video test', 'cache/mfv_frames_test/202107271956422006390I2.png', 1.0000),
              ('JNU-IFM test', 'data/JNU_IFM_dataset/image/20191129T105514_299.png',
               'MF-Video train', 'cache/mfv_frames_train/20191129T105514I2_000009.png', 0.9641)]
MODELS = [('main', 'DescentNet'), ('abl_A4', 'A4 (fully conv.)'), ('joint_dtnet', 'DTNet'), ('lmk_phdnet', 'PHD-Net')]

# ---------------------------------------------------------------------------- style (same as step 8)
FULL = 6.875
DN, A4C, INK, MID = '#C8102E', '#1F5FA8', '#1E1E1E', '#5B6670'
MCOL = {'main': '#E8213B', 'abl_A4': '#3D8BFF', 'joint_dtnet': '#FFB000', 'lmk_phdnet': '#36C46F'}
TRUTH = '#FFFFFF'
PS_COL, FH_COL = '#FFD23F', '#FFFFFF'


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


# ============================================================================ drawing (plain numpy in, files out)
def aop_deg(p1, p2, fh):
    v1 = (p1[0] - p2[0], p1[1] - p2[1])
    v2 = (fh[0] - p2[0], fh[1] - p2[1])
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        return float('nan')
    c = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(c))


def crop_box(points, size=256, margin=26, minside=110):
    """square box (x0, y0, side) around the given points, inside the image"""
    import numpy as np
    p = np.asarray(points, float)
    x0, y0 = p.min(0) - margin
    x1, y1 = p.max(0) + margin
    side = max(x1 - x0, y1 - y0, minside)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = min(side, size)
    x0 = min(max(cx - side / 2, 0), size - side)
    y0 = min(max(cy - side / 2, 0), size - side)
    return x0, y0, side


def draw_landmarks(rows, out_base):
    """rows: list of dict(label, note, image (256x256 float), gt (4x2), gv (4 bool), preds {model: 4x2})"""
    plt = style()
    import numpy as np
    nr, nc = len(rows), len(MODELS)
    cell = 1.58
    fig = plt.figure(figsize=(FULL, 0.28 + nr * cell + 0.05))
    left = 0.36
    w = (FULL - left - 0.05) / nc
    H = fig.get_figheight()
    for r, row in enumerate(rows):
        gt, gv = row['gt'], row['gv']
        pts = [gt[k] for k in (0, 1, 3) if gv[k]]
        for m, _ in MODELS:
            if m in row['preds']:
                pts += [row['preds'][m][k] for k in (0, 1, 3)]
        x0, y0, side = crop_box(pts)
        a_true = aop_deg(gt[0], gt[1], gt[3]) if gv[0] and gv[1] and gv[3] else float('nan')
        for c, (m, name) in enumerate(MODELS):
            ax = fig.add_axes([(left + c * w + 0.02) / FULL, (H - 0.28 - (r + 1) * cell + 0.03) / H,
                               (w - 0.04) / FULL, (cell - 0.06) / H])
            ax.imshow(row['image'], cmap='gray', vmin=0, vmax=1, interpolation='lanczos')
            ax.set_xlim(x0, x0 + side)
            ax.set_ylim(y0 + side, y0)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            # truth: rings and dashed AoP lines
            if gv[0] and gv[1] and gv[3]:
                ax.plot([gt[1][0], gt[0][0]], [gt[1][1], gt[0][1]], color=TRUTH, lw=0.8, ls=(0, (2, 1.5)))
                ax.plot([gt[1][0], gt[3][0]], [gt[1][1], gt[3][1]], color=TRUTH, lw=0.8, ls=(0, (2, 1.5)))
            for k in (0, 1, 3):
                if gv[k]:
                    ax.plot(*gt[k], 'o', ms=5, mfc='none', mec=TRUTH, mew=0.9)
            p = row['preds'].get(m)
            if p is None:
                ax.text(0.5, 0.5, 'no checkpoint', transform=ax.transAxes, ha='center', color='white', fontsize=6)
                continue
            col = MCOL[m]
            ax.plot([p[1][0], p[0][0]], [p[1][1], p[0][1]], color=col, lw=1.1)
            ax.plot([p[1][0], p[3][0]], [p[1][1], p[3][1]], color=col, lw=1.1)
            for k in (0, 1, 3):
                ax.plot(*p[k], marker='+', ms=6, color=col, mew=1.3)
            a_pred = aop_deg(p[0], p[1], p[3])
            err = a_pred - a_true
            ax.text(0.03, 0.03, f'AoP error {err:+.1f}°', transform=ax.transAxes, fontsize=6, color='white',
                    ha='left', va='bottom', bbox=dict(boxstyle='round,pad=0.25', fc='black', ec='none', alpha=0.6))
            row.setdefault('errors', {})[m] = err
            if r == 0:
                ax.set_title(name, color=col if m != 'main' else DN, fontweight='bold')
        fig.text(0.04 / FULL, (H - 0.28 - (r + 0.5) * cell) / H, f'{row["label"]}\n({row["id"]}, true\nAoP {a_true:.1f}°)',
                 rotation=90, ha='left', va='center', fontsize=6.3, color=INK, linespacing=1.1)
        row['aop_true'] = a_true
    fig.savefig(out_base + '.pdf')
    fig.savefig(out_base + '.png', dpi=300)
    plt.close(fig)


def outline(mask):
    import numpy as np
    m = mask.astype(bool)
    e = m.copy()
    e[1:, :] &= m[:-1, :]
    e[:-1, :] &= m[1:, :]
    e[:, 1:] &= m[:, :-1]
    e[:, :-1] &= m[:, 1:]
    return m & ~e


def dice(a, b):
    import numpy as np
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else float('nan')


def draw_masks(rows, columns, out_base):
    """rows: dict(label, image, truth (merged), ps, fh (or None), preds {column key: mask})"""
    plt = style()
    import numpy as np
    from matplotlib.colors import ListedColormap
    nr, nc = len(rows), len(columns) + 1
    cell = (FULL - 0.32) / nc
    fig = plt.figure(figsize=(FULL, 0.3 + nr * cell + 0.05))
    H = fig.get_figheight()
    for r, row in enumerate(rows):
        for c in range(nc):
            ax = fig.add_axes([(0.3 + c * cell + 0.015) / FULL, (H - 0.3 - (r + 1) * cell + 0.015) / H,
                               (cell - 0.03) / FULL, (cell - 0.03) / H])
            ax.imshow(row['image'], cmap='gray', vmin=0, vmax=1, interpolation='lanczos')
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if c == 0:
                if row.get('ps') is not None:
                    for msk, col in ((row['fh'], FH_COL), (row['ps'], PS_COL)):
                        ov = np.zeros(msk.shape + (4,))
                        ov[outline(msk)] = matplotlib_rgba(col, 1.0)
                        ov[msk.astype(bool) & ~outline(msk)] = matplotlib_rgba(col, 0.22)
                        ax.imshow(ov, interpolation='nearest')
                else:
                    ov = np.zeros(row['truth'].shape + (4,))
                    ov[outline(row['truth'])] = matplotlib_rgba(TRUTH, 1.0)
                    ax.imshow(ov, interpolation='nearest')
                if r == 0:
                    ax.set_title('image and truth', fontweight='bold')
                continue
            key, name, col = columns[c - 1]
            pm = row['preds'].get(key)
            if pm is None:
                ax.text(0.5, 0.5, 'no checkpoint', transform=ax.transAxes, ha='center', color='white', fontsize=6)
                continue
            ov = np.zeros(pm.shape + (4,))
            ov[pm.astype(bool)] = matplotlib_rgba(col, 0.38)
            ov[outline(pm)] = matplotlib_rgba(col, 1.0)
            ov[outline(row['truth'])] = matplotlib_rgba(TRUTH, 0.9)
            ax.imshow(ov, interpolation='nearest')
            d = dice(pm, row['truth'])
            txt = f'Dice {d:.3f}'
            if row.get('ps') is not None and row['ps'].sum() > 0:
                cov = (pm.astype(bool) & row['ps'].astype(bool)).sum() / row['ps'].sum()
                txt += f'\nsymphysis {cov:.0%}'
                row.setdefault('coverage', {})[key] = cov
            row.setdefault('dice', {})[key] = d
            ax.text(0.03, 0.03, txt, transform=ax.transAxes, fontsize=5.6, color='white', ha='left', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.25', fc='black', ec='none', alpha=0.6), linespacing=1.1)
            if r == 0:
                ax.set_title(name, fontweight='bold', color=DN if key.startswith('main') else INK)
        fig.text(0.05 / FULL, (H - 0.3 - (r + 0.5) * cell) / H, row['label'], rotation=90, ha='left', va='center',
                 fontsize=6.3, color=INK)
    fig.savefig(out_base + '.pdf')
    fig.savefig(out_base + '.png', dpi=300)
    plt.close(fig)


def matplotlib_rgba(hexcol, alpha):
    from matplotlib.colors import to_rgba
    r, g, b, _ = to_rgba(hexcol)
    return (r, g, b, alpha)


def draw_twins(pairs, out_base):
    """pairs: list of dict(top_name, top (image), bottom_name, bottom (image), r)"""
    plt = style()
    nc = len(pairs)
    cell = (FULL - 0.1) / nc
    fig = plt.figure(figsize=(FULL, 2 * cell + 0.55))
    H = fig.get_figheight()
    for c, p in enumerate(pairs):
        for r, (im, name) in enumerate(((p['top'], p['top_name']), (p['bottom'], p['bottom_name']))):
            ax = fig.add_axes([(0.05 + c * cell + 0.03) / FULL, (H - 0.22 - (r + 1) * cell - 0.12 * r) / H,
                               (cell - 0.06) / FULL, (cell - 0.06) / H])
            if im is None:
                ax.text(0.5, 0.5, 'image not found', ha='center', va='center', fontsize=6, transform=ax.transAxes)
            else:
                ax.imshow(im, cmap='gray', vmin=0, vmax=1, interpolation='lanczos', aspect='auto')
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_xlabel(name, fontsize=6.3, labelpad=2)
            if r == 0:
                kind = 'twin' if p['r'] >= 0.99 else 'near-copy'
                ax.set_title(f'{kind}, r = {p["r"]:.3f}', fontweight='bold', color=DN if p['r'] >= 0.99 else MID)
    fig.text(0.05 / FULL, (H - 0.22 - cell / 2) / H, 'test', rotation=90, ha='left', va='center', fontsize=6.3)
    fig.text(0.05 / FULL, (H - 0.34 - 1.5 * cell) / H, 'training', rotation=90, ha='left', va='center', fontsize=6.3)
    fig.savefig(out_base + '.pdf')
    fig.savefig(out_base + '.png', dpi=300)
    plt.close(fig)


# ============================================================================ data
def read_gray(path):
    """grey image in [0, 1], any size; png/jpg with PIL, mha/nii/nrrd with SimpleITK"""
    import numpy as np
    if path.lower().endswith(('.mha', '.mhd', '.nii', '.nii.gz', '.nrrd')):
        import SimpleITK as sitk
        a = sitk.GetArrayFromImage(sitk.ReadImage(path)).astype(np.float32)
        if a.ndim == 3:
            a = a[a.shape[0] // 2] if a.shape[-1] not in (3, 4) else a[..., :3].mean(-1)
        lo, hi = float(a.min()), float(a.max())
        return (a - lo) / (hi - lo) if hi > lo else a * 0
    from PIL import Image
    return np.asarray(Image.open(path).convert('L'), dtype=np.float32) / 255.0


def structure_masks(seg_path, size=256):
    """(symphysis, head) masks at size x size from a release's own label file, or (None, None)"""
    import numpy as np
    from PIL import Image
    if not seg_path or not os.path.exists(seg_path):
        return None, None
    if seg_path.lower().endswith(('.mha', '.mhd', '.nii', '.nii.gz', '.nrrd')):
        import SimpleITK as sitk
        a = sitk.GetArrayFromImage(sitk.ReadImage(seg_path))
        if a.ndim == 3:
            a = a[a.shape[0] // 2]
        ps, fh = a == 1, a == 2                         # PSFHS: 1 symphysis, 2 head
    else:
        im = Image.open(seg_path)
        a = np.asarray(im)
        if a.ndim == 3:                                 # JNU-IFM enhance_mask: red symphysis, green head
            ps = (a[..., 0] > 127) & (a[..., 1] < 128)
            fh = a[..., 1] > 127
        else:                                           # JNU-IFM / MF-Video grey masks: 7 symphysis, 8 head
            ps, fh = a == 7, a == 8
    if ps.sum() == 0 and fh.sum() == 0:
        return None, None
    rs = lambda m: np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((size, size), Image.NEAREST)) > 127
    return rs(ps), rs(fh)


def main():
    os.makedirs(S7, exist_ok=True)
    log = open(os.path.join(S7, 'step7.log'), 'a', encoding='utf-8')
    sys.stdout, sys.stderr = Tee(sys.__stdout__, log), Tee(sys.__stderr__, log)
    say(f'\n===== step7.py {VERSION}, started {dt.datetime.now():%Y-%m-%d %H:%M} =====')
    t_all = time.time()
    status = {}
    try:
        import step5 as S
    except Exception as e:
        raise SystemExit(f'step5.py must sit next to this file ({HERE}): {e}')
    state = {'status': {}}
    torch = S.bootstrap(state)
    import numpy as np
    inv_path = os.path.join(S.S5, 'checkpoints.json')
    inv = json.load(open(inv_path)) if os.path.exists(inv_path) else {}
    paths = {m: inv.get(m, {}).get('path', '') for m, _ in MODELS}
    for m, p in paths.items():
        say(f'  {m:12s} {"ok  " + p if p and os.path.exists(p) else "MISSING"}')
    if not paths['main'] or not os.path.exists(paths['main']):
        raise SystemExit('no DescentNet checkpoint in step 5\'s list; run step 5 first')
    ctx = S.get_ctx(state)
    iugc = S.get_iugc(state)
    from torch.utils.data import DataLoader
    from descentnet.data import DNDataset
    from descentnet.losses import soft_argmax
    models = {}
    for m, _ in MODELS:
        if paths[m] and os.path.exists(paths[m]):
            mm, kw, use_label, miss, unexp = S.load_model(state, m, paths[m])
            if miss or unexp:
                say(f'  {m}: {len(miss)} missing / {len(unexp)} unexpected weights; skipped')
                continue
            models[m] = (mm, kw, use_label)

    def run(m, samples, probe_name=None):
        mm, kw, use_label = models[m]
        loader = DataLoader(DNDataset(samples, augment=False), batch_size=len(samples), shuffle=False, num_workers=0)
        b = next(iter(loader))
        with torch.no_grad():
            if probe_name:
                with S.probe(torch, mm, probe_name):
                    o = mm(b['image'], b['domain'] if use_label else None, b['pixel_size'], **kw)
            else:
                o = mm(b['image'], b['domain'] if use_label else None, b['pixel_size'], **kw)
        hm = o.get('heatmaps_tp')
        pred = (soft_argmax(hm) * (256.0 / hm.shape[-1])).cpu().numpy() if hm is not None else None
        mask = (o['mask'][:, 0].cpu().numpy() > 0.5) if o.get('mask') is not None else None
        return b, pred, mask

    values = []
    # ---------------- figure 1: landmarks on held-out images
    try:
        by_id = {S.sample_id(s, i): s for i, s in enumerate(iugc)}
        chosen = [(by_id.get(i), i, lab, note) for i, lab, note in LANDMARK_ROWS]
        miss = [i for s, i, _, _ in chosen if s is None]
        if miss:
            raise SystemExit(f'held-out ids not found: {miss}')
        samples = [c[0] for c in chosen]
        rows = [dict(id=i, label=lab, note=note, preds={}) for _, i, lab, note in chosen]
        for m, _ in MODELS:
            if m not in models:
                continue
            b, pred, _ = run(m, samples)
            for k, row in enumerate(rows):
                row['image'] = b['image'][k, 0].numpy()
                row['gt'] = b['lmk_tp'][k].numpy()
                row['gv'] = b['lmk_tp_valid'][k].numpy().astype(bool)
                row['preds'][m] = pred[k]
        draw_landmarks(rows, os.path.join(S7, 'fig_qual_landmarks'))
        for row in rows:
            for m, e in row.get('errors', {}).items():
                values.append(dict(figure='landmarks', image=row['id'], model=m, value='aop_error_deg', number=round(e, 3)))
        status['landmarks'] = 'done'
        say('fig_qual_landmarks drawn')
    except BaseException as e:
        traceback.print_exc()
        status['landmarks'] = f'FAILED: {e}'
    # ---------------- figure 2: masks, three models and two probes
    try:
        te = ctx['te']
        by_key = {(s.get('dataset'), S.sample_id(s, i)): s for i, s in enumerate(te)}
        chosen = [(by_key.get((ds, i)), ds, i, lab) for ds, i, lab in MASK_ROWS]
        miss = [(ds, i) for s, ds, i, _ in chosen if s is None]
        if miss:
            raise SystemExit(f'in-split ids not found: {miss}')
        samples = [c[0] for c in chosen]
        rows = [dict(id=i, label=lab, preds={}) for _, ds, i, lab in chosen]
        cols = [('main', 'DescentNet', DN), ('abl_A4', 'A4', A4C), ('joint_dtnet', 'DTNet', '#D98E04'),
                ('main|dec_mamba_off', 'DescentNet, decoder\nMamba off', '#8E6BBE'),
                ('main|dpaf_attention_off', 'DescentNet, DPAF\nattention off', '#8E6BBE')]
        for key, _, _ in cols:
            m, _, pr = key.partition('|')
            if m not in models:
                continue
            b, _, mask = run(m, samples, pr or None)
            for k, row in enumerate(rows):
                row['image'] = b['image'][k, 0].numpy()
                row['truth'] = b['mask'][k, 0].numpy() > 0.5
                row['preds'][key] = mask[k]
        for row, s in zip(rows, samples):
            ps, fh = structure_masks(s.get('segmentation_path') or s.get('mask_path'))
            row['ps'], row['fh'] = ps, fh
            if ps is None:
                say(f'  {row["id"]}: could not split the truth into head and symphysis; drawing the merged outline')
        draw_masks(rows, cols, os.path.join(S7, 'fig_qual_masks'))
        for row in rows:
            for k, d in row.get('dice', {}).items():
                values.append(dict(figure='masks', image=row['id'], model=k, value='dice', number=round(d, 4)))
            for k, c in row.get('coverage', {}).items():
                values.append(dict(figure='masks', image=row['id'], model=k, value='symphysis_coverage', number=round(c, 4)))
        status['masks'] = 'done'
        say('fig_qual_masks drawn')
    except BaseException as e:
        traceback.print_exc()
        status['masks'] = f'FAILED: {e}'
    # ---------------- figure 3: twins
    try:
        pairs = []
        for tn, tp, bn, bp, r in TWIN_PAIRS:
            ims = []
            for p in (tp, bp):
                full = os.path.join(REPO if p.startswith('cache/') else WORK, p)
                try:
                    ims.append(read_gray(full) if os.path.exists(full) else None)
                except Exception as e:
                    say(f'  could not read {p}: {e}')
                    ims.append(None)
                if ims[-1] is None:
                    say(f'  not found: {p}')
            pairs.append(dict(top_name=tn, top=ims[0], bottom_name=bn, bottom=ims[1], r=r))
            values.append(dict(figure='twins', image=os.path.basename(tp), model=os.path.basename(bp), value='r', number=r))
        draw_twins(pairs, os.path.join(S7, 'fig_qual_twins'))
        status['twins'] = 'done'
        say('fig_qual_twins drawn')
    except BaseException as e:
        traceback.print_exc()
        status['twins'] = f'FAILED: {e}'
    with open(os.path.join(S7, 'values_drawn.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['figure', 'image', 'model', 'value', 'number'])
        w.writeheader()
        w.writerows(values)
    say(f'\nstatus: {status}; {(time.time() - t_all) / 60:.1f} min')
    sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    log.close()
    os.makedirs(os.path.dirname(PACK), exist_ok=True)
    tmp = PACK + '.tmp'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(S7)):
            z.write(os.path.join(S7, f), os.path.join('step7', f))
    os.replace(tmp, PACK)
    print(f'PACKED: {PACK} ({os.path.getsize(PACK) / 1e6:.1f} MB).')
    print('ALL DONE' if all(v == 'done' for v in status.values()) else 'SOME PARTS FAILED')
    if any(v != 'done' for v in status.values()):
        sys.exit(1)


if __name__ == '__main__':
    main()
