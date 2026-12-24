#!/usr/bin/env python3
"""DescentNet step 10: the last set of CPU-only analyses for the paper.

Nothing is trained and no GPU is needed. Models: the four checkpoints that step 5 found
(DescentNet, A4, DTNet-style, PHD-Net-style). Every part saves its own files as soon as it finishes; if the run is
stopped (Ctrl-C), whatever is finished is still packed into the zip.

  A  decoders and heatmap uncertainty, 501 held-out IUGC 2025 images, four models
     - the trained decoder (soft-argmax over the whole heatmap), the plain argmax, and a local soft-argmax that
       only averages within 8, 16 or 24 px of the heatmap peak (no retraining): per-image points, landmark errors, AoP
     - per landmark: heatmap spread (px), mass within 16 px of the peak, height of the second peak
     - all heatmaps (float16) so that other decoders can be tried later without the models
  E  CPU timing of the four models on this computer (3 warm-up passes, 15 timed passes, batch 1)
  D  random galleries (not hand-picked): 12 held-out images with DescentNet and A4 landmarks and AoP,
     12 in-split images with DescentNet and A4 masks
  B  robustness: 80 held-out images, six image changes at two strengths (noise, speckle, blur, lower resolution,
     lower contrast, zoom), four models; for DescentNet also zoom with the matching spacing input (tests D-RAS)
  C  mask threshold: in-split test images with masks, DescentNet, A4 and DTNet-style, thresholds 0.1 to 0.9:
     merged Dice, symphysis coverage and misses, head coverage, predicted area outside the truth
  F  flip test-time augmentation for landmarks: each held-out image also run mirrored, points mirrored back and
     averaged, with the trained decoder and with the local 16 px decoder (last, so it can be stopped if short of time)

Needs:  step5.py in the same folder as this file, and step 5's checkpoint list
        ($DESCENTNET_WORK/out/step5/checkpoints.json).
Run:    python audit/step10.py
Output: $DESCENTNET_WORK/out/step10.zip
Time:   about 70 min on a MacBook Air (A and E about 15 min, B about 20 min, C about 15 min, F about 12 min).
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
import platform  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import zipfile  # noqa: E402

VERSION = '2026-12-07'
HOME = os.path.expanduser('~')
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root: src/, configs/, runs/, cache/
WORK = os.environ.get('DESCENTNET_WORK', os.path.join(HOME, 'descentnet_work'))  # data/ and out/
S10 = os.path.join(WORK, 'out', 'step10')
PACK = os.path.join(WORK, 'out', 'step10.zip')

MODELS = [('main', 'DescentNet'), ('abl_A4', 'A4'), ('joint_dtnet', 'DTNet-style'), ('lmk_phdnet', 'PHD-Net-style')]
STORED_AOP_MAE = {'main': 5.106, 'abl_A4': 4.794, 'joint_dtnet': 4.971, 'lmk_phdnet': 5.452}   # step 5, held out
LMK = [(0, 'PS1'), (1, 'PS2'), (3, 'FH2')]
LOCAL_RADII = (8, 16, 24)          # px on the 256 grid
BATCH = 8
SHOWN = ['4_286', '4_271', '4_351']
N_ROBUST = 80
CORRUPTIONS = [('noise', 0.06), ('noise', 0.12), ('speckle', 0.2), ('speckle', 0.4), ('blur', 1.5), ('blur', 3.0),
               ('lowres', 2), ('lowres', 4), ('contrast', 0.6), ('contrast', 0.3), ('zoom', 0.8), ('zoom', 1.25)]
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MASK_MODELS = ['main', 'abl_A4', 'joint_dtnet']

FULL = 6.875
DN, A4C, INK, TRUTH = '#C8102E', '#1F5FA8', '#1E1E1E', '#FFFFFF'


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


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ geometry and heatmaps (numpy)
def aop_deg(p1, p2, fh):
    import numpy as np
    v1, v2 = p1 - p2, fh - p2
    c = (v1 * v2).sum(-1) / np.maximum(np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1), 1e-9)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def decode_all(prob):
    """prob: (N, K, h, w) softmax heatmaps -> {decoder: (N, K, 2) points on the 256 grid}, and stats"""
    import numpy as np
    N, K, h, w = prob.shape
    s = 256.0 / h
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    out = {'soft-argmax (trained)': np.stack([(prob * xs).sum((2, 3)), (prob * ys).sum((2, 3))], -1) * s}
    am = prob.reshape(N, K, -1).argmax(-1)
    iy, ix = np.divmod(am, w)
    out['argmax'] = np.stack([ix, iy], -1).astype(np.float64) * s
    d2 = (xs[None, None] - ix[..., None, None]) ** 2 + (ys[None, None] - iy[..., None, None]) ** 2
    for R in LOCAL_RADII:
        pw = prob * (d2 <= (R / s) ** 2)
        pw = pw / np.maximum(pw.sum((2, 3), keepdims=True), 1e-12)
        out[f'local soft-argmax {R} px'] = np.stack([(pw * xs).sum((2, 3)), (pw * ys).sum((2, 3))], -1) * s
    g = out['soft-argmax (trained)'] / s
    spread = np.sqrt(np.maximum((prob * ((xs[None, None] - g[..., 0, None, None]) ** 2 +
                                         (ys[None, None] - g[..., 1, None, None]) ** 2)).sum((2, 3)), 0)) * s
    mass16 = (prob * (d2 <= (16 / s) ** 2)).sum((2, 3))
    pmax = prob.reshape(N, K, -1).max(-1)
    second = (prob * (d2 > (24 / s) ** 2)).reshape(N, K, -1).max(-1) / np.maximum(pmax, 1e-12)
    return out, dict(spread_px=spread, mass_within_16px=mass16, second_peak_ratio=second)


# ------------------------------------------------------------------ image changes (torch, images in [0, 1])
def corrupt(torch, x, kind, level, seed):
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(seed)
    if kind == 'noise':
        return (x + level * torch.randn(x.shape, generator=g)).clamp(0, 1)
    if kind == 'speckle':
        return (x * (1 + level * torch.randn(x.shape, generator=g))).clamp(0, 1)
    if kind == 'blur':
        r = int(math.ceil(3 * level))
        t = torch.arange(-r, r + 1, dtype=torch.float32)
        k = torch.exp(-t ** 2 / (2 * level ** 2))
        k = k / k.sum()
        y = F.conv2d(F.pad(x, (r, r, 0, 0), mode='reflect'), k.view(1, 1, 1, -1))
        return F.conv2d(F.pad(y, (0, 0, r, r), mode='reflect'), k.view(1, 1, -1, 1))
    if kind == 'lowres':
        y = F.interpolate(x, size=(256 // level, 256 // level), mode='area')
        return F.interpolate(y, size=(256, 256), mode='bilinear', align_corners=False).clamp(0, 1)
    if kind == 'contrast':
        mu = x.mean(dim=(2, 3), keepdim=True)
        return (mu + level * (x - mu)).clamp(0, 1)
    if kind == 'zoom':
        theta = torch.tensor([[1.0 / level, 0, 0], [0, 1.0 / level, 0]], dtype=torch.float32).unsqueeze(0).repeat(x.shape[0], 1, 1)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        return F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    raise ValueError(kind)


# ------------------------------------------------------------------ masks of the two structures (as step 7 and 8)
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


def outline(mask):
    m = mask.astype(bool)
    e = m.copy()
    e[1:, :] &= m[:-1, :]
    e[:-1, :] &= m[1:, :]
    e[:, 1:] &= m[:, :-1]
    e[:, :-1] &= m[:, 1:]
    return m & ~e


# ------------------------------------------------------------------ running models
class Runner:
    def __init__(self, S, state, models):
        self.S, self.state, self.models = S, state, models
        self.torch = state['torch']

    def batch_all(self, samples):
        from torch.utils.data import DataLoader
        from descentnet.data import DNDataset
        out = {}
        for b in DataLoader(DNDataset(samples, augment=False), batch_size=64, shuffle=False, num_workers=0):
            for k, v in b.items():
                if hasattr(v, 'shape'):
                    out.setdefault(k, []).append(v)
        return {k: self.torch.cat(v) for k, v in out.items()}

    def forward(self, m, image, domain, pixel_size, want=('heatmaps_tp', 'mask')):
        net, kw, use_label = self.models[m]
        res = {k: [] for k in want}
        with self.torch.no_grad():
            for s in range(0, image.shape[0], BATCH):
                sl = slice(s, s + BATCH)
                o = net(image[sl], domain[sl] if use_label else None, pixel_size[sl], **kw)
                for k in want:
                    if o.get(k) is not None:
                        res[k].append(o[k].float())
        return {k: (self.torch.cat(v) if v else None) for k, v in res.items()}


# ------------------------------------------------------------------ part A
def part_a(R, iugc, st):
    import numpy as np
    t0 = time.time()
    torch = R.torch
    ids = [R.S.sample_id(s, i) for i, s in enumerate(iugc)]
    B = R.batch_all(iugc)
    gt, gv = B['lmk_tp'].numpy().astype(np.float64), B['lmk_tp_valid'].numpy().astype(bool)
    ok = gv[:, 0] & gv[:, 1] & gv[:, 3]
    aop_true = aop_deg(gt[:, 0], gt[:, 1], gt[:, 3])
    rows, stats, heat = [], [], {}
    for m, name in MODELS:
        if m not in R.models:
            continue
        o = R.forward(m, B['image'], B['domain'], B['pixel_size'], want=('heatmaps_tp',))
        hm = o['heatmaps_tp']
        prob = torch.softmax(hm.flatten(2), -1).view_as(hm).double().numpy()
        heat[m] = prob.astype(np.float16)
        dec, hs = decode_all(prob)
        for dname, P in dec.items():
            ap = aop_deg(P[:, 0], P[:, 1], P[:, 3])
            err = np.linalg.norm(P - gt, axis=-1)
            for i in range(len(ids)):
                if not ok[i]:
                    continue
                e = {f'err_{n}_px': float(err[i, j]) for j, n in LMK}
                rows.append(dict(model=m, id=ids[i], decoder=dname, aop_true=float(aop_true[i]), aop_pred=float(ap[i]),
                                 aop_err=float(ap[i] - aop_true[i]), mre_px=float(np.mean([err[i, j] for j, _ in LMK])), **e,
                                 **{f'{n}_{c}': float(P[i, j, k]) for j, n in LMK for k, c in ((0, 'x'), (1, 'y'))}))
        for i in range(len(ids)):
            for j, n in LMK:
                stats.append(dict(model=m, id=ids[i], landmark=n, **{k: float(v[i, j]) for k, v in hs.items()}))
        mae = np.mean([abs(r['aop_err']) for r in rows if r['model'] == m and r['decoder'] == 'soft-argmax (trained)'])
        ref = STORED_AOP_MAE.get(m)
        say(f'  A {name:14s} AoP MAE trained decoder {mae:.3f} deg'
            f' ({"matches" if ref and abs(mae - ref) < 0.01 else "CHECK: stored"} {ref}) ({time.time() - t0:.0f} s)')
        for dname in dec:
            v = [abs(r['aop_err']) for r in rows if r['model'] == m and r['decoder'] == dname]
            big = sum(x > 20 for x in v)
            say(f'      {dname:26s} AoP MAE {np.mean(v):.3f}  > 20 deg: {big}')
    write_csv(os.path.join(S10, 'A_decoders_per_image.csv'), rows)
    write_csv(os.path.join(S10, 'A_heatmap_stats.csv'), stats)
    np.savez_compressed(os.path.join(S10, 'A_heatmaps_float16.npz'), ids=np.array(ids),
                        gt=gt.astype(np.float32), gv=gv, **heat)
    st['A'] = 'done'
    return ids, B, rows


# ------------------------------------------------------------------ part E
def part_e(R, st):
    import numpy as np
    torch = R.torch
    rows = []
    chip = ''
    try:
        chip = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        pass
    x = torch.rand(1, 1, 256, 256)
    for m, name in MODELS:
        if m not in R.models:
            continue
        net, kw, use_label = R.models[m]
        d, p = torch.zeros(1, dtype=torch.long), torch.full((1,), 0.5)
        with torch.no_grad():
            for _ in range(3):
                net(x, d if use_label else None, p, **kw)
            ts = []
            for _ in range(15):
                t = time.perf_counter()
                net(x, d if use_label else None, p, **kw)
                ts.append((time.perf_counter() - t) * 1000)
        rows.append(dict(model=m, name=name, median_ms=float(np.median(ts)), q1_ms=float(np.percentile(ts, 25)),
                         q3_ms=float(np.percentile(ts, 75)), n_runs=15, threads=torch.get_num_threads(),
                         machine=platform.machine(), chip=chip, platform=platform.platform(), torch=torch.__version__))
        say(f'  E {name:14s} median {rows[-1]["median_ms"]:.0f} ms (IQR {rows[-1]["q1_ms"]:.0f} to {rows[-1]["q3_ms"]:.0f})')
    write_csv(os.path.join(S10, 'E_cpu_timing.csv'), rows)
    st['E'] = 'done'


# ------------------------------------------------------------------ part D
def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ('Liberation Sans', 'Helvetica', 'Arial', 'DejaVu Sans') if f in have), 'DejaVu Sans')
    plt.rcParams.update({'font.family': font, 'font.size': 7, 'pdf.fonttype': 42, 'axes.titlesize': 6.6})
    return plt


def crop_box(points, margin=30, minside=120):
    import numpy as np
    p = np.asarray(points, float)
    x0, y0 = p.min(0) - margin
    x1, y1 = p.max(0) + margin
    side = min(max(x1 - x0, y1 - y0, minside), 256)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return min(max(cx - side / 2, 0), 256 - side), min(max(cy - side / 2, 0), 256 - side), side


def part_d(R, ids, B, rows_a, te, st):
    import numpy as np
    plt = style()
    from matplotlib.lines import Line2D
    rng = np.random.default_rng(3)
    pred = {}
    for r in rows_a:
        if r['decoder'] == 'soft-argmax (trained)' and r['model'] in ('main', 'abl_A4'):
            pred[(r['model'], r['id'])] = (np.array([[r[f'{n}_x'], r[f'{n}_y']] for _, n in LMK]), r['aop_err'])
    cand = sorted({i for (_, i) in pred if i not in SHOWN})
    pick = list(rng.choice(cand, size=min(12, len(cand)), replace=False))
    idx = {i: k for k, i in enumerate(ids)}
    gt = B['lmk_tp'].numpy()
    vals = []
    fig, axes = plt.subplots(3, 4, figsize=(FULL, FULL * 3 / 4 + 0.3))
    for ax in axes.ravel()[len(pick):]:
        ax.axis('off')
    for ax, i in zip(axes.ravel(), pick):
        k = idx[i]
        img = B['image'][k, 0].numpy()
        g = np.array([gt[k, j] for j, _ in LMK])
        pts = [g] + [pred[(m, i)][0] for m in ('main', 'abl_A4') if (m, i) in pred]
        x0, y0, side = crop_box(np.concatenate(pts))
        ax.imshow(img, cmap='gray', vmin=0, vmax=1, extent=(-0.5, 255.5, 255.5, -0.5))
        ax.plot(g[[0, 1, 2], 0], g[[0, 1, 2], 1], ls='--', color=TRUTH, lw=0.8)
        ax.plot(g[:, 0], g[:, 1], 'o', mfc='none', mec=TRUTH, ms=4, mew=0.8)
        txt = []
        for m, col, lab in (('main', DN, 'DescentNet'), ('abl_A4', A4C, 'A4')):
            if (m, i) not in pred:
                continue
            p, e = pred[(m, i)]
            ax.plot(p[[0, 1, 2], 0], p[[0, 1, 2], 1], color=col, lw=0.9)
            ax.plot(p[:, 0], p[:, 1], 'x', color=col, ms=4, mew=1.0)
            txt.append(f'{lab} {e:+.1f}°')
            vals.append(dict(figure='gallery_landmarks', image=i, model=m, aop_error_deg=round(e, 3)))
        ax.text(0.03, 0.03, '\n'.join(txt), transform=ax.transAxes, fontsize=5.8, color='white', va='bottom',
                bbox=dict(boxstyle='round,pad=0.2', fc='black', ec='none', alpha=0.6))
        ax.set_title(i, fontsize=6.2, pad=2)
        ax.set_xlim(x0, x0 + side)
        ax.set_ylim(y0 + side, y0)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.legend(handles=[Line2D([], [], color=TRUTH, ls='--', marker='o', mfc='none', mec='#444444', label='truth'),
                        Line2D([], [], color=DN, marker='x', label='DescentNet'), Line2D([], [], color=A4C, marker='x', label='A4')],
               loc='upper center', ncol=3, frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(S10, 'D_gallery_landmarks.pdf'))
    fig.savefig(os.path.join(S10, 'D_gallery_landmarks.png'), dpi=300)
    plt.close(fig)
    # masks
    seg = [s for s in te if (s.get('segmentation_path') or s.get('mask_path'))]
    sid = [R.S.sample_id(s, i) for i, s in enumerate(seg)]
    pk = sorted(rng.choice(len(seg), size=min(12, len(seg)), replace=False).tolist())
    Bm = R.batch_all([seg[k] for k in pk])
    probs = {m: R.forward(m, Bm['image'], Bm['domain'], Bm['pixel_size'], want=('mask',))['mask'] for m in ('main', 'abl_A4')
             if m in R.models}
    fig, axes = plt.subplots(3, 4, figsize=(FULL, FULL * 3 / 4 + 0.3))
    for ax in axes.ravel()[len(pk):]:
        ax.axis('off')
    for n, ax in enumerate(axes.ravel()[:len(pk)]):
        img = Bm['image'][n, 0].numpy()
        truth = Bm['mask'][n, 0].numpy() > 0.5
        ax.imshow(img, cmap='gray', vmin=0, vmax=1)
        ov = np.zeros(truth.shape + (4,))
        ov[outline(truth)] = (1, 1, 1, 1)
        txt = []
        for m, col, lab in (('main', (0.78, 0.06, 0.18, 1), 'DescentNet'), ('abl_A4', (0.12, 0.37, 0.66, 1), 'A4')):
            if m not in probs:
                continue
            pm = probs[m][n, 0].numpy() > 0.5
            ov[outline(pm)] = col
            ds = pm.sum() + truth.sum()
            d = 2 * (pm & truth).sum() / ds if ds else float('nan')
            txt.append(f'{lab} {d:.3f}')
            vals.append(dict(figure='gallery_masks', image=sid[pk[n]], model=m, dice=round(float(d), 4)))
        ax.imshow(ov, interpolation='nearest')
        ax.text(0.03, 0.03, '\n'.join(txt), transform=ax.transAxes, fontsize=5.8, color='white', va='bottom',
                bbox=dict(boxstyle='round,pad=0.2', fc='black', ec='none', alpha=0.6))
        ax.set_title(f'{seg[pk[n]].get("dataset", "")} {sid[pk[n]]}', fontsize=5.8, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.legend(handles=[Line2D([], [], color='#444444', label='truth (white)'), Line2D([], [], color=DN, label='DescentNet'),
                        Line2D([], [], color=A4C, label='A4')], loc='upper center', ncol=3, frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(S10, 'D_gallery_masks.pdf'))
    fig.savefig(os.path.join(S10, 'D_gallery_masks.png'), dpi=300)
    plt.close(fig)
    write_csv(os.path.join(S10, 'D_gallery_values.csv'), vals)
    st['D'] = 'done'


# ------------------------------------------------------------------ part B
def part_b(R, ids, B, st):
    import numpy as np
    torch = R.torch
    t0 = time.time()
    gv = B['lmk_tp_valid'].numpy().astype(bool)
    ok = np.where(gv[:, 0] & gv[:, 1] & gv[:, 3])[0]
    rng = np.random.default_rng(2)
    sel = np.sort(rng.choice(ok, size=min(N_ROBUST, len(ok)), replace=False))
    x0 = B['image'][sel]
    gt = B['lmk_tp'].numpy()[sel].astype(np.float64)
    aop_true = aop_deg(gt[:, 0], gt[:, 1], gt[:, 3])
    dom, ps = B['domain'][sel], B['pixel_size'][sel]
    conds = [('clean', 0)] + CORRUPTIONS
    rows = []
    for ci, (kind, level) in enumerate(conds):
        x = x0 if kind == 'clean' else corrupt(torch, x0, kind, level, seed=100 + ci)
        valid = np.ones(len(sel), bool)
        if kind == 'zoom':
            gz = 127.5 + level * (gt - 127.5)
            valid = ((gz[:, [0, 1, 3]] >= 0) & (gz[:, [0, 1, 3]] <= 255)).all((1, 2))
        variants = [(m, ps, '') for m in R.models]
        if kind == 'zoom' and 'main' in R.models:
            variants.append(('main', ps / level, 'spacing adjusted'))
        for m, pin, note in variants:
            o = R.forward(m, x, dom, pin, want=('heatmaps_tp',))
            hm = o['heatmaps_tp']
            prob = torch.softmax(hm.flatten(2), -1).view_as(hm).double().numpy()
            dec, _ = decode_all(prob)
            P = dec['soft-argmax (trained)']
            if kind == 'zoom':
                P = 127.5 + (P - 127.5) / level          # back to the original image coordinates
            ap = aop_deg(P[:, 0], P[:, 1], P[:, 3])
            err = np.linalg.norm(P - gt, axis=-1)
            for k in range(len(sel)):
                if not valid[k]:
                    continue
                rows.append(dict(model=m, condition=kind, level=level, note=note, id=ids[sel[k]],
                                 mre_px=float(np.mean([err[k, j] for j, _ in LMK])), aop_true=float(aop_true[k]),
                                 aop_pred=float(ap[k]), aop_abs_err=float(abs(ap[k] - aop_true[k]))))
        msg = '  '.join(f'{m}{"*" if n else ""} {np.mean([r["aop_abs_err"] for r in rows if r["model"] == m and r["condition"] == kind and r["level"] == level and r["note"] == n]):.2f}'
                        for m, _, n in variants)
        say(f'  B {kind:8s} {level:<5} AoP MAE  {msg}  ({time.time() - t0:.0f} s)')
        write_csv(os.path.join(S10, 'B_robustness_per_image.csv'), rows)
    st['B'] = 'done'


# ------------------------------------------------------------------ part C
def part_c(R, te, st):
    import numpy as np
    t0 = time.time()
    seg = [s for s in te if (s.get('segmentation_path') or s.get('mask_path'))]
    sid = [R.S.sample_id(s, i) for i, s in enumerate(seg)]
    say(f'  C {len(seg)} in-split images with masks')
    struct = [structure_masks(s.get('segmentation_path') or s.get('mask_path')) for s in seg]
    rows = []
    for m in MASK_MODELS:
        if m not in R.models:
            continue
        for s0 in range(0, len(seg), 64):
            chunk = list(range(s0, min(s0 + 64, len(seg))))
            Bc = R.batch_all([seg[k] for k in chunk])
            prob = R.forward(m, Bc['image'], Bc['domain'], Bc['pixel_size'], want=('mask',))['mask'][:, 0].numpy()
            for n, k in enumerate(chunk):
                p = prob[n]
                truth = Bc['mask'][n, 0].numpy() > 0.5
                ps, fh = struct[k]
                base = dict(model=m, id=sid[k], dataset=seg[k].get('dataset', ''),
                            has_structures=ps is not None, ps_pixels=int(ps.sum()) if ps is not None else '',
                            p_max_on_ps=float(p[ps].max()) if ps is not None and ps.sum() else '',
                            p_mean_on_ps=float(p[ps].mean()) if ps is not None and ps.sum() else '')
                for T in THRESHOLDS:
                    pm = p > T
                    ds = pm.sum() + truth.sum()
                    rows.append(dict(base, threshold=T, dice=float(2 * (pm & truth).sum() / ds) if ds else '',
                                     ps_coverage=float((pm & ps).sum() / ps.sum()) if ps is not None and ps.sum() else '',
                                     fh_coverage=float((pm & fh).sum() / fh.sum()) if fh is not None and fh.sum() else '',
                                     outside_share=float((pm & ~truth).sum() / pm.sum()) if pm.sum() else ''))
        d5 = [r['dice'] for r in rows if r['model'] == m and r['threshold'] == 0.5 and r['dice'] != '']
        say(f'  C {m:12s} mean Dice at 0.5 (no flip TTA) {np.mean(d5):.4f}  ({time.time() - t0:.0f} s)')
        write_csv(os.path.join(S10, 'C_mask_thresholds_per_image.csv'), rows)
    st['C'] = 'done'


# ------------------------------------------------------------------ part F
def part_f(R, ids, B, st):
    import numpy as np
    torch = R.torch
    t0 = time.time()
    gt = B['lmk_tp'].numpy().astype(np.float64)
    gv = B['lmk_tp_valid'].numpy().astype(bool)
    ok = gv[:, 0] & gv[:, 1] & gv[:, 3]
    aop_true = aop_deg(gt[:, 0], gt[:, 1], gt[:, 3])
    xf = torch.flip(B['image'], dims=[3])
    rows = []
    for m, name in MODELS:
        if m not in R.models:
            continue
        res = {}
        for tag, x in (('plain', B['image']), ('mirrored', xf)):
            hm = R.forward(m, x, B['domain'], B['pixel_size'], want=('heatmaps_tp',))['heatmaps_tp']
            prob = torch.softmax(hm.flatten(2), -1).view_as(hm).double().numpy()
            dec, _ = decode_all(prob)
            if tag == 'mirrored':
                for k in dec:
                    dec[k] = dec[k].copy()
                    dec[k][..., 0] = 255.0 - dec[k][..., 0]      # as the training flip: x -> 255 - x, same point names
            res[tag] = dec
        for dname in ('soft-argmax (trained)', 'local soft-argmax 16 px'):
            P = (res['plain'][dname] + res['mirrored'][dname]) / 2
            ap = aop_deg(P[:, 0], P[:, 1], P[:, 3])
            err = np.linalg.norm(P - gt, axis=-1)
            for i in range(len(ids)):
                if ok[i]:
                    rows.append(dict(model=m, id=ids[i], decoder=dname + ' + flip TTA', aop_true=float(aop_true[i]),
                                     aop_pred=float(ap[i]), aop_err=float(ap[i] - aop_true[i]),
                                     mre_px=float(np.mean([err[i, j] for j, _ in LMK]))))
            v = [abs(r['aop_err']) for r in rows if r['model'] == m and r['decoder'] == dname + ' + flip TTA']
            say(f'  F {name:14s} {dname + " + flip TTA":36s} AoP MAE {np.mean(v):.3f}  > 20 deg: {sum(x > 20 for x in v)}'
                f'  ({time.time() - t0:.0f} s)')
        write_csv(os.path.join(S10, 'F_flip_tta_per_image.csv'), rows)
    st['F'] = 'done'


# ------------------------------------------------------------------ main
def main():
    os.makedirs(S10, exist_ok=True)
    log = open(os.path.join(S10, 'step10.log'), 'a', encoding='utf-8')
    sys.stdout, sys.stderr = Tee(sys.__stdout__, log), Tee(sys.__stderr__, log)
    say(f'\n===== step10.py {VERSION}, started {dt.datetime.now():%Y-%m-%d %H:%M} =====')
    t_all = time.time()
    st = {}
    try:
        try:
            import step5 as S
        except Exception as e:
            raise SystemExit(f'step5.py must sit next to this file ({HERE}): {e}')
        state = {'status': {}}
        torch = S.bootstrap(state)
        inv_path = os.path.join(S.S5, 'checkpoints.json')
        inv = json.load(open(inv_path)) if os.path.exists(inv_path) else {}
        models = {}
        for m, name in MODELS:
            p = inv.get(m, {}).get('path', '')
            if not p or not os.path.exists(p):
                say(f'  {m}: checkpoint MISSING')
                continue
            net, kw, use_label, miss, unexp = S.load_model(state, m, p)
            if miss or unexp:
                say(f'  {m}: weights do not match; skipped')
                continue
            models[m] = (net, kw, use_label)
            say(f'  {m:12s} ok  {p}')
        if 'main' not in models:
            raise SystemExit('no DescentNet checkpoint')
        R = Runner(S, state, models)
        ctx = S.get_ctx(state)
        iugc = S.get_iugc(state)
        te = ctx['te']
        say(f'  held out: {len(iugc)} images; in-split test: {len(te)} images')
        parts = [('A', None), ('E', None), ('D', None), ('B', None), ('C', None), ('F', None)]
        ids = B = rows_a = None
        for name, _ in parts:
            t = time.time()
            say(f'\n--- part {name} ---')
            try:
                if name == 'A':
                    ids, B, rows_a = part_a(R, iugc, st)
                elif name == 'E':
                    part_e(R, st)
                elif name in ('D', 'B', 'F') and B is None:
                    st[name] = 'skipped (part A did not finish)'
                elif name == 'D':
                    part_d(R, ids, B, rows_a, te, st)
                elif name == 'B':
                    part_b(R, ids, B, st)
                elif name == 'C':
                    part_c(R, te, st)
                elif name == 'F':
                    part_f(R, ids, B, st)
            except KeyboardInterrupt:
                st[name] = 'stopped'
                raise
            except Exception as e:
                traceback.print_exc()
                st[name] = f'FAILED: {e}'
            say(f'--- part {name}: {st.get(name, "skipped")} ({(time.time() - t) / 60:.1f} min)')
    except KeyboardInterrupt:
        say('\nstopped by the user; packing what is finished')
    except BaseException as e:
        traceback.print_exc()
        st['setup'] = f'FAILED: {e}'
    say(f'\nstatus: {st}; {(time.time() - t_all) / 60:.1f} min')
    sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    log.close()
    os.makedirs(os.path.dirname(PACK), exist_ok=True)
    tmp = PACK + '.tmp'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(S10)):
            z.write(os.path.join(S10, f), os.path.join('step10', f))
    os.replace(tmp, PACK)
    print(f'PACKED: {PACK} ({os.path.getsize(PACK) / 1e6:.1f} MB).')
    print('ALL DONE' if st and all(v == 'done' for v in st.values()) else 'SOME PARTS DID NOT FINISH')
    if any(v != 'done' for v in st.values()) or not st:
        sys.exit(1)


if __name__ == '__main__':
    main()
