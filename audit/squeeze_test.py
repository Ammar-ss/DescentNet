#!/usr/bin/env python3
"""Score a trained landmark network on held-out images whose width was changed (Finding 3, Tables 10 and S31, Fig. 8d)

The 501 official test images of IUGC 2025 keep the true shape, whereas nearly all training images with landmarks were squeezed
to 79% of their width. This script scales the width of each test image about its centre, fills the free margins with the black
of the background, reads the points from the heatmaps as in training and maps them back, so that every error and angle refers
to the true shape. Nothing is trained and no GPU is needed.

  python3 audit/squeeze_test.py --model abl_A4 --weights PATH/abl_A4_best.pth
  python3 audit/squeeze_test.py --model lmk_phdnet --weights PATH/phdnet_best.pth --width 0.7 0.7923 0.89 1 1.1235 --both 0.89
  python3 audit/squeeze_test.py --runs . --out ../descentnet_work/out/shape

--model is a name of scripts/run.py --list (main, abl_A4, abl_A4_scale, joint_dtnet, lmk_phdnet, lmk_hrnet_w32). The released
runs are in release/shape/squeeze_runs.csv, and their points in release/shape/squeeze_points.csv.gz. --runs scores every run of
these tables whose weights are in the folders of configs/paper_runs.csv, and the nine first networks of Table S21. IUGC_PATH or
configs/config.yaml gives the unpacked release.
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SQUEEZE = 1026 / 1295


def angle(p):
    a, b = p[:, 0] - p[:, 1], p[:, 3] - p[:, 1]
    return np.degrees(np.arccos(np.clip((a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1), -1, 1)))


def scaled(x, sx, sy):
    """Images with their width multiplied by sx and their height by sy, about the centre, on a background of the lowest value."""
    import torch
    import torch.nn.functional as F
    lo = x.amin()
    th = torch.tensor([[1 / sx, 0, 0], [0, 1 / sy, 0]], dtype=x.dtype).unsqueeze(0).repeat(len(x), 1, 1)
    return F.grid_sample(x - lo, F.affine_grid(th, list(x.shape), align_corners=False), mode='bilinear', padding_mode='zeros', align_corners=False) + lo


def points(m, B, sx, sy, kw, bs):
    import torch
    import protocol_eval as P
    out = []
    with torch.no_grad():
        for i in range(0, len(B['image']), bs):
            x = B['image'][i:i + bs]
            y = x if sx == sy == 1 else scaled(x, sx, sy)
            h = m(y, B['domain'][i:i + bs], B['pixel_size'][i:i + bs], **kw)['heatmaps_tp']
            s = P.decode(torch.softmax(h.flatten(2).float(), -1).view_as(h).double().numpy())[0]
            s[..., 0], s[..., 1] = 127.5 + (s[..., 0] - 127.5) / sx, 127.5 + (s[..., 1] - 127.5) / sy
            out.append(s)
    return np.concatenate(out)


RUNS = [('earlier', 'runs', ('main', 'joint_dtnet', 'abl_A4', 'lmk_phdnet'), (42,)),
        ('earlier', 'retraining/runs_paper', ('abl_A4', 'lmk_phdnet', 'lmk_hrnet_w32'), (1, 2)),
        ('de-duplicated', 'retraining/runs_benchmark', ('main', 'abl_A4', 'abl_A4_scale', 'lmk_phdnet', 'lmk_hrnet_w32'), (42, 1, 2))]
MORE_WIDTHS = {('earlier', 'lmk_phdnet', 1), ('earlier', 'lmk_hrnet_w32', 1), ('de-duplicated', 'abl_A4', 42), ('de-duplicated', 'lmk_phdnet', 42),
               ('de-duplicated', 'lmk_hrnet_w32', 42)}                              # the rows of the second part of Table S31
FIRST = ('joint_dann', 'joint_dtnet', 'joint_skullengine', 'joint_hardshare', 'joint_swinmt', 'lmk_hrnet_w32', 'lmk_phdnet', 'lmk_lunet_lmk', 'lmk_unet_hm')
NAMES = {'main': 'DescentNet', 'abl_A4': 'A4', 'abl_A4_scale': 'A4 + scale aug.', 'joint_dtnet': 'DTNet-style', 'lmk_phdnet': 'PHD-Net-style',
         'lmk_hrnet_w32': 'HRNet-style', 'joint_dann': 'DANN', 'joint_skullengine': 'SkullEngine-style', 'joint_hardshare': 'Hard-sharing multi-task',
         'joint_swinmt': 'Swin multi-task', 'lmk_lunet_lmk': 'Separable U-Net + prior', 'lmk_unet_hm': 'U-Net heatmap regression'}


def held_out():
    """the 501 images as the networks read them, with their names, points and AoP"""
    import torch
    from torch.utils.data import DataLoader
    import evaluate_iugc_test as T
    import protocol_eval as P
    from descentnet.data import DNDataset
    samples = T.iugc_testing_samples()
    B = {}
    for b in DataLoader(DNDataset(samples, augment=False), batch_size=64, num_workers=0):
        for k in ('image', 'domain', 'pixel_size', 'lmk_tp', 'lmk_tp_valid'):
            B.setdefault(k, []).append(b[k])
    B = {k: torch.cat(v) for k, v in B.items()}
    return B, [P.stem(s['image_path']) for s in samples], B['lmk_tp'].double().numpy(), B['lmk_tp_valid'].numpy() > 0


def network(name, weights, raw=False):
    import torch
    import evaluate as E
    m, _, key, kw = E.build(name)
    E.load_weights(m, weights, 'model' if raw else key, torch.device('cpu'))
    return m.eval(), kw


def all_runs(root, out, batch):
    """every run of Tables 10 and S31, and the first networks of Table S21, whose weights are in the folders of the run list"""
    import glob
    import gzip
    import torch
    import shape_eval
    B, ids, g, _ = held_out()
    true, session = g[:, [0, 1, 3]], np.array([i[0] for i in ids])
    os.makedirs(out, exist_ok=True)
    found, missing, table, rows, first = 0, [], [], [], []
    for split, folder, names, seeds in RUNS + [('shipped', 'runs_stale_batchnorm', FIRST, (42,))]:
        for name in names:
            for seed in seeds:
                p = glob.glob(os.path.join(root, folder, f'seed{seed}', name, '*_best.pth'))
                if not p:
                    missing.append(f'{folder}/seed{seed}/{name}')
                    continue
                found += 1
                m, kw = network(name, p[0], raw=split == 'shipped')          # the averaged copies of the first networks had stale statistics
                if split == 'shipped':
                    epoch = torch.load(p[0], map_location='cpu', weights_only=False).get('epoch', '')
                    q = points(m, B, 1., 1., kw, batch)[:, [0, 1, 3]]
                    first += [[NAMES[name], epoch, i, *[f'{c:.3f}' for c in x.ravel()]] for i, x in zip(ids, q)]
                    continue
                conditions = [('as released', 1., 1.), ('squeezed', SQUEEZE, 1.)]
                if (split, name, seed) in MORE_WIDTHS:
                    conditions += [('width only', .7, 1.), ('width only', SQUEEZE ** .5, 1.), ('width only', SQUEEZE ** -.5, 1.), ('both axes', SQUEEZE ** .5, SQUEEZE ** .5)]
                for label, sx, sy in conditions:
                    q = points(m, B, sx, sy, kw, batch)[:, [0, 1, 3]]
                    r = shape_eval.scores(q, true, session)
                    table.append(dict(split=split, network=NAMES[name], seed=seed, test_image=label, width_scale=round(sx, 4), height_scale=round(sy, 4), **r))
                    if label in ('as released', 'squeezed'):
                        rows += [[split, NAMES[name], seed, label, i, *[f'{c:.3f}' for c in x.ravel()]] for i, x in zip(ids, q)]
                    print(f'{split:14s} {NAMES[name]:16s} seed {seed:<2d} {label:12s} landmark error {r["landmark_error_px"]:.2f} px, AoP error {r["aop_error_deg"]:.2f} degrees', flush=True)
    columns = ['PS1_x', 'PS1_y', 'PS2_x', 'PS2_y', 'FH2_x', 'FH2_y']
    for name, head, data in (('squeeze_points', ['split', 'network', 'seed', 'test_image', 'image'], rows), ('first_runs_points', ['network', 'epoch_kept', 'image'], first)):
        if data:
            with gzip.open(os.path.join(out, name + '.csv.gz'), 'wt', newline='') as f:
                w = csv.writer(f)
                w.writerow(head + columns)
                w.writerows(data)
    if table:
        with open(os.path.join(out, 'squeeze_runs.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, list(table[0]))
            w.writeheader()
            w.writerows([{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in table])
    print(f'{found} runs scored, {len(missing)} without weights' + (': ' + ', '.join(missing) if missing else ''))
    return 0 if found else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model')
    ap.add_argument('--weights')
    ap.add_argument('--runs', metavar='FOLDER', help='score every run of the paper whose weights are in this folder, normally the repository')
    ap.add_argument('--width', type=float, nargs='*', default=[1., SQUEEZE], help='factors for the width')
    ap.add_argument('--both', type=float, nargs='*', default=[], help='factors for width and height together')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--out', default='', help='CSV with the points of every image, or with --runs the folder for the tables')
    a = ap.parse_args()
    if not a.runs and not (a.model and a.weights):
        ap.error('give --model and --weights, or --runs')
    os.environ.setdefault('DN_SPLIT', 'benchmark')
    os.environ.setdefault('DESCENTNET_SSM', 'torch')                       # the Mamba layer in plain PyTorch, for a CPU
    sys.path[:0] = [os.path.join(HERE, '..', 'src'), os.path.join(HERE, '..', 'scripts')]
    if a.runs:
        return all_runs(a.runs, a.out or 'release/shape', a.batch)
    B, ids, g, v = held_out()
    ref = angle(g)
    wide = ref >= np.quantile(ref, 2 / 3)
    m, kw = network(a.model, a.weights)
    rows = []
    for sx, sy in [(w, 1.) for w in a.width] + [(w, w) for w in a.both]:
        s = points(m, B, sx, sy, kw, a.batch)
        e = np.nanmean(np.where(v, np.linalg.norm(s - g, axis=-1), np.nan), 1)
        d = angle(s) - ref
        print(f'width {sx:.4f} height {sy:.4f}  {len(e)} images  landmark error {e.mean():.2f} px  AoP error {abs(d).mean():.2f}  '
              f'bias {d.mean():+.2f}, widest third {d[wide].mean():+.2f} degrees', flush=True)
        rows += [[f'{sx:.4f}', f'{sy:.4f}', i, *[f'{c:.3f}' for c in q[[0, 1, 3]].ravel()]] for i, q in zip(ids, s)]
    if a.out:
        with open(a.out, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['width_scale', 'height_scale', 'image', 'PS1_x', 'PS1_y', 'PS2_x', 'PS2_y', 'FH2_x', 'FH2_y'])
            w.writerows(rows)


if __name__ == '__main__':
    sys.exit(main())
