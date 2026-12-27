#!/usr/bin/env python3
"""Score a trained landmark network on held-out images whose width was changed (Finding 3, Tables IX and S31, Fig. 8d)

The 501 official test images of IUGC 2025 keep the true shape, whereas nearly all training images with landmarks were squeezed
to 79% of their width. This script scales the width of each test image about its centre, fills the free margins with the black
of the background, reads the points from the heatmaps as in training and maps them back, so that every error and angle refers
to the true shape. Nothing is trained and no GPU is needed.

  python3 audit/squeeze_test.py --model abl_A4 --weights PATH/abl_A4_best.pth
  python3 audit/squeeze_test.py --model lmk_phdnet --weights PATH/phdnet_best.pth --width 0.7 0.7923 0.89 1 1.1235 --both 0.89

--model is a name of scripts/run.py --list (main, abl_A4, abl_A4_scale, joint_dtnet, lmk_phdnet, lmk_hrnet_w32). The released
runs are in release/shape/squeeze_runs.csv, and their points in release/shape/squeeze_points.csv.gz. IUGC_PATH or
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--width', type=float, nargs='*', default=[1., SQUEEZE], help='factors for the width')
    ap.add_argument('--both', type=float, nargs='*', default=[], help='factors for width and height together')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--out', default='', help='CSV with the points of every image')
    a = ap.parse_args()
    os.environ.setdefault('DN_SPLIT', 'benchmark')
    os.environ.setdefault('DESCENTNET_SSM', 'torch')                       # the Mamba layer in plain PyTorch, for a CPU
    sys.path[:0] = [os.path.join(HERE, '..', 'src'), os.path.join(HERE, '..', 'scripts')]
    import torch
    from torch.utils.data import DataLoader
    import evaluate as E
    import evaluate_iugc_test as T
    import protocol_eval as P
    from descentnet.data import DNDataset
    samples = T.iugc_testing_samples()
    B = {}
    for b in DataLoader(DNDataset(samples, augment=False), batch_size=64, num_workers=0):
        for k in ('image', 'domain', 'pixel_size', 'lmk_tp', 'lmk_tp_valid'):
            B.setdefault(k, []).append(b[k])
    B = {k: torch.cat(v) for k, v in B.items()}
    ids = [P.stem(s['image_path']) for s in samples]
    g, v = B['lmk_tp'].double().numpy(), B['lmk_tp_valid'].numpy() > 0
    ref = angle(g)
    wide = ref >= np.quantile(ref, 2 / 3)
    m, _, key, kw = E.build(a.model)
    E.load_weights(m, a.weights, key, torch.device('cpu'))
    m.eval()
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
    main()
