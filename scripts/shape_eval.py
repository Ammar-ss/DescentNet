#!/usr/bin/env python
"""Score a run that was trained on frames in their true shape (DN_SHAPE=crop or pad, Finding 3).

    python scripts/shape_eval.py --run-dir runs_benchmarkcrop/seed42/abl_A4 --name abl_A4 --seed 42 --shape crop \\
        --out eval/benchmarkcrop__abl_A4__s42

The images are those of scripts/protocol_eval.py, the test split of release/split/benchmark_split.csv. The network sees every
frame in the shape it was trained on, and its points and masks are mapped back to the 256 x 256 image on which all other runs
of the paper were scored. The errors can therefore be compared with theirs image by image. Weights, flip averaging of the
masks and the reading of the heatmaps are the same as in protocol_eval.py.

Files written to --out:
  per_image.csv  one row per test image with the columns of protocol_eval.py, all on the 256 grid of the other runs, and
                 aop_true_shape and aop_pred_shape, the two angles in the true shape. With --shape crop the masks are
                 compared on the part of the frame that the network sees (dice_columns is its number of columns and
                 mask_share_seen the part of the true mask that lies in it)
  widths.csv     the points on the 501 official test images of IUGC 2025 when the width of the image is scaled about its
                 centre (0.70 to 1.12 of the true width) or both axes are (0.89), as audit/squeeze_test.py does for the
                 other runs. With --shape pad also on the test images at full size, 1.26 times larger than in training
  widths_summary.csv  the scores of each of these conditions, with the columns of release/shape/squeeze_runs.csv
  masks.npz      the predicted masks on the 256 grid as packed bits, with their keys
  summary.json   the main measures
  DONE           written last; FAILED holds the error if the scoring stopped
"""
import argparse
import csv
import json
import os
import sys
import time
import traceback

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')]
SQUEEZE = 1026 / 1295
WIDTHS = [('as released', 1.0, 1.0), ('squeezed', SQUEEZE, 1.0), ('width only', 0.70, 1.0), ('width only', SQUEEZE ** 0.5, 1.0),
          ('width only', SQUEEZE ** -0.5, 1.0), ('both axes', SQUEEZE ** 0.5, SQUEEZE ** 0.5)]


def scores(points, true, batch):
    """measures of one condition on the held-out images; points and true are (N, 3, 2) arrays of PS1, PS2 and FH2"""
    from protocol_eval import aop
    err = np.linalg.norm(points - true, axis=-1).mean(1)
    ref = aop(true[:, 0], true[:, 1], true[:, 2])
    d = aop(points[:, 0], points[:, 1], points[:, 2]) - ref
    lo, hi = np.quantile(ref, 1 / 3), np.quantile(ref, 2 / 3)
    wide, pred = ref >= 120, ref + d >= 120
    part = lambda m: float(d[m].mean()) if m.any() else float('nan')
    one = lambda b: float(err[batch == b].mean()) if (batch == b).any() else float('nan')
    return dict(images=len(err), landmark_error_px=float(err.mean()), landmark_error_px_batch1=one('1'),
                landmark_error_px_batch4=one('4'), aop_error_deg=float(abs(d).mean()), aop_bias_deg=float(d.mean()),
                bias_narrowest_third=part(ref < lo), bias_middle_third=part((ref >= lo) & (ref < hi)),
                bias_widest_third=part(ref >= hi),
                sensitivity_120=float(pred[wide].mean()) if wide.any() else float('nan'),
                specificity_120=float((~pred[~wide]).mean()) if (~wide).any() else float('nan'),
                errors_above_20=int((abs(d) > 20).sum()))


def scaled(torch, x, sx, sy):
    """images with their width multiplied by sx and their height by sy about the centre (audit/squeeze_test.py)"""
    import torch.nn.functional as F
    lo = x.amin()
    th = torch.tensor([[1 / sx, 0, 0], [0, 1 / sy, 0]], dtype=x.dtype, device=x.device).unsqueeze(0).repeat(len(x), 1, 1)
    grid = F.affine_grid(th, list(x.shape), align_corners=False)
    return F.grid_sample(x - lo, grid, mode='bilinear', padding_mode='zeros', align_corners=False) + lo


def score(a, samples=None):
    import cv2
    import torch
    from torch.utils.data import DataLoader
    from descentnet import config as C
    from descentnet.data import DNDataset, _is_valid_coord, canvas_map, setup, true_width
    from descentnet.metrics import seg_metrics_full
    import evaluate as E
    import protocol_eval as P

    t0 = time.time()
    device = torch.device(a.device) if a.device else C.DEVICE
    do_seg, do_lmk = not a.name.startswith('lmk_'), not a.name.startswith('seg_')
    m, tag, key, kw = E.build(a.name)
    ck = P.find_checkpoint(a.run_dir, tag)
    missing, unexpected = E.load_weights(m, ck, key, device)
    m.eval().to(device)
    if samples is None:
        samples = setup(seed=42, smoke=False)['te']
    if a.limit:
        samples = samples[:a.limit]
    canvas, grid = DNDataset(samples, augment=False, shape=a.shape), DNDataset(samples, augment=False, shape='')
    maps = np.array([canvas_map(true_width(s), a.shape) for s in samples])           # ax, bx, ay, by of every image
    to_grid = lambda p, k: np.stack([(p[..., 0] - maps[k, 1]) / maps[k, 0], (p[..., 1] - maps[k, 3]) / maps[k, 2]], -1)
    kwargs = dict(batch_size=a.batch, shuffle=False, num_workers=int(os.environ.get('DN_WORKERS', 2)))

    def heat(x, b):
        out = m(x, b['domain'], b['pixel_size'], **kw)
        h = out['heatmaps_tp']
        return out['mask'], torch.softmax(h.flatten(2).float(), -1).view_as(h).double().cpu().numpy()

    rows, keys, bits, wide_rows = [], [], [], []
    X, Y = np.arange(256.0), np.arange(256.0)
    idx = 0
    with torch.no_grad():
        for b in DataLoader(canvas, **kwargs):
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
            x = b['image']
            mask, prob = heat(x, b)
            if do_seg:
                mask = (mask + torch.flip(heat(torch.flip(x, dims=[-1]), b)[0], dims=[-1])) / 2.0
            mask = mask.float().cpu().numpy()[:, 0]
            soft, local, spread = P.decode(prob)
            for j in range(len(x)):
                k, s = idx + j, samples[idx + j]
                ax, bx, ay, by = maps[k]
                r = dict(release=P.RELEASE.get(s['dataset'], s['dataset']), image=P.stem(s['image_path']),
                         has_seg=int(b['has_seg'][j] > 0), has_lmk=int(b['has_lmk_tp'][j] > 0))
                if do_seg:
                    M = np.array([[ax, 0, bx], [0, ay, by]])                          # the mask back on the 256 grid
                    back = cv2.warpAffine(mask[j], M, (256, 256), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > 0.5
                    seen = (ax * X + bx >= -0.5) & (ax * X + bx <= 255.5)
                    back &= seen[None]
                    keys.append((r['release'], r['image']))
                    bits.append(np.packbits(back.reshape(-1)))
                    if r['has_seg']:
                        true = grid._load_mask(s.get('segmentation_path') or s.get('mask_path')) > 0.5
                        sm = seg_metrics_full(back, true & seen[None])
                        r.update(dice=sm['dice'], iou=sm['iou'], hd95_px=sm['hd95'], dice_columns=int(seen.sum()),
                                 mask_share_seen=float((true & seen[None]).sum() / max(1, true.sum())))
                if do_lmk and r['has_lmk']:
                    g = np.array([v if _is_valid_coord(v) else (np.nan, np.nan) for v in (s['landmarks'].get(n) for n in P.POINTS)], float)
                    p, q = to_grid(soft[j], k), to_grid(local[j], k)
                    errs = []
                    for n in range(4):
                        name = P.POINTS[n]
                        r[f'{name}_pred_x'], r[f'{name}_pred_y'] = float(p[n, 0]), float(p[n, 1])
                        r[f'{name}_spread_px'] = float(spread[j, n] / ay)
                        if np.isfinite(g[n]).all():
                            e = float(np.linalg.norm(p[n] - g[n]))
                            r.update({f'{name}_true_x': float(g[n, 0]), f'{name}_true_y': float(g[n, 1]), f'{name}_err_px': e})
                            errs.append(e)
                    r.update(landmark_error_px=float(np.mean(errs)), n_points=len(errs), points_within_4px=int(sum(e <= 4 for e in errs)))
                    if np.isfinite(g[[0, 1, 3]]).all():
                        c = np.stack([ax * g[:, 0] + bx, ay * g[:, 1] + by], -1)
                        r.update(aop_true=float(P.aop(g[0], g[1], g[3])), aop_pred=float(P.aop(p[0], p[1], p[3])),
                                 aop_pred_local24=float(P.aop(q[0], q[1], q[3])),
                                 aop_true_shape=float(P.aop(c[0], c[1], c[3])),
                                 aop_pred_shape=float(P.aop(soft[j, 0], soft[j, 1], soft[j, 3])))
                        r['aop_error'] = r['aop_pred'] - r['aop_true']
                rows.append(r)
            idx += len(x)

        # the 501 official test images at other widths
        held = [k for k, s in enumerate(samples) if s['dataset'] == 'IUGC2024'
                and str(s['image_path']).replace('\\', '/').split('/')[-2].lower().startswith('test')]
        if do_lmk and held:
            views = [(DNDataset([samples[k] for k in held], augment=False, shape=a.shape), WIDTHS, True)]
            if a.shape == 'pad':
                views.append((DNDataset([samples[k] for k in held], augment=False, shape=''), [('full size', 1.0, 1.0)], False))
            for data, conditions, on_canvas in views:
                at = 0
                for b in DataLoader(data, **kwargs):
                    b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
                    for label, sx, sy in conditions:
                        x = b['image'] if sx == sy == 1 else scaled(torch, b['image'], sx, sy)
                        p = P.decode(heat(x, b)[1])[0]
                        p[..., 0], p[..., 1] = 127.5 + (p[..., 0] - 127.5) / sx, 127.5 + (p[..., 1] - 127.5) / sy
                        for j in range(len(x)):
                            k = held[at + j]
                            q = to_grid(p[j], k) if on_canvas else p[j]
                            wide_rows.append((label, sx, sy, k, q[[0, 1, 3]]))
                    at += len(b['image'])

    os.makedirs(a.out, exist_ok=True)
    P.write_csv(os.path.join(a.out, 'per_image.csv'), rows)
    summary = dict(name=a.name, seed=a.seed, protocol='benchmark', shape=a.shape, checkpoint=os.path.basename(ck),
                   missing_keys=missing, unexpected_keys=unexpected, n_images=len(rows))
    if wide_rows:
        with open(os.path.join(a.out, 'widths.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['test_image', 'width_scale', 'height_scale', 'image', 'PS1_x', 'PS1_y', 'PS2_x', 'PS2_y', 'FH2_x', 'FH2_y'])
            w.writerows([l, f'{sx:.4f}', f'{sy:.4f}', P.stem(samples[k]['image_path']), *[f'{c:.3f}' for c in q.ravel()]]
                        for l, sx, sy, k, q in wide_rows)
        table = []
        for cond in dict.fromkeys(r[:3] for r in wide_rows):
            hit = [r for r in wide_rows if r[:3] == cond]
            true = np.array([[samples[r[3]]['landmarks'][n] for n in ('PS1', 'PS2', 'FH2')] for r in hit], float)
            batch = np.array([P.stem(samples[r[3]]['image_path'])[0] for r in hit])
            table.append(dict(split='de-duplicated, true shape (' + a.shape + ')', network=a.name, seed=a.seed, test_image=cond[0],
                              width_scale=round(cond[1], 4), height_scale=round(cond[2], 4),
                              **scores(np.array([r[4] for r in hit]), true, batch)))
        P.write_csv(os.path.join(a.out, 'widths_summary.csv'), table)
        summary['held_out'] = {f'{t["test_image"]} {t["width_scale"]}': {k: round(t[k], 4) for k in (
            'landmark_error_px', 'aop_error_deg', 'aop_bias_deg', 'bias_widest_third', 'sensitivity_120')} for t in table}
    if bits:
        np.savez_compressed(os.path.join(a.out, 'masks.npz'), release=np.array([k[0] for k in keys]),
                            image=np.array([k[1] for k in keys]), bits=np.stack(bits))
    for rel in ('PSFHS', 'JNU-IFM', 'MF-Video', 'IUGC 2025'):
        for c in ('dice', 'landmark_error_px'):
            v = [r[c] for r in rows if r['release'] == rel and c in r]
            summary[f'{c}_{rel}'], summary[f'n_{c}_{rel}'] = (float(np.mean(v)), len(v)) if v else (None, 0)
    summary['seconds'] = round(time.time() - t0, 1)
    json.dump(summary, open(os.path.join(a.out, 'summary.json'), 'w'), indent=2)
    open(os.path.join(a.out, 'DONE'), 'w').write('ok')
    print(json.dumps(summary, indent=2))
    return summary


def main(argv=None, samples=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run-dir', required=True, help='folder of the run, holding its *_best.pth')
    ap.add_argument('--name', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--shape', required=True, choices=['crop', 'pad'], help='the shape it was trained on')
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--device', default=None)
    ap.add_argument('--limit', type=int, default=0, help='score only this many images, for a quick test')
    a = ap.parse_args(argv)
    os.environ['DN_SPLIT'], os.environ['DN_SHAPE'] = 'benchmark', a.shape         # read when the package is imported
    try:
        return score(a, samples)
    except Exception:
        os.makedirs(a.out, exist_ok=True)
        open(os.path.join(a.out, 'FAILED'), 'w').write(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
