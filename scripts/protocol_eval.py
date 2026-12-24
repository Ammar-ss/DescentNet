#!/usr/bin/env python
"""Score one trained run on the test images of the de-duplicated benchmark and keep its predictions.

    python scripts/protocol_eval.py --run-dir runs_benchmark/seed42/main --name main --seed 42 \\
        --protocol benchmark --out eval/benchmark__main__s42

Every run is scored on the same images, the test split of release/split/benchmark_split.csv, whatever split it was
trained on. scripts/compare_protocols.py later picks the images that neither protocol trained on. The weights are
the averaged (EMA) copy of the best-validation checkpoint, masks are averaged with their horizontal flip as in
scripts/evaluate.py, and landmarks come from one pass.

Files written to --out:
  per_image.csv  one row per test image: release, image, Dice, IoU and HD95 on mask outlines (pixels of the 256 grid),
                 the predicted and true points (x, y on the 256 grid), the error of each point, the AoP from the
                 true points, from the predicted points and from points read within 24 px of each heatmap peak,
                 and the spread of each heatmap (px)
  zoom.csv       the same test images zoomed about the centre by 0.8 and 1.25 (as in the paper's zoom test; other
                 levels with --zooms, such as 0.6,0.7,0.8,1.25,1.35,1.5 for the out-of-range test): AoP and
                 point error mapped back to the original frame, and Dice on the zoomed frame
  masks.npz      the predicted masks as packed bits, with their keys, for later checks that need the two structures
                 apart (symphysis coverage)
  per_image_paper_test.csv
                 runs of the paper's split only: the same columns on the 857 test images of that split (the in-split
                 test of the paper), to measure how much that test flatters a run against the independent images
  summary.json   means of the main measures and the details of the run
  DONE           written last; FAILED holds the error if the scoring stopped
"""
import argparse
import csv
import glob
import json
import os
import sys
import time
import traceback

os.environ['DN_SPLIT'] = 'benchmark'          # the benchmark test images, with the IUGC 2025 test labels
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')]

import numpy as np  # noqa: E402

RELEASE = {'PSFHS': 'PSFHS', 'JNU-IFM': 'JNU-IFM', 'MF-Video': 'MF-Video', 'IUGC2024': 'IUGC 2025'}
POINTS = ('PS1', 'PS2', 'FH1', 'FH2')
ZOOMS = (0.8, 1.25)
LOCAL_R = 24.0


def aop(p1, p2, fh):
    """angle at p2 between p1 - p2 and fh - p2, in degrees; arrays of shape (..., 2)"""
    a, b = np.asarray(p1, float) - p2, np.asarray(fh, float) - p2
    c = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def decode(prob):
    """prob: (N, K, h, w) softmax heatmaps -> soft-argmax points, local soft-argmax points within LOCAL_R px of the
    peak, and the spread of each map (px), all on the 256 grid (as audit/step10.py)"""
    N, K, h, w = prob.shape
    s = 256.0 / h
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    soft = np.stack([(prob * xs).sum((2, 3)), (prob * ys).sum((2, 3))], -1)
    am = prob.reshape(N, K, -1).argmax(-1)
    iy, ix = np.divmod(am, w)
    d2 = (xs[None, None] - ix[..., None, None]) ** 2 + (ys[None, None] - iy[..., None, None]) ** 2
    pw = prob * (d2 <= (LOCAL_R / s) ** 2)
    pw = pw / np.maximum(pw.sum((2, 3), keepdims=True), 1e-12)
    local = np.stack([(pw * xs).sum((2, 3)), (pw * ys).sum((2, 3))], -1)
    spread = np.sqrt(np.maximum((prob * ((xs[None, None] - soft[..., 0, None, None]) ** 2 +
                                         (ys[None, None] - soft[..., 1, None, None]) ** 2)).sum((2, 3)), 0))
    return soft * s, local * s, spread * s


def zoom(torch, x, level, mode='bilinear'):
    """zoom a batch about the image centre by `level`, zero outside (the zoom of audit/step10.py)"""
    import torch.nn.functional as F
    theta = torch.tensor([[1.0 / level, 0, 0], [0, 1.0 / level, 0]], dtype=x.dtype, device=x.device)
    grid = F.affine_grid(theta.unsqueeze(0).repeat(x.shape[0], 1, 1), list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode=mode, padding_mode='zeros', align_corners=False)


def stem(path):
    return os.path.splitext(os.path.basename(str(path).replace('\\', '/')))[0]


def find_checkpoint(run_dir, tag):
    ck = os.path.join(run_dir, f'{tag}_best.pth')
    if os.path.exists(ck):
        return ck
    cand = sorted(glob.glob(os.path.join(run_dir, '*_best.pth')))
    if not cand:
        raise FileNotFoundError(f'no *_best.pth in {run_dir}')
    return cand[0]


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def score_samples(torch, m, samples, a, do_seg, do_lmk, fwd_kw, zooms):
    """per-image rows, zoom rows, mask keys and packed masks of one model on a list of samples"""
    from torch.utils.data import DataLoader
    from descentnet.data import DNDataset
    from descentnet.metrics import seg_metrics_full
    device = next(m.parameters()).device
    loader = DataLoader(DNDataset(samples, augment=False), batch_size=a.batch, shuffle=False,
                        num_workers=int(os.environ.get('DN_WORKERS', 2)), pin_memory=torch.cuda.is_available())
    rows, zrows, keys, bits = [], [], [], []
    idx = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            img, dom, ps = batch['image'], batch['domain'], batch['pixel_size']

            def run(x):
                o = m(x, dom, ps, **fwd_kw)
                mask = o['mask']
                if do_seg:
                    o2 = m(torch.flip(x, dims=[-1]), dom, ps, **fwd_kw)
                    mask = (mask + torch.flip(o2['mask'], dims=[-1])) / 2.0
                hm = o['heatmaps_tp']
                prob = torch.softmax(hm.flatten(2).float(), -1).view_as(hm).double().cpu().numpy()
                return mask, prob

            mask, prob = run(img)
            soft, local, spread = decode(prob)
            gt = batch['lmk_tp'].cpu().numpy().astype(np.float64)
            gv = batch['lmk_tp_valid'].cpu().numpy().astype(bool)
            has_seg = batch['has_seg'].cpu().numpy() > 0
            has_lmk = batch['has_lmk_tp'].cpu().numpy() > 0
            gmask = batch['mask'].cpu().numpy()[:, 0] > 0.5
            pmask = mask.float().cpu().numpy()[:, 0] > 0.5
            B = img.shape[0]
            for b in range(B):
                s = samples[idx]
                r = dict(release=RELEASE.get(s['dataset'], s['dataset']), image=stem(s['image_path']),
                         has_seg=int(has_seg[b]), has_lmk=int(has_lmk[b]))
                if do_seg and has_seg[b]:
                    sm = seg_metrics_full(pmask[b], gmask[b])
                    r.update(dice=sm['dice'], iou=sm['iou'], hd95_px=sm['hd95'])
                if do_seg:
                    keys.append((r['release'], r['image']))
                    bits.append(np.packbits(pmask[b].reshape(-1)))
                if do_lmk and has_lmk[b]:
                    errs = []
                    for k, n in enumerate(POINTS):
                        r[f'{n}_pred_x'], r[f'{n}_pred_y'] = float(soft[b, k, 0]), float(soft[b, k, 1])
                        r[f'{n}_spread_px'] = float(spread[b, k])
                        if gv[b, k]:
                            r[f'{n}_true_x'], r[f'{n}_true_y'] = float(gt[b, k, 0]), float(gt[b, k, 1])
                            e = float(np.linalg.norm(soft[b, k] - gt[b, k]))
                            r[f'{n}_err_px'] = e
                            errs.append(e)
                    if errs:
                        r.update(landmark_error_px=float(np.mean(errs)), n_points=len(errs),
                                 points_within_4px=int(sum(e <= 4.0 for e in errs)))
                    if gv[b, 0] and gv[b, 1] and gv[b, 3]:
                        r['aop_true'] = float(aop(gt[b, 0], gt[b, 1], gt[b, 3]))
                        r['aop_pred'] = float(aop(soft[b, 0], soft[b, 1], soft[b, 3]))
                        r['aop_pred_local24'] = float(aop(local[b, 0], local[b, 1], local[b, 3]))
                        r['aop_error'] = r['aop_pred'] - r['aop_true']
                rows.append(r)
                idx += 1

            for level in zooms:
                xz = zoom(torch, img, level)
                maskz, probz = run(xz)
                softz, _, _ = decode(probz)
                softz = 127.5 + (softz - 127.5) / level           # back to the original frame
                gz = 127.5 + level * (gt - 127.5)
                gmz = zoom(torch, batch['mask'].float(), level, mode='nearest').cpu().numpy()[:, 0] > 0.5
                pmz = maskz.float().cpu().numpy()[:, 0] > 0.5
                for b in range(B):
                    s = samples[idx - B + b]
                    z = dict(release=RELEASE.get(s['dataset'], s['dataset']), image=stem(s['image_path']), zoom=level)
                    keep = False
                    if do_seg and has_seg[b] and gmz[b].any():
                        z['dice'] = seg_metrics_full(pmz[b], gmz[b])['dice']
                        keep = True
                    if do_lmk and gv[b, 0] and gv[b, 1] and gv[b, 3]:
                        inside = ((gz[b, [0, 1, 3]] >= 0) & (gz[b, [0, 1, 3]] <= 255)).all()
                        if inside:
                            z['aop_true'] = float(aop(gt[b, 0], gt[b, 1], gt[b, 3]))
                            z['aop_pred'] = float(aop(softz[b, 0], softz[b, 1], softz[b, 3]))
                            z['aop_error'] = z['aop_pred'] - z['aop_true']
                            ok = [k for k in range(4) if gv[b, k]]
                            z['landmark_error_px'] = float(np.mean([np.linalg.norm(softz[b, k] - gt[b, k]) for k in ok]))
                            keep = True
                    if keep:
                        zrows.append(z)
    return rows, zrows, keys, bits


def paper_test_samples():
    """the 857 test images of the paper's split (split seed 42), whatever DN_SPLIT says"""
    from descentnet import config as C
    from descentnet.data import load_all_datasets, make_split
    return make_split(load_all_datasets(C.PATHS), seed=42)[2]


def score(a, samples=None, paper_samples=None):
    import torch
    from descentnet import config as C
    from descentnet.data import setup
    import evaluate as E

    t0 = time.time()
    device = torch.device(a.device) if a.device else C.DEVICE
    do_seg, do_lmk = not a.name.startswith('lmk_'), not a.name.startswith('seg_')
    m, tag, key, fwd_kw = E.build(a.name)
    ck = find_checkpoint(a.run_dir, tag)
    miss, unexp = E.load_weights(m, ck, key, device)
    m.eval().to(device)
    if samples is None:
        samples = setup(seed=42, smoke=False)['te']
    zooms = () if a.no_zoom else (tuple(float(z) for z in a.zooms.split(',') if z.strip()) if a.zooms else ZOOMS)
    rows, zrows, keys, bits = score_samples(torch, m, samples, a, do_seg, do_lmk, fwd_kw, zooms)
    prow = None
    if a.protocol == 'paper' and not a.no_paper_test:
        prow, _, _, _ = score_samples(torch, m, paper_samples if paper_samples is not None else paper_test_samples(),
                                      a, do_seg, do_lmk, fwd_kw, ())

    os.makedirs(a.out, exist_ok=True)
    write_csv(os.path.join(a.out, 'per_image.csv'), rows)
    if zrows:
        write_csv(os.path.join(a.out, 'zoom.csv'), zrows)
    if prow:
        write_csv(os.path.join(a.out, 'per_image_paper_test.csv'), prow)
    if bits:
        np.savez_compressed(os.path.join(a.out, 'masks.npz'), release=np.array([k[0] for k in keys]),
                            image=np.array([k[1] for k in keys]), bits=np.stack(bits))

    def mean(rs, k):
        v = [r[k] for r in rs if k in r]
        return (float(np.mean(v)), len(v)) if v else (None, 0)
    summ = dict(name=a.name, seed=a.seed, protocol=a.protocol, checkpoint=os.path.basename(ck),
                missing_keys=miss, unexpected_keys=unexp, n_images=len(rows), zooms=list(zooms),
                seconds=round(time.time() - t0, 1))
    for rel in ('PSFHS', 'JNU-IFM', 'MF-Video', 'IUGC 2025'):
        rr = [r for r in rows if r['release'] == rel]
        summ[f'dice_{rel}'], summ[f'n_dice_{rel}'] = mean(rr, 'dice')
        summ[f'landmark_error_px_{rel}'], summ[f'n_lmk_{rel}'] = mean(rr, 'landmark_error_px')
    iu = [r for r in rows if r['release'] == 'IUGC 2025' and 'aop_error' in r]
    if iu:
        summ['aop_mae_iugc_test'] = float(np.mean([abs(r['aop_error']) for r in iu]))
        summ['n_aop_iugc_test'] = len(iu)
    if prow:
        summ['dice_paper_test'], summ['n_dice_paper_test'] = mean(prow, 'dice')
        summ['landmark_error_px_paper_test'], summ['n_lmk_paper_test'] = mean(prow, 'landmark_error_px')
    json.dump(summ, open(os.path.join(a.out, 'summary.json'), 'w'), indent=2)
    open(os.path.join(a.out, 'DONE'), 'w').write('ok')
    print(json.dumps(summ, indent=2))
    return summ


def main(argv=None, samples=None, paper_samples=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run-dir', required=True, help='folder of the run, holding its *_best.pth')
    ap.add_argument('--name', required=True, help='run name, such as main, abl_A4_scale or seg_unet')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--protocol', required=True, choices=['benchmark', 'paper'], help='split the run was trained on')
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--device', default=None)
    ap.add_argument('--no-zoom', action='store_true')
    ap.add_argument('--zooms', default=None, help='zoom levels, comma-separated (default 0.8,1.25)')
    ap.add_argument('--no-paper-test', action='store_true', help='runs of the paper split: skip its own test images')
    a = ap.parse_args(argv)
    try:
        return score(a, samples=samples, paper_samples=paper_samples)
    except Exception:
        os.makedirs(a.out, exist_ok=True)
        open(os.path.join(a.out, 'FAILED'), 'w').write(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
