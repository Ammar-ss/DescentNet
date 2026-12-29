#!/usr/bin/env python3
"""Dice of A4 on the part of the frame that a crop shows (Section S4.10 of the paper).

    python3 analysis/crop_dice.py                          the means and intervals from release/shape/true_shape/crop_dice.csv
    python3 analysis/crop_dice.py --eval FOLDER [FOLDER ...] --data DATA --out OUT.csv
                                                           that file again, from masks.npz of the nine runs and the true masks

A network that is trained on cropped frames sees only the central 202 of the 256 columns of an image, so its masks can be
compared with those of the other runs only there. The images are the 156 mask images that both splits test on. FOLDER holds
the eval/ folders that the training notebooks write (benchmark__abl_A4__s42 and so on), DATA the four release folders.
Intervals are 95% bootstrap intervals over whole recordings (5,000 resamples).
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
STORED = os.path.join(ROOT, 'release', 'shape', 'true_shape', 'crop_dice.csv')
RUNS = {'squeezed': 'benchmark', 'cropped': 'benchmarkcrop', 'padded': 'benchmarkpad'}
SEEDS = (42, 1, 2)


def seen_columns(width=1295 / 1026):
    """the columns of the 256 grid that the central square of a frame of this width covers, as in scripts/shape_eval.py"""
    x = (np.arange(256.0) + 0.5 - 128) * width + 128 - 0.5
    return (x >= -0.5) & (x <= 255.5)


def true_mask(release, image, data):
    from PIL import Image
    if release == 'PSFHS':
        import SimpleITK as sitk
        hit = glob.glob(os.path.join(data, 'PSFHS*', '**', 'label_mha', image + '.mha'), recursive=True)
        a = np.squeeze(sitk.GetArrayFromImage(sitk.ReadImage(hit[0])))
        m = Image.fromarray(((a > a.min()) * 255).astype(np.uint8), mode='L')
    else:
        where = ('JNU_IFM_dataset', 'enhance_mask', image + '_mask.png') if release == 'JNU-IFM' else ('MF_Video', 'val*', 'val', 'seg', image + '.png')
        m = Image.open(glob.glob(os.path.join(data, *where))[0]).convert('L')
    return np.asarray(m.resize((256, 256), Image.NEAREST)) > 0


def dice(a, b):
    return (2 * (a & b).sum() + 1e-5) / (a.sum() + b.sum() + 1e-5)


def from_masks(folders, data):
    old, cols = pd.read_csv(STORED, dtype={'image': str}), seen_columns()
    out = old[['release', 'image', 'recording_group']].copy()
    keys = list(zip(out.release, out.image))
    truth = [true_mask(*k, data) for k in keys]
    out['mask_share_seen'] = [round((t & cols).sum() / t.sum(), 6) for t in truth]
    for kind, name in RUNS.items():
        for s in SEEDS:
            hit = [h for f in folders for h in glob.glob(os.path.join(f, '**', f'{name}__abl_A4__s{s}', 'masks.npz'), recursive=True)]
            if not hit:
                sys.exit(f'{name}__abl_A4__s{s}/masks.npz not found')
            z = np.load(hit[0])
            at = {k: i for i, k in enumerate(zip(z['release'], z['image']))}
            pred = [np.unpackbits(z['bits'][at[k]]).reshape(256, 256).astype(bool) for k in keys]
            out[f'dice_{kind}_seed{s}'] = [round(dice(p & cols, t & cols), 6) for p, t in zip(pred, truth)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--eval', nargs='+')
    ap.add_argument('--data')
    ap.add_argument('--out')
    a = ap.parse_args()
    if a.eval:
        d = from_masks(a.eval, a.data)
        old = pd.read_csv(STORED, dtype={'image': str})
        num = [c for c in d if c.startswith(('dice', 'mask'))]
        print('largest difference to the stored file:', float((d[num] - old[num]).abs().to_numpy().max()))
        if a.out:
            d.to_csv(a.out, index=False)
    else:
        d = pd.read_csv(STORED, dtype={'image': str})
    mean = {k: d[[f'dice_{k}_seed{s}' for s in SEEDS]].mean(axis=1).to_numpy() for k in RUNS}
    groups = [np.flatnonzero(d.recording_group == g) for g in sorted(set(d.recording_group))]
    print(f'{len(d)} images of {len(groups)} recordings, {int(seen_columns().sum())} of 256 columns, {100 * d.mask_share_seen.mean():.1f}% of the true mask')
    for k in ('cropped', 'padded'):
        x = mean[k] - mean['squeezed']
        total, count = np.array([x[g].sum() for g in groups]), np.array([len(g) for g in groups])
        pick = np.random.default_rng(0).integers(0, len(groups), (5000, len(groups)))
        lo, hi = np.percentile(total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])
        print(f'{k} frames {mean[k].mean():.4f}, squeezed frames {mean["squeezed"].mean():.4f}, difference {x.mean():+.4f} ({lo:+.4f} to {hi:+.4f})')


if __name__ == '__main__':
    main()
