#!/usr/bin/env python
"""Score your own predictions on the de-duplicated benchmark, with the metrics of the paper.

    python scripts/score_benchmark.py --landmarks my_points.csv --masks my_masks/ --out my_scores/

The ground truth is read from your copies of the four releases (configs/config.yaml), in the landmark order of
release/LANDMARK_CONVENTION.md and on the 256 x 256 grid that the paper scores on. By default the test split is
scored without the 333 images of release/split/test_set_aside.csv, as in the paper (--keep-set-aside scores them too).

--landmarks   CSV with one row per image: release, image, PS1_x, PS1_y, PS2_x, PS2_y, FH2_x, FH2_y (FH1_x, FH1_y optional),
              in pixels of the 256 x 256 grid. release and image are written as in release/split/benchmark_split.csv
              (release: PSFHS, JNU-IFM, MF-Video or IUGC 2025; image: the file name, a path is fine).
--masks       folder of PNG masks named <image without extension>.png, any size; any non-zero pixel is foreground.
              The masks are scored against the merged mask of the pubic symphysis and the fetal head.

Writes per_image.csv and summary.csv to --out and prints the summary: per release the number of images, the mean
landmark error (px), the share of points within 4 px, the mean absolute AoP error (degrees), Dice and HD95 on the mask
outlines (px). Images of the split without a prediction are counted as missing, not skipped silently.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')]

RELEASE_CODE = {'PSFHS': 'PSFHS', 'JNU-IFM': 'JNU-IFM', 'MF-Video': 'MF-Video', 'IUGC 2025': 'IUGC2024', 'IUGC2024': 'IUGC2024'}
RELEASE_NAME = {'PSFHS': 'PSFHS', 'JNU-IFM': 'JNU-IFM', 'MF-Video': 'MF-Video', 'IUGC2024': 'IUGC 2025'}
POINTS = ('PS1', 'PS2', 'FH1', 'FH2')


def stem(path):
    return os.path.splitext(os.path.basename(str(path).replace('\\', '/')))[0]


def aop(ps1, ps2, fh2):
    a, b = np.asarray(ps1, float) - ps2, np.asarray(fh2, float) - ps2
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def valid(v):
    return v is not None and len(v) == 2 and all(np.isfinite(float(x)) for x in v) and 0 <= v[0] < 256 and 0 <= v[1] < 256


def without_set_aside(samples, path=None):
    """the samples without the test images that were set aside after the split was drawn"""
    import csv
    with open(path or os.path.join(ROOT, 'release', 'split', 'test_set_aside.csv'), newline='', encoding='utf-8') as fh:
        aside = {(RELEASE_CODE[r['release']], stem(r['image'])) for r in csv.DictReader(fh)}
    return [s for s in samples if (s['dataset'], stem(s['image_path'])) not in aside]


def read_mask(path, size=256):
    from PIL import Image
    m = Image.open(path).convert('L').resize((size, size), Image.NEAREST)
    return np.array(m) > 0


def score(samples, points=None, masks_dir=None, gt_mask=None):
    """samples: ground-truth sample dicts of the loader (dataset, image_path, landmarks on the 256 grid,
    segmentation_path, task). points: {(dataset, stem): {name: (x, y)}}. gt_mask: function sample -> bool array.
    As in scripts/evaluate.py, the landmark error of an image is the mean over its labelled points, and the share
    within 4 px is taken over all points together."""
    from descentnet.metrics import seg_metrics_full
    try:
        from descentnet.data import _is_valid_coord as ok      # the loader's own test of a labelled point
    except ImportError:
        ok = valid
    rows = []
    for s in samples:
        key = (s['dataset'], stem(s['image_path']))
        r = dict(release=RELEASE_NAME.get(s['dataset'], s['dataset']), image=key[1])
        task = s.get('task', {})
        if task.get('has_landmarks') and points is not None:
            gt = s.get('landmarks') or {}
            pr = points.get(key)
            if pr is None:
                r['landmarks'] = 'missing'
            else:
                labelled = [n for n in POINTS if ok(gt.get(n))]
                errs = [float(np.linalg.norm(np.subtract(pr[n], gt[n]))) for n in labelled if pr.get(n) is not None]
                r['points_missing'] = len(labelled) - len(errs)
                if errs:
                    r.update(landmark_error_px=float(np.mean(errs)), points=len(errs),
                             points_within_4px=int(sum(e <= 4.0 for e in errs)))
                if all(ok(gt.get(n)) for n in ('PS1', 'PS2', 'FH2')) and all(pr.get(n) is not None for n in ('PS1', 'PS2', 'FH2')):
                    a_gt, a_pr = aop(gt['PS1'], gt['PS2'], gt['FH2']), aop(pr['PS1'], pr['PS2'], pr['FH2'])
                    r.update(aop_true_deg=a_gt, aop_pred_deg=a_pr, aop_abs_error_deg=abs(a_pr - a_gt))
        if task.get('has_segmentation') and masks_dir is not None:
            p = os.path.join(masks_dir, key[1] + '.png')
            if not os.path.exists(p):
                r['mask'] = 'missing'
            else:
                m = seg_metrics_full(read_mask(p), gt_mask(s))
                r.update(dice=float(m['dice']), hd95_px=float(m['hd95']))
        rows.append(r)
    return rows


def summarise(rows):
    import pandas as pd
    d = pd.DataFrame(rows)
    out = []
    for rel, g in list(d.groupby('release')) + [('all', d)]:
        o = dict(release=rel, images=len(g))
        for col in ('landmark_error_px', 'aop_abs_error_deg', 'dice', 'hd95_px'):
            if col in g and g[col].notna().any():
                o[col] = float(g[col].mean())
                o['n_' + col] = int(g[col].notna().sum())
        if 'points' in g and g['points'].notna().any():
            o['within_4px'] = float(g['points_within_4px'].sum() / g['points'].sum())
            o['n_points'] = int(g['points'].sum())
        if 'points_missing' in g:
            o['points_missing'] = int(g['points_missing'].fillna(0).sum())
        for miss in ('landmarks', 'mask'):
            if miss in g:
                o['missing_' + miss] = int((g[miss] == 'missing').sum())
        out.append(o)
    out = pd.DataFrame(out)
    for c in out.columns:
        if c == 'images' or c.startswith(('n_', 'missing_', 'points_')):
            out[c] = out[c].astype('Int64')
    return out


def read_points(path):
    import pandas as pd
    d = pd.read_csv(path)
    pts = {}
    for r in d.to_dict('records'):
        rel = RELEASE_CODE.get(str(r['release']).strip())
        if rel is None:
            raise SystemExit(f"unknown release {r['release']!r}: use PSFHS, JNU-IFM, MF-Video or IUGC 2025")
        p = {}
        for n in POINTS:
            if f'{n}_x' in r and f'{n}_y' in r and np.isfinite(r[f'{n}_x']) and np.isfinite(r[f'{n}_y']):
                p[n] = (float(r[f'{n}_x']), float(r[f'{n}_y']))
        pts[(rel, stem(r['image']))] = p
    return pts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--landmarks', help='CSV of predicted points (see above)')
    ap.add_argument('--masks', help='folder of predicted masks (see above)')
    ap.add_argument('--split', default='test', choices=('train', 'val', 'test'))
    ap.add_argument('--keep-set-aside', action='store_true', help='score the 333 test images that the paper leaves out as well')
    ap.add_argument('--out', default='benchmark_scores')
    a = ap.parse_args(argv)
    if not a.landmarks and not a.masks:
        ap.error('give --landmarks, --masks or both')
    os.environ['DN_SPLIT'] = 'benchmark'
    from descentnet import config as C
    from descentnet import data as D
    samples = D.load_all_datasets(C.PATHS, benchmark=True)
    tr, va, te = D.benchmark_split(samples, C.BENCHMARK_SPLIT_FILE)
    part = {'train': tr, 'val': va, 'test': te}[a.split]
    if a.split == 'test' and not a.keep_set_aside:
        part = without_set_aside(part)
    reader = D.DNDataset([], augment=False, shape='')          # the truth stays on the plain grid, whatever DN_SHAPE says
    gt_mask = lambda s: reader._load_mask(s.get('segmentation_path') or s.get('mask_path')) > 0.5
    rows = score(part, read_points(a.landmarks) if a.landmarks else None, a.masks, gt_mask)
    os.makedirs(a.out, exist_ok=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(a.out, 'per_image.csv'), index=False)
    summ = summarise(rows)
    summ.to_csv(os.path.join(a.out, 'summary.csv'), index=False)
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(summ.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
