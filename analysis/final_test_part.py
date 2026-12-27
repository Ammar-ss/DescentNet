#!/usr/bin/env python3
"""Scores on the final test part of the de-duplicated split (Tables S15, S24 and S33)

The split was drawn with 2,830 test images. 326 of them were set aside later (release/split/test_set_aside.csv), so 2,504
remain, 1,620 with masks and 966 with landmarks. This script scores the stored results of every run again on these images,
and on the strict set, which also leaves out the images with a training or validation image at 0.90 <= r < 0.95.

  python3 analysis/final_test_part.py [--out release/single_run]

It reads release/split, release/retraining and release/zoom_range and needs no image and no GPU.
"""
import argparse
import csv
import glob
import io
import os
import zipfile

import numpy as np

NETS = [('main', 'DescentNet'), ('abl_A4', 'A4'), ('abl_A4_scale', 'A4 + scale aug.'), ('seg_unet', 'U-Net'), ('seg_nnunet', 'nnU-Net-style'),
        ('seg_transunet', 'TransUNet-style'), ('seg_vmunet', 'VM-UNet-style'), ('lmk_phdnet', 'PHD-Net-style'), ('lmk_hrnet_w32', 'HRNet-style')]


def stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def in_zips(folder, end):
    """(run folder or file name, rows) of every table in the result zips of a folder whose name ends with `end`."""
    for z in sorted(glob.glob(os.path.join(folder, '*.zip'))):
        with zipfile.ZipFile(z) as f:
            for n in f.namelist():
                if n.endswith(end):
                    yield n, list(csv.DictReader(io.TextIOWrapper(f.open(n))))


def run_name(n):
    return n.split('/')[-2].replace('zoomrange__', 'benchmark__').replace('zoom__', 'benchmark__')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--release', default='release')
    ap.add_argument('--out', default='release/single_run')
    a = ap.parse_args()
    R = a.release
    test = {(r['release'], stem(r['image'])) for r in rows(f'{R}/split/benchmark_split.csv') if r['split'] == 'test'}
    aside = {(r['release'], stem(r['image'])) for r in rows(f'{R}/split/test_set_aside.csv')}
    near = {(r['release'], stem(r['image'])) for r in rows(f'{R}/split/test_near_threshold.csv')}
    final = test - aside
    strict = final - near
    print(f'{len(test)} images drawn for the test part, {len(aside)} set aside, {len(final)} left, {len(strict)} in the strict set')
    score, zoom = {}, {}
    for n, t in in_zips(f'{R}/retraining', '/per_image.csv'):
        score[run_name(n)] = {(r['release'], r['image']): r for r in t}
    for folder in (f'{R}/zoom_range/results', f'{R}/retraining'):
        for n, t in in_zips(folder, 'zoom.csv'):
            for r in t:
                if r.get('dice') not in ('', None):
                    zoom.setdefault(run_name(n), {}).setdefault(f"{float(r['zoom']):g}", {})[r['release'], r['image']] = float(r['dice'])
    os.makedirs(a.out, exist_ok=True)
    with open(f'{a.out}/final_test_part.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['network', 'seed', 'measure', 'images', 'mean', 'sd', 'images_strict', 'mean_strict', 'sd_strict'])
        for k, name in NETS:
            for s in (42, 1, 2):
                t = score[f'benchmark__{k}__s{s}']
                for col in ('dice', 'landmark_error_px'):
                    v = [np.array([float(t[i][col]) for i in keep if i in t and t[i].get(col) not in ('', None)]) for keep in (final, strict)]
                    if len(v[0]):
                        d = 5 if col == 'dice' else 4
                        w.writerow([name, s, col] + [c for x in v for c in (len(x), f'{x.mean():.{d}f}', f'{x.std(ddof=1):.{d}f}')])
                        print(f'{name:16s} seed {s:<2d} {col:17s} ' + '   '.join(f'{x.mean():.4f} +- {x.std(ddof=1):.4f} ({len(x)})' for x in v))
    with open(f'{a.out}/final_test_part_zoom.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['network', 'seed', 'zoom', 'images', 'dice_change'])
        for k, name in NETS[:3]:
            for s in (42, 1, 2):
                r = f'benchmark__{k}__s{s}'
                for z in ('0.6', '0.7', '0.8', '1.25', '1.35', '1.5'):
                    d = np.array([x - float(score[r][i]['dice']) for i, x in zoom[r][z].items() if i in final and score[r].get(i, {}).get('dice') not in ('', None)])
                    w.writerow([name, s, z, len(d), f'{d.mean():.5f}'])


if __name__ == '__main__':
    main()
