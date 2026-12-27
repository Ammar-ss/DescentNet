#!/usr/bin/env python3
"""The AoP of every label as stored and with the width of the image restored (Finding 3, Tables S11 and S28)

MF-Video, PSFHS and most labelled images of IUGC 2025 were squeezed to about 79% of their width (audit/image_shape.py). An
angle changes when only one axis is scaled, so this script multiplies the x coordinates by 1295/1026 = 1.262 and computes the
AoP again. The official test images of IUGC 2025 and batch 4 of its validation images keep the true shape and are not changed.

  python3 audit/label_angles.py --out release/shape/labels_shape.csv

It reads landmarks.json of MF-Video and the label files of IUGC 2025 from the unpacked releases (configs/config.yaml), and
release/split/ for the training parts of the two splits. It needs no image and no GPU and takes a few seconds.
"""
import argparse
import collections
import csv
import glob
import json
import os
import re
import sys

import numpy as np

K = 1295 / 1026
COLUMNS = ['release', 'image', 'PS1_x', 'PS1_y', 'PS2_x', 'PS2_y', 'FH2_x', 'FH2_y', 'aop_in_file', 'aop_recomputed', 'aop_width_restored', 'squeezed']


def aop(ps1, ps2, fh2, k=1.):
    """Angle at PS2 in degrees after the x coordinates were multiplied by k."""
    p, q, f = (np.array([v[0] * k, v[1]], float) for v in (ps1, ps2, fh2))
    a, b = p - q, f - q
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def numbers(s):
    return tuple(map(float, re.findall(r'[-\d.]+', s)))


def find(root, *parts):
    hits = sorted(glob.glob(os.path.join(root, '**', *parts), recursive=True))
    if not hits:
        sys.exit(f'{os.path.join(*parts)} not found under {root}')
    return hits[0]


def labels(P):
    """(release, image name) -> PS1, PS2, FH2 in the checked order and the AoP value of the release."""
    L = collections.OrderedDict()
    for s in ('train', 'val', 'test'):
        for name, r in json.load(open(find(P['MFVIDEO'], s, 'seg', 'landmarks.json'))).items():
            if not r.get('ps_points') or not r.get('aop_tangency'):
                continue
            (y1, x1), (y2, x2), (y3, x3) = r['ps_points'][0], r['ps_points'][1], r['aop_tangency']      # stored as (y, x)
            L['MF-Video', os.path.splitext(os.path.basename(name))[0]] = ((float(x1), float(y1)), (float(x2), float(y2)), (float(x3), float(y3)), float(r['aop']))
    for r in csv.DictReader(open(find(P['IUGC'], 'Training', 'Labeled cases', 'label.csv'))):          # the two ends in reverse
        L['IUGC 2025', r['Filename'][:-4]] = (numbers(r['PS2']), numbers(r['PS1']), numbers(r['FH1']), float(r['AOP']))
    for part in ('Validation', 'Testing'):
        a = {r['Filename']: float(r['AOP']) for r in csv.DictReader(open(find(P['IUGC'], part, 'aop_results.csv')))}
        for r in csv.DictReader(open(find(P['IUGC'], part, 'landmarks_data.csv'))):
            L['IUGC 2025 ' + part, r['Filename'][:-4]] = (numbers(r['PS2']), numbers(r['PS1']), numbers(r['AOP Tangency']), a[r['Filename']])
    return L


def is_squeezed(release, image):
    return not (release.endswith('Testing') or (release.endswith('Validation') and image.startswith('4_')))


def matcher(R):
    """Function that gives the label of a row of a split list, or None. The lists name the MF-Video frames by video and frame."""
    frames, videos = {}, {}
    for release, image in R:
        if release == 'MF-Video':
            m = re.fullmatch(r'(.+)_(\d+)_\d+', image)
            if m:
                frames[m[1], int(m[2])] = (release, image)
            else:
                videos.setdefault(re.sub(r'_\d+$', '', image), []).append((release, image))

    def look(row):
        release, path = row.get('release') or row['dataset'], (row.get('subset', '') + '/' + row['image']).lower()
        image = os.path.splitext(os.path.basename(row['image']))[0]
        if release == 'MF-Video':
            if (release, image) in R:
                return release, image
            m = re.fullmatch(r'(.+)_(\d{6})', image)
            if m and (m[1], int(m[2])) in frames:
                return frames[m[1], int(m[2])]
            hits = videos.get(image, [])
            return hits[0] if len(hits) == 1 else None
        if release.startswith('IUGC'):
            part = ' Testing' if 'testing' in path or 'iugc25-test' in path else ' Validation' if 'validation' in path or 'iugc25-val' in path else ''
            return ('IUGC 2025' + part, image) if ('IUGC 2025' + part, image) in R and part != ' Testing' else None
        return None
    return look


def report(name, x):
    x = np.array(x)
    d = x[:, 1] - x[:, 0]
    print(f'{name:38s} n {len(x):5,}  mean {x[:, 0].mean():6.1f} -> {x[:, 1].mean():6.1f}  shift {d.mean():+.2f} +- {d.std(ddof=1):.2f} ({d.min():+.1f} to {d.max():+.1f})'
          f'  at least 120: {(x[:, 0] >= 120).sum()} -> {(x[:, 1] >= 120).sum()}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='release/shape/labels_shape.csv')
    ap.add_argument('--splits', default='release/split')
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
    from descentnet import config as C
    L = labels(C.PATHS)
    R = collections.OrderedDict()
    for (release, image), (p, q, f, v) in L.items():
        s = is_squeezed(release, image)
        R[release, image] = (aop(p, q, f), aop(p, q, f, K if s else 1.), s, p, q, f, v)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w', newline='') as h:
        w = csv.writer(h)
        w.writerow(COLUMNS)
        for (release, image), (x, y, s, p, q, f, v) in R.items():
            w.writerow([release, image, *[f'{c:g}' for t in (p, q, f) for c in t], f'{v:.4f}', f'{x:.4f}', f'{y:.4f}', int(s)])
    print(f'{len(R)} labels, median difference to the AoP values of the releases {np.median([abs(r[0] - r[6]) for r in R.values()]):.3f} degrees\n')
    G = collections.OrderedDict()
    for (release, image), r in R.items():
        if release == 'MF-Video':
            k = 'MF-Video, ' + ('train' if re.match(r'20\d{6}T\d{6}', image) else 'validation' if image.startswith('test_') else 'test') + ' folder'
        elif release == 'IUGC 2025':
            k = 'IUGC 2025, labelled training images'
        else:
            k = f"IUGC 2025, {'validation' if release.endswith('Validation') else 'test'}, batch {image[0]}"
        G.setdefault(k, []).append(r[:2])
    for k, x in G.items():
        report(k, x)
    print()
    find_label = matcher(R)
    for name, part in (('earlier split', 'paper_split.csv'), ('de-duplicated split', 'benchmark_split.csv')):
        x = []
        for r in csv.DictReader(open(os.path.join(a.splits, part))):
            k = find_label(r) if r['split'] == 'train' and r.get('has_lmk', '1') == '1' else None
            if k:
                x.append(R[k][:2])
        report('training part, ' + name, x)


if __name__ == '__main__':
    main()
