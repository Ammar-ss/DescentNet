#!/usr/bin/env python3
"""Are there shared images that the plain thumbnail correlation misses because a copy was cropped, shifted or mirrored?

The search of the paper compares 64 x 64 thumbnails pixel by pixel, so a copy that was cut by a few percent, moved
or mirrored falls below its thresholds. This script repeats the search after undoing such changes. Every test image
is compared with every training image as it is, mirrored, with one of the two zoomed so that 1, 2 or 3 thumbnail
pixels per side are cut (1.6, 3.1 and 4.7%), with both changes, and shifted by 1 or 2 thumbnail pixels in eight
directions, 30 ways in all. The highest correlation over the 30 is kept.

Taking the highest of 30 values raises the correlation of unrelated images too. The same search is therefore run on
JNU-IFM frames of different patients (videos three or more days apart), and on copies made here from 240 images.

  python3 audit/altered_copies.py THUMBS.npz release/split OUT_FOLDER [DATA_FOLDER]

THUMBS.npz is the file of audit/step6.py. Without DATA_FOLDER the made copies are left out. CPU only, a few minutes.
"""
import csv
import datetime as dt
import glob
import os
import re
import sys
import time

import cv2
import numpy as np

SETS = ['PSFHS', 'JNU-IFM', 'MFV-train', 'MFV-val', 'MFV-test', 'IUGC25-train-labelled', 'IUGC25-val', 'IUGC25-test']
ROOTS = [('data/PSFHS_10969427/', 'PSFHS'), ('data/JNU_IFM_dataset/', 'JNU-IFM'), ('cache/mfv_frames_train/', 'MFV-train'),
         ('cache/mfv_frames_val/', 'MFV-val'), ('cache/mfv_frames_test/', 'MFV-test'),
         ('data/IUGC_Ultrasound_Dataset/Dataset/Training/Labeled cases/', 'IUGC25-train-labelled'),
         ('data/IUGC_Ultrasound_Dataset/Dataset/Validation/', 'IUGC25-val'), ('data/IUGC_Ultrasound_Dataset/Dataset/Testing/', 'IUGC25-test')]
WHEN = re.compile(r'(20\d{6})T(\d{6})')


def zoom(c):
    return lambda X: np.stack([cv2.resize(x[c:64 - c, c:64 - c], (64, 64), interpolation=cv2.INTER_LINEAR) for x in X])


def window(dy, dx):
    return lambda X: X[:, max(dy, 0):64 + min(dy, 0), max(dx, 0):64 + min(dx, 0)]


def same(X):
    return X


def mirror(X):
    return X[:, :, ::-1]


def ways():
    """(name, change of the test image, change of the training image)"""
    out = [('as is', same, same), ('mirrored', mirror, same)]
    for c in (1, 2, 3):
        out += [(f'training image cut by {c}', same, zoom(c)), (f'test image cut by {c}', zoom(c), same),
                (f'mirrored, training image cut by {c}', mirror, zoom(c)), (f'mirrored, test image cut by {c}', lambda X, c=c: mirror(zoom(c)(X)), same)]
    for s in (1, 2):
        out += [(f'shifted by {dy * s},{dx * s}', window(dy * s, dx * s), window(-dy * s, -dx * s))
                for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    return out


def unit(X):
    V = np.ascontiguousarray(X, np.float32).reshape(len(X), -1)
    V = V - V.mean(1, keepdims=True)
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-8)


def search(Q, R, block=None):
    """highest correlation of every query over all references and ways; block(i0, i1) marks pairs to skip"""
    best, arg, how = np.full(len(Q), -2, np.float32), np.zeros(len(Q), int), np.zeros(len(Q), int)
    plain = None
    for w, (_, fq, fr) in enumerate(ways()):
        A, B = unit(fq(Q)), unit(fr(R))
        for k in range(0, len(A), 512):
            s = A[k:k + 512] @ B.T
            if block is not None:
                s[block(k, k + 512)] = -2
            j = s.argmax(1)
            v = s[np.arange(len(j)), j]
            m = v > best[k:k + 512]
            best[k:k + 512][m], arg[k:k + 512][m], how[k:k + 512][m] = v[m], j[m], w
        if w == 0:
            plain = best.copy()
    return plain, best, arg, how


def main(thumbs, split, out, data=None):
    os.makedirs(out, exist_ok=True)
    names = [w[0] for w in ways()]
    t0 = time.time()
    z = np.load(thumbs, allow_pickle=True)                       # the image names are stored as an object array
    T, ix, key = [], {}, []
    for n in SETS:
        A = z[n + '__T'].astype(np.float32)
        for k in z[n + '__keys']:
            ix[n, str(k)] = len(key)
            key.append((n, str(k)))
        T.append(A)
    T = np.concatenate(T).reshape(-1, 64, 64)
    print(len(T), 'thumbnails', flush=True)
    summary = []

    def report(label, plain, best, extra=''):
        r = dict(search=label, n=len(best), duplicate_as_is=int((plain >= .99).sum()), duplicate_any=int((best >= .99).sum()),
                 near_copy_as_is=int((plain >= .95).sum()), near_copy_any=int((best >= .95).sum()), highest_as_is=round(float(plain.max()), 4),
                 highest_any=round(float(best.max()), 4), median_any=round(float(np.median(best)), 4), note=extra)
        summary.append(r)
        print(r, f'{time.time() - t0:.0f} s', flush=True)

    def per_image(name, q, ref, plain, best, arg, how):
        with open(os.path.join(out, name), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['subset', 'image', 'r_as_is', 'r_highest', 'way', 'training_subset', 'training_image'])
            for i, p, b, j, h in zip(q, plain, best, arg, how):
                w.writerow([*key[i], round(float(p), 5), round(float(b), 5), names[h], *key[ref[j]]])

    # 1. the earlier split
    q, ref = [], []
    for r in csv.DictReader(open(os.path.join(split, 'paper_split.csv'))):
        i = next((ix.get((s, r['image'][len(a):])) for a, s in ROOTS if r['image'].startswith(a)), None)
        if i is not None and r['split'] in ('test', 'train'):
            (q if r['split'] == 'test' else ref).append(i)
    p, b, a, h = search(T[q], T[ref])
    report('earlier split, test against training', p, b, f'{len(ref)} training images')
    per_image('earlier_split_test.csv', q, ref, p, b, a, h)
    held = [i for i, k in enumerate(key) if k[0] == 'IUGC25-test']
    other = [i for i in ref if key[i][0] != 'IUGC25-test']
    p, b, a, h = search(T[held], T[other])
    report('held-out images against the labelled training images of the earlier split', p, b, f'{len(other)} training images')

    # 2. the de-duplicated split
    rows = list(csv.DictReader(open(os.path.join(split, 'benchmark_split.csv'))))
    q = [ix[r['subset'], r['image']] for r in rows if r['split'] == 'test']
    ref = [ix[r['subset'], r['image']] for r in rows if r['split'] != 'test']
    p, b, a, h = search(T[q], T[ref])
    report('de-duplicated split, test against training and validation', p, b, f'{len(ref)} training and validation images')
    per_image('deduplicated_split_test.csv', q, ref, p, b, a, h)

    # 3. pairs that cannot be copies: JNU-IFM frames of videos three or more days apart
    j = [i for i, k in enumerate(key) if k[0] == 'JNU-IFM' and WHEN.search(k[1])]
    day = np.array([(dt.datetime.strptime(WHEN.search(key[i][1]).group(1), '%Y%m%d').date() - dt.date(2000, 1, 1)).days for i in j])
    p, b, a, h = search(T[j], T[j], lambda x, y: np.abs(day[x:y, None] - day[None, :]) < 3)
    report('different patients, JNU-IFM videos three or more days apart', p, b)

    # 4. copies made here
    if data:
        rng = np.random.default_rng(0)
        files = []
        for sub, n in (('JNU_IFM_dataset/image/*.png', 120), ('IUGC_Ultrasound_Dataset/Dataset/Testing/**/*.[pj][np]g', 120)):
            f = sorted(glob.glob(os.path.join(data, sub), recursive=True))
            files += [f[i] for i in rng.choice(len(f), n, replace=False)]
        thumb = lambda x: cv2.resize(x, (64, 64), interpolation=cv2.INTER_AREA)
        made = {k: [] for k in ('mirrored', 'cropped by 2% per side', 'cropped by 5% per side', 'shifted by 3%', 'mirrored and cropped by 2%')}
        orig = []
        for f in files:
            x = cv2.imread(f, 0).astype(np.float32)
            H, W = x.shape
            cut = lambda s: x[round(s * H):H - round(s * H), round(s * W):W - round(s * W)]
            M = np.float32([[1, 0, .03 * W], [0, 1, .03 * H]])
            orig.append(thumb(x))
            for k, y in zip(made, (x[:, ::-1], cut(.02), cut(.05), cv2.warpAffine(x, M, (W, H)), cut(.02)[:, ::-1])):
                made[k].append(thumb(np.ascontiguousarray(y)))
        orig = np.stack(orig)
        off = ~np.eye(len(orig), dtype=bool)
        for k, X in made.items():
            p, b, a, h = search(orig, np.stack(X), lambda x, y: off[x:y])
            report('made copies, ' + k, p, b)
    with open(os.path.join(out, 'summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, summary[0])
        w.writeheader()
        w.writerows(summary)


if __name__ == '__main__':
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    main(*sys.argv[1:])
