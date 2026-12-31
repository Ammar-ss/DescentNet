#!/usr/bin/env python3
"""Copies of test images in the MICCAI 2023 challenge set and in random splits of it (Finding 1, Table 9 and Section S1.1)

The 5,101 images of the challenge are the 1,358 images of PSFHS, which keep their challenge numbers 03744 to 05101, and the 3,743
JNU-IFM frames that show both structures (frame class 6 of the release). The first 4,000 are the official training images, 04001 to
04401 the first and 04402 to 05101 the second official test set. The script compares the 64 x 64 thumbnails that audit/step6.py
saves, by Pearson correlation. A duplicate is a pair at r >= 0.99 and a near-copy one at r >= 0.95. PSFHS names no patients, so
the patient of a PSFHS image is known only when it has a duplicate among the frames of JNU-IFM (release/overlap/image_matches.csv.gz).

  python3 audit/challenge_set.py THUMBS.npz release/split release/challenge

It writes
  test_images.csv                   the 1,101 official test images with their closest training image
  test_images_with_duplicate.csv    the 120 of them that have a duplicate in the official training set
  splits.csv                        the share of test images with a copy, and from a known patient, in training (1,000 random splits)
It needs numpy, no GPU and no image, and takes a few minutes.
"""
import csv
import gzip
import os
import re
import sys

import numpy as np

DRAWS = 1000


def read(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def stem(p):
    return os.path.splitext(os.path.basename(str(p).replace('\\', '/')))[0]


def main(thumbs, split_dir, out):
    os.makedirs(out, exist_ok=True)
    z = np.load(thumbs, allow_pickle=True)                       # the image names are stored as an object array
    both = {stem(r['image']) for r in read(os.path.join(split_dir, 'benchmark_split.csv')) if r['release'] == 'JNU-IFM' and str(r['jnu_frame_label']).split('.')[0] == '6'}
    patient = {r['video']: int(r['patient']) for r in read(os.path.join(split_dir, 'jnu_ifm_patients.csv'))}
    jk, pk = [stem(k) for k in z['JNU-IFM__keys']], [stem(k) for k in z['PSFHS__keys']]
    ji = sorted((i for i, k in enumerate(jk) if k in both), key=lambda i: jk[i])
    pi = sorted(range(len(pk)), key=lambda i: int(pk[i]))
    names = [jk[i] for i in ji] + [pk[i] for i in pi]
    T = np.concatenate([z['JNU-IFM__T'][ji], z['PSFHS__T'][pi]]).astype(np.float32)
    T -= T.mean(1, keepdims=True)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    R = T @ T.T
    np.fill_diagonal(R, -1)
    dup, near, n = R >= .99, R >= .95, len(names)
    jnu = np.arange(n) < len(ji)
    number = np.array([0] * len(ji) + [int(pk[i]) for i in pi])
    with gzip.open(os.path.join(split_dir, '..', 'overlap', 'image_matches.csv.gz'), 'rt', newline='', encoding='utf-8') as f:
        shown = {stem(r['image']): patient[stem(r['closest image there']).split('_')[0]] for r in csv.DictReader(f)
                 if r['dataset'] == 'PSFHS' and r['other dataset'] == 'JNU-IFM' and float(r['correlation']) >= .99}
    pat = np.array([patient[re.split('_', k)[0]] for k in names[:len(ji)]] + [shown.get(pk[i], -1) for i in pi])
    A = np.arange(n)
    train, test = A[number <= 4000], A[number > 4000]
    print(f'{len(ji)} JNU-IFM frames with both structures, {len(pi)} PSFHS images, {len(train)} official training and {len(test)} test images')

    def share(tr, te):
        """share (%) of the test images with a duplicate, with a near-copy and from a known patient in training"""
        return (100 * dup[np.ix_(te, tr)].any(1).mean(), 100 * near[np.ix_(te, tr)].any(1).mean(),
                100 * np.isin(pat[te], np.unique(pat[tr][pat[tr] >= 0])).mean())

    # the official test images
    C = R[np.ix_(test, train)]
    best = C.argmax(1)
    rows = [dict(image=names[t], official_test_set=1 if number[t] <= 4401 else 2, closest_training_image=names[train[b]],
                 closest_release='JNU-IFM' if jnu[train[b]] else 'PSFHS', correlation=f'{C[i, b]:.4f}',
                 duplicate=int(C[i, b] >= .99), near_copy=int(C[i, b] >= .95)) for i, (t, b) in enumerate(zip(test, best))]
    for name, keep in (('test_images', rows), ('test_images_with_duplicate', [r for r in rows if r['duplicate']])):
        with open(os.path.join(out, name + '.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(keep)
        print(f'{name}.csv: {len(keep)} images')

    # the ways to split the images
    table = []

    def add(name, n_test, values):
        v = np.array(values, float).reshape(-1, 3)
        sd = v.std(0, ddof=1) if len(v) > 1 else np.full(3, np.nan)
        table.append(dict(split=name, test_images=n_test, draws=len(v), **{f'{k}{e}': '' if x != x else f'{x:.3f}' for e, y in (('_pct', v.mean(0)), ('_sd', sd))
                                                                            for k, x in zip(('duplicate', 'near_copy', 'known_patient'), y)}))
        print('  ' + ', '.join(f'{k} {x}' for k, x in table[-1].items()))

    add('official', len(test), share(train, test))
    second = A[number > 4401]
    add('official, second test set only', len(second), share(train, second))

    def drawn(name, pool, n_train, first_test, rng=None):
        rng = rng or np.random.default_rng(42)
        v = []
        for _ in range(DRAWS):
            p = rng.permutation(pool)
            v.append(share(p[:n_train], p[first_test:]))
        add(name, len(pool) - first_test, v)

    g = np.random.default_rng(42)                                # one stream for these two, as for the paper
    drawn('by image, all 5,101', A, 3571, 4081, g)
    drawn('by image, JNU-IFM', A[jnu], 2930, 3220, g)
    drawn('by image, training set', train, 3200, 3200)
    add('JNU-IFM to PSFHS', int((~jnu).sum()), share(A[jnu], A[~jnu]))
    k = int((~jnu).sum())
    drawn('by image, PSFHS alone, 70/15/15', A[~jnu], int(.7 * k), int(.85 * k))
    with open(os.path.join(out, 'splits.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:4])
