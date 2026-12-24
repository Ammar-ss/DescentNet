#!/usr/bin/env python3
"""Is a dataset that was left out of training new to the network?

For each of the four datasets this script takes the training part of the paper's earlier split without
that dataset, which is what the leave-one-dataset-out runs (`lodo_*` in release/runs/seed42) trained on,
and finds the closest training image of every image of the dataset that was left out. It needs the
thumbnails that audit/step6.py saves (thumbs.npz, 64 x 64 pixels, centred, unit length) and
release/split/paper_split.csv. Nothing is trained and no GPU is used.

  python3 audit/left_out_release.py THUMBS.npz release/split/paper_split.csv OUT.csv
"""
import csv
import os
import re
import sys

import numpy as np


def subset(path, dataset):
    """Name of the thumbnail set an image of the split belongs to."""
    if dataset in ('PSFHS', 'JNU-IFM'):
        return dataset
    if dataset == 'IUGC2024':                      # the loader's name for IUGC 2025
        return ('IUGC25-test' if '/Testing/' in path else
                'IUGC25-val' if '/Validation/' in path else 'IUGC25-train-labelled')
    return 'MFV-' + re.search(r'mfv_frames_(\w+)', path).group(1)


def main(thumbs, split_csv, out_csv):
    z = np.load(thumbs, allow_pickle=True)         # the image names are stored as an object array
    T, idx = {}, {}
    for n in map(str, z['names']):
        if n == 'IUGC25-train-unlabelled':
            continue
        T[n] = z[n + '__T'].astype(np.float32)
        for i, k in enumerate(z[n + '__keys']):
            idx[n, os.path.basename(str(k))] = i
    rows = list(csv.DictReader(open(split_csv)))
    sub = np.array([subset(r['image'], r['dataset']) for r in rows])
    V = np.stack([T[s][idx[s, os.path.basename(r['image'])]] for s, r in zip(sub, rows)])
    data = np.array([r['dataset'] for r in rows])
    part = np.array([r['split'] for r in rows])
    lmk = np.array([str(r['has_lmk']) in ('1', 'True') for r in rows])

    best = (V[part == 'test'] @ V[part == 'train'].T).max(1)
    print(f'check: {int((best >= .99).sum())} of {len(best)} in-split test images have a duplicate in training (paper: 455 of 857)')

    out = []
    for d in ('MF-Video', 'JNU-IFM', 'IUGC2024', 'PSFHS'):
        train = (part == 'train') & (data != d)
        groups = [('all', data == d)]
        if d == 'IUGC2024':
            groups += [('labelled (training and validation folders)', (data == d) & lmk),
                       ('official test folder', sub == 'IUGC25-test')]
        for name, m in groups:
            b = (V[m] @ V[train].T).max(1)
            out.append(dict(left_out='IUGC 2025' if d == 'IUGC2024' else d, images=name, n=int(m.sum()),
                            training_images=int(train.sum()), training_images_with_landmarks=int((train & lmk).sum()),
                            duplicate=int((b >= .99).sum()), duplicate_pct=round(100 * float((b >= .99).mean()), 1),
                            near_copy=int((b >= .95).sum()), near_copy_pct=round(100 * float((b >= .95).mean()), 1)))
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, out[0].keys())
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
