#!/usr/bin/env python3
"""Which landmark order did the first networks learn? (Finding 2, Table S21)

release/shape/first_runs_points.csv.gz holds the points that nine networks predict on the 501 official test images of IUGC
2025. They had been trained on the label files as shipped, where IUGC 2025 lists the two symphysis ends in the reverse order
of MF-Video. For each network this script compares the points with the checked labels and with the same labels after the two
ends are exchanged, and gives the median place of both predicted ends along the true symphysis (1 is PS1, 0 is PS2).

  python3 analysis/held_out_orders.py [release/shape/first_runs_points.csv.gz [release/shape/labels_shape.csv]]
"""
import csv
import gzip
import sys

import numpy as np

SCALE = 256 / 512                                    # the labels refer to 512 x 512 images, the points to 256 x 256


def angle(p):
    a, b = p[:, 0] - p[:, 1], p[:, 2] - p[:, 1]
    return np.degrees(np.arccos(np.clip((a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1), -1, 1)))


def main(points='release/shape/first_runs_points.csv.gz', labels='release/shape/labels_shape.csv'):
    cols = ['PS1_x', 'PS1_y', 'PS2_x', 'PS2_y', 'FH2_x', 'FH2_y']
    truth = {r['image']: np.array([float(r[c]) for c in cols]).reshape(3, 2) * SCALE for r in csv.DictReader(open(labels)) if r['release'] == 'IUGC 2025 Testing'}
    runs = {}
    for r in csv.DictReader(gzip.open(points, 'rt')):
        runs.setdefault((r['network'], r['epoch_kept']), []).append((truth[r['image']], np.array([float(r[c]) for c in cols]).reshape(3, 2)))
    print(f"{'network':26s} epoch  checked  exchanged  place PS1  place PS2  AoP error")
    for (n, e), x in runs.items():
        t, p = (np.stack(v) for v in zip(*x))
        axis = t[:, 0] - t[:, 1]
        place = np.median(((p[:, :2] - t[:, 1:2]) * axis[:, None]).sum(-1) / (axis ** 2).sum(-1)[:, None], 0)
        d = [np.linalg.norm(p - q, axis=-1).mean() for q in (t, t[:, [1, 0, 2]])]
        print(f'{n:26s} {e:>5s} {d[0]:8.2f} {d[1]:10.2f} {place[0]:10.2f} {place[1]:10.2f} {np.abs(angle(p) - angle(t)).mean():10.1f}')


if __name__ == '__main__':
    main(*sys.argv[1:3])
