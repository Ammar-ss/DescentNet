#!/usr/bin/env python3
"""Which images of the four releases were squeezed? (Finding 3, Table S10)

A curved probe draws a sector whose probe line and lower edge are arcs of two circles with one centre. If only the width of
the frame was reduced, both circles become ellipses. For every image this script finds the two arcs, fits them together and
writes the factor by which the width has to be multiplied to make them round again. 1 is the true shape, and 1.26 is a frame
that was forced into a square from 1295 x 1026 pixels.

  python3 audit/image_shape.py --out release/shape/image_shape.csv
  python3 audit/image_shape.py --self-test          drawn sectors with a known factor, needs no data

The paths of the releases come from configs/config.yaml or from PSFHS_PATH, JNU_PATH, MFVIDEO_PATH and IUGC_PATH, which have
to be unpacked folders here. JNU-IFM and MF-Video are measured once per video, on the brightest value of every pixel over
several frames, and PSFHS and IUGC 2025 once per image. The run takes about ten minutes on a laptop and needs no GPU.
"""
import argparse
import collections
import csv
import glob
import os
import re
import sys
import zlib

import cv2
import numpy as np
from scipy.optimize import least_squares

LIMITS = (.62, 1.98)                # a factor outside this range lies at a limit of the search


def sector_points(a):
    """Points on the probe line and on the lower edge of the sector, or None."""
    h, w = a.shape
    a = a.astype(np.float32)
    line, top = [], a[:int(.10 * h)]
    for x in range(int(.12 * w), int(.88 * w)):
        i = np.where(top[:, x] > 45)[0]
        if len(i) and i[0] >= 1 and top[i[0]:i[0] + 4, x].max() > 70:
            line.append((x, i[0]))
    if len(line) < .10 * w:
        return None
    line = np.array(line, float)
    cut = np.where((np.diff(line[:, 0]) > 4) | (abs(np.diff(line[:, 1])) > .006 * h + 1))[0]
    line = max(np.split(line, cut + 1), key=len)                         # the longest run without a jump
    if len(line) < .10 * w:
        return None
    m = (cv2.GaussianBlur(a, (0, 0), 1.2) > 7).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    m = lab == 1 + int(st[1:, 4].argmax())
    edge = []
    for x in range(int(.02 * w), int(.98 * w)):
        r = np.where(m[:, x])[0]
        if len(r) and r[-1] > .55 * h:
            edge.append((x, r[-1]))
    if len(edge) < .30 * w:
        return None
    edge = np.array(edge, float)
    low = edge[:, 1].max()
    if (edge[:, 1] >= low - 1.5).sum() > .16 * w and low > .93 * h:      # the lower edge is cut off by the picture
        edge = edge[~(edge[:, 1] >= low - 4)]
    return (line, edge) if len(edge) >= .25 * w else None


def shape(a):
    """Width factor of one grey image with the two residuals in pixels of an image 512 pixels high, or None."""
    p = sector_points(a)
    if p is None:
        return None
    line, edge = p
    h, w = a.shape

    def off(q, xc, yc, s, r):
        return q[:, 1] - yc - np.sqrt(np.clip(r * r - s * s * (q[:, 0] - xc) ** 2, 1, None))

    def res(v):
        xc, yc, s, r1, r2 = v
        return np.r_[off(line, xc, yc, s, r1) * np.sqrt(len(edge) / len(line)), off(edge, xc, yc, s, r2)]

    best = None
    for s0 in (.95, 1.12, 1.3):
        for y0 in (-.12, -.3):
            try:
                q = least_squares(res, [line[:, 0].mean(), y0 * h, s0, -y0 * h + line[:, 1].max(), -y0 * h + edge[:, 1].max()],
                                  loss='soft_l1', f_scale=.7 * h / 512, x_scale=[10, 10, .05, 10, 10], max_nfev=600,
                                  bounds=([0, -1.6 * h, .6, .02 * h, .5 * h], [w, .02 * h, 2., 1.7 * h, 3 * h]))
            except ValueError:
                continue
            if best is None or q.cost < best.cost:
                best = q
    if best is None:
        return None
    xc, yc, s, r1, r2 = best.x
    a1 = float(np.median(abs(off(line, xc, yc, s, r1))) * 512 / h)
    a2 = float(np.median(abs(off(edge, xc, yc, s, r2))) * 512 / h)
    return dict(factor=float(s), probe=a1, edge=a2, clean=a1 < .9 and a2 < 1.3 and LIMITS[0] < s < LIMITS[1])


def read_mha(path):
    """First channel of a PSFHS image."""
    b = open(path, 'rb').read()
    key = b'ElementDataFile = LOCAL'
    i = b.index(b'\n', b.index(key)) + 1
    head = b[:i].decode('latin1')
    d = [int(x) for x in re.search(r'DimSize = (.*)', head).group(1).split()]
    raw = zlib.decompress(b[i:]) if 'CompressedData = True' in head else b[i:]
    v = np.frombuffer(raw, np.uint8)
    if len(d) == 2:
        return v[:d[0] * d[1]].reshape(d[1], d[0])
    return v.reshape(3, d[1], d[0])[0] if d[-1] == 3 else v.reshape(d[1], d[0], -1)[..., 0]


def video_image(path, n=12):
    """Brightest value of every pixel over n frames of a video."""
    c = cv2.VideoCapture(path)
    frames = []
    for j in np.linspace(0, max(0, int(c.get(cv2.CAP_PROP_FRAME_COUNT)) - 1), n).astype(int):
        c.set(cv2.CAP_PROP_POS_FRAMES, int(j))
        ok, f = c.read()
        if ok:
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    return np.max(np.stack(frames), 0) if frames else None


def items(P):
    """(set, name, function that returns the grey image) for everything that is measured."""
    videos = collections.defaultdict(list)
    for f in glob.glob(os.path.join(P['JNU'], '**', 'image', '*.png'), recursive=True):
        videos[os.path.basename(f).split('_')[0]].append(f)
    for v, fs in sorted(videos.items()):
        fs = sorted(fs)[::max(1, len(fs) // 25)]
        yield 'JNU-IFM', v, lambda fs=fs: cv2.resize(np.max(np.stack([cv2.imread(f, 0) for f in fs]), 0), (648, 513), interpolation=cv2.INTER_AREA)
    for s in ('train', 'val', 'test'):
        for f in sorted(glob.glob(os.path.join(P['MFVIDEO'], '**', s, 'videos', '*.avi'), recursive=True)):
            yield 'MF-Video ' + s, os.path.basename(f), lambda f=f: video_image(f)
    for part in ('Testing', 'Validation', 'Training/Labeled cases'):
        for f in sorted(glob.glob(os.path.join(P['IUGC'], '**', part, '*.jpg'), recursive=True)):
            b = os.path.basename(f)
            yield f'{part} batch {b[0]}', f'{part}/{b}', lambda f=f: cv2.imread(f, 0)
    for f in sorted(glob.glob(os.path.join(P['PSFHS'], '**', 'image_mha', '*.mha'), recursive=True)):
        yield 'PSFHS', os.path.basename(f)[:-4], lambda f=f: cv2.resize(read_mha(f), (512, 512), interpolation=cv2.INTER_CUBIC)


def self_test():
    """Sectors with a known factor: 1, 1.262 and 0.8 should come back within 0.01."""
    good = True
    for k in (1, 1.262, .8):
        h, w = 1026, 1295
        y, x = np.mgrid[:h, :w].astype(float)
        r, t = np.hypot(x - w / 2, y + 140), np.degrees(np.arctan2(x - w / 2, y + 140))
        m = ((r > 190) & (r < 1090) & (abs(t) < 32)).astype(np.uint8) * 70
        m[(abs(r - 191) < 3) & (abs(t) < 32)] = 150
        q = shape(cv2.resize(m, (round(512 * w / h / k), 512), interpolation=cv2.INTER_AREA))
        good &= q is not None and abs(q['factor'] - k) < .01
        print(f"drawn with {k}: measured {q['factor']:.3f}" if q else f'drawn with {k}: no fit')
    return good


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='release/shape/image_shape.csv')
    ap.add_argument('--self-test', action='store_true')
    a = ap.parse_args()
    if a.self_test:
        sys.exit(0 if self_test() else 1)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
    from descentnet import config as C
    rows = []
    for k, name, get in items(C.PATHS):
        img = get()
        q = shape(img) if img is not None else None
        rows.append([k, name] + ([f"{q['factor']:.4f}", f"{q['probe']:.4f}", f"{q['edge']:.4f}", int(q['clean'])] if q else ['', '', '', 0]))
    if not rows:
        sys.exit('No image found. Set the paths of the unpacked releases in configs/config.yaml.')
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['set', 'item', 'width_factor', 'residual_probe_line_px512', 'residual_lower_edge_px512', 'clean'])
        w.writerows(rows)
    for k in dict.fromkeys(r[0] for r in rows):
        n = [r for r in rows if r[0] == k]
        c = np.array([float(r[2]) for r in n if r[5]])
        print(f'{k:36s} {len(c):4d} of {len(n):4d} clean' + (f', median {np.median(c):.3f} ({np.percentile(c, 25):.3f}, {np.percentile(c, 75):.3f})' if len(c) else ''))


if __name__ == '__main__':
    main()
