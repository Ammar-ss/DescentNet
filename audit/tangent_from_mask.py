#!/usr/bin/env python3
"""Can the head tangent point be read from the predicted mask instead of the heatmap?

The AoP needs the point where a line from the lower symphysis end (PS2) touches the fetal head. The networks give
that point (FH2) as a heatmap, and it carries most of the AoP error. A network that also predicts the merged mask
holds a second answer, the tangent from its own PS2 to the outline of its own head mask. This script reads both.
Nothing is trained. Models: the three with a mask, landmarks and a final checkpoint (DescentNet, A4, DTNet-style).

  infer   masks (mean of the image and its mirror image, threshold 0.5) and landmarks (one pass, soft-argmax over
          the whole heatmap) for the held-out images, the validation images with landmarks and the in-split test
          images with landmarks -> OUT/<model>.npz. CPU is enough, DescentNet takes the longest.
  score   the head is the largest region of the mask once a band around the predicted symphysis is taken away. The
          two lines from PS2 that touch it give two candidates. Every reading below keeps the network's own PS1 and
          PS2 and replaces only FH2:
            heatmap       the network's own point (what the paper reports)
            snap          the heatmap point moved to the nearest outline pixel
            near          of the two tangent points, the one closer to the heatmap point
            far-side      of the two tangent points, the one with the larger angle
            ellipse-near, ellipse-far-side   the same two on an ellipse fitted to the outline
          An image whose head mask is missing or holds PS2 keeps the heatmap point and is counted.
          The reading to report is chosen on the validation images alone (lowest mean AoP error) and then scored on
          the test images. The two tangents tie there, because they agree on every validation image. The paper reports
          the far side, which is the definition of the AoP and needs no heatmap. -> OUT/per_image.csv, OUT/choice.csv

  python3 audit/tangent_from_mask.py infer --split SAMPLES_SPLIT.csv --data ROOT --iugc-test TESTING_DIR \\
          --ckpt CKPT_DIR --out OUT [--models main,abl_A4,joint_dtnet] [--seconds 170]
  python3 -I audit/tangent_from_mask.py score --out OUT

SAMPLES_SPLIT.csv is written by audit/step3.py (image paths, landmarks in one order, split). `infer` saves after
every batch and goes on where it stopped, so it can run in short sessions (--seconds).
"""
import argparse
import ast
import csv
import math
import os
import sys
import time

import numpy as np

WORK = 256
MODELS = {'main': 'main/main_best.pth', 'abl_A4': 'abl_A4/abl_A4_best.pth', 'joint_dtnet': 'joint_dtnet/dtnet_best.pth'}
READINGS = ['heatmap', 'snap', 'near', 'far-side', 'ellipse-near', 'ellipse-far-side']


# ------------------------------------------------------------------ geometry
def aop_deg(ps1, ps2, fh):
    v1, v2 = np.asarray(ps1, float) - ps2, np.asarray(fh, float) - ps2
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    return float(np.degrees(np.arccos(np.clip(v1 @ v2 / n, -1, 1)))) if n > 1e-6 else float('nan')


def seg_dist(p, a, b):
    """distance of the points p (..., 2) from the segment a-b"""
    a = np.asarray(a, float)
    ab = np.asarray(b, float) - a
    t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def head_outline(mask, ps1, ps2):
    """outline pixels (x, y) of the head: the largest region left once a band of 0.2 x the symphysis length (at
    least 5 px) on each side of the line PS1-PS2 is taken away. The straight edge that the band leaves is dropped."""
    import cv2
    r = max(5.0, 0.2 * float(np.linalg.norm(np.subtract(ps1, ps2))))
    yy, xx = np.mgrid[:mask.shape[0], :mask.shape[1]]
    m = (mask & (seg_dist(np.stack([xx, yy], -1).astype(float), ps1, ps2) > r)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[k, cv2.CC_STAT_AREA] < 50:
        return None
    cs, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)[:, 0].astype(float)
    if len(c) < 5:
        return None
    real = seg_dist(c, ps1, ps2) > r + 2
    return c[real] if real.sum() >= 20 else c


def tangents(p, pts):
    """the two points of pts where a line from p touches their hull, or None when p lies inside it"""
    import cv2
    if pts is None or len(pts) < 3:
        return None
    hull = cv2.convexHull(pts.astype(np.float32).reshape(-1, 1, 2))
    if cv2.pointPolygonTest(hull, (float(p[0]), float(p[1])), False) >= 0:
        return None
    c = pts.mean(0) - p
    a = np.arctan2(pts[:, 1] - p[1], pts[:, 0] - p[0]) - math.atan2(c[1], c[0])
    a = (a + np.pi) % (2 * np.pi) - np.pi
    return [pts[int(a.argmax())], pts[int(a.argmin())]]


def ellipse(pts, n=1440):
    import cv2
    if pts is None or len(pts) < 5:
        return None
    (cx, cy), (w, h), ang = cv2.fitEllipse(pts.astype(np.float32).reshape(-1, 1, 2))
    if not (np.isfinite([cx, cy, w, h, ang]).all() and min(w, h) > 1):
        return None
    t, th = np.linspace(0, 2 * np.pi, n, endpoint=False), np.deg2rad(ang)
    x, y = w / 2 * np.cos(t), h / 2 * np.sin(t)
    return np.stack([cx + x * np.cos(th) - y * np.sin(th), cy + x * np.sin(th) + y * np.cos(th)], 1)


def read_all(mask, ps1, ps2, fh):
    """{reading: point}, and whether the mask gave no tangent"""
    o = head_outline(mask, ps1, ps2)
    near = lambda c: c[int(np.argmin([np.linalg.norm(q - fh) for q in c]))]
    far = lambda c: c[int(np.argmax([aop_deg(ps1, ps2, q) for q in c]))]
    c, e = tangents(ps2, o), tangents(ps2, ellipse(o))
    out = {'heatmap': fh, 'snap': fh if o is None else o[int(np.argmin(np.linalg.norm(o - fh, axis=1)))],
           'near': near(c) if c else fh, 'far-side': far(c) if c else fh,
           'ellipse-near': near(e) if e else fh, 'ellipse-far-side': far(e) if e else fh}
    return out, int(c is None), int(e is None)


# ------------------------------------------------------------------ images and networks
def samples(a):
    """validation and in-split test images with landmarks from the split file, and the official test folder"""
    out = []
    for r in csv.DictReader(open(a.split)):
        if r['split'] in ('val', 'test') and r['has_lmk'] == '1':
            p = [(float(r[k + '_x']), float(r[k + '_y'])) if r[k + '_x'] else (np.nan, np.nan) for k in ('PS1', 'PS2', 'FH2')]
            out.append(dict(set={'val': 'validation', 'test': 'in-split'}[r['split']], id=r['id'], dataset=r['dataset'],
                            image=os.path.join(a.data, r['image']), domain=int(r['domain']), gt=p))
    for r in csv.DictReader(open(os.path.join(a.iugc_test, 'landmarks_data.csv'))):
        k = {c.lower().strip(): c for c in r}
        right, left, fh = (np.array(ast.literal_eval(r[k[c]]), float) / 2 for c in ('ps1', 'ps2', 'aop tangency'))
        out.append(dict(set='held-out', id=r[k['filename']].rsplit('.', 1)[0], dataset='IUGC2024', domain=2,
                        image=os.path.join(a.iugc_test, r[k['filename']]), gt=[tuple(left), tuple(right), tuple(fh)]))
    return out                                    # the file lists the symphysis ends in the other order (Finding 3)


def infer(a):
    import torch
    from PIL import Image
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path[:0] = [os.path.join(root, 'src'), os.path.join(root, 'scripts')]
    import evaluate as EV
    from descentnet.losses import soft_argmax
    t0, S = time.time(), samples(a)
    os.makedirs(a.out, exist_ok=True)
    load = lambda s: np.array(Image.open(s['image']).convert('L').resize((WORK, WORK), Image.BILINEAR), np.float32) / 255
    for name in a.models.split(','):
        path = os.path.join(a.out, name + '.npz')
        done = dict(np.load(path)) if os.path.exists(path) else dict(mask=np.zeros((0, WORK * WORK // 8), np.uint8), pred=np.zeros((0, 4, 2), np.float32))
        k = len(done['pred'])
        if k == len(S):
            continue
        m, _, key, kw = EV.build(name)
        miss = EV.load_weights(m, os.path.join(a.ckpt, MODELS[name]), key, 'cpu')
        assert miss == (0, 0), miss
        m.eval()
        with torch.no_grad():
            while k < len(S) and time.time() - t0 < a.seconds:
                B = S[k:k + a.batch]
                x = torch.tensor(np.stack([load(s) for s in B]))[:, None]
                dom, ps = torch.tensor([s['domain'] for s in B]), torch.full((len(B),), 0.5)
                o1, o2 = m(x, dom, ps, **kw), m(torch.flip(x, [-1]), dom, ps, **kw)
                mask = ((o1['mask'] + torch.flip(o2['mask'], [-1])) / 2)[:, 0].numpy() > 0.5
                hm = o1['heatmaps_tp']
                done['mask'] = np.concatenate([done['mask'], np.packbits(mask.reshape(len(B), -1), axis=1)])
                done['pred'] = np.concatenate([done['pred'], (soft_argmax(hm) * (WORK / hm.shape[-1])).numpy()])
                k += len(B)
        np.savez_compressed(path, **done)
        print(f'{name}: {k} of {len(S)} images, {time.time() - t0:.0f} s', flush=True)
        if k < len(S):
            return
    with open(os.path.join(a.out, 'images.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['set', 'id', 'dataset', 'PS1_x', 'PS1_y', 'PS2_x', 'PS2_y', 'FH2_x', 'FH2_y'])
        w.writerows([s['set'], s['id'], s['dataset'], *(v for p in s['gt'] for v in p)] for s in S)
    print('ALL IMAGES DONE')


def score(a):
    S = list(csv.DictReader(open(os.path.join(a.out, 'images.csv'))))
    rows = []
    models = [m for m in a.models.split(',') if os.path.exists(os.path.join(a.out, m + '.npz')) and
              len(np.load(os.path.join(a.out, m + '.npz'))['pred']) == len(S)]          # finished ones only
    for name in models:
        z = np.load(os.path.join(a.out, name + '.npz'))
        for s, mk, p in zip(S, z['mask'], z['pred'].astype(float)):
            g = np.array([[float(s[k + '_x']), float(s[k + '_y'])] for k in ('PS1', 'PS2', 'FH2')])
            if not np.isfinite(g).all():
                continue
            pts, no_t, no_e = read_all(np.unpackbits(mk).reshape(WORK, WORK).astype(bool), p[0], p[1], p[3])
            true = aop_deg(*g)
            r = dict(model=name, set=s['set'], dataset=s['dataset'], id=s['id'], aop_true=round(true, 4), no_tangent=no_t,
                     no_ellipse=no_e, PS1_x=p[0][0], PS1_y=p[0][1], PS2_x=p[1][0], PS2_y=p[1][1])
            for v in READINGS:
                r.update({v + '_x': pts[v][0], v + '_y': pts[v][1], v + '_aop_err': aop_deg(p[0], p[1], pts[v]) - true,
                          v + '_px': float(np.linalg.norm(pts[v] - g[2]))})
            rows.append(r)
    with open(os.path.join(a.out, 'per_image.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    ch = []
    for name in models:
        for v in READINGS:
            e = {st: np.array([r[v + '_aop_err'] for r in rows if r['model'] == name and r['set'] == st]) for st in ('validation', 'held-out', 'in-split')}
            ch.append(dict(model=name, reading=v, **{st + '_mae': round(float(np.abs(x).mean()), 3) for st, x in e.items()},
                           n_validation=len(e['validation']), n_held_out=len(e['held-out']), n_in_split=len(e['in-split'])))
    with open(os.path.join(a.out, 'choice.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, ch[0].keys())
        w.writeheader()
        w.writerows(ch)
    val = {v: np.mean([c['validation_mae'] for c in ch if c['reading'] == v]) for v in READINGS}
    best = ' and '.join(v for v in READINGS if val[v] < min(val.values()) + 1e-9)
    for c in ch:
        print(c)
    print('reading with the lowest AoP error on the validation images, mean over the models:', best)


if __name__ == '__main__':
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q.add_argument('what', choices=['infer', 'score'])
    q.add_argument('--split'), q.add_argument('--data'), q.add_argument('--iugc-test'), q.add_argument('--ckpt')
    q.add_argument('--out', required=True)
    q.add_argument('--models', default='main,abl_A4,joint_dtnet')
    q.add_argument('--batch', type=int, default=4)
    q.add_argument('--seconds', type=float, default=1e9)
    A = q.parse_args()
    infer(A) if A.what == 'infer' else score(A)
