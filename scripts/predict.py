#!/usr/bin/env python
"""Run a trained model on your own images.

    python scripts/predict.py --weights runs/seed42/main/main_best.pth frame1.png frame2.png
    python scripts/predict.py --model abl_A4 --weights runs/seed42/abl_A4/abl_A4_best.pth --out predictions frame.png

For every image it writes to --out (default predictions/)
    <name>_mask.png      the merged mask of the pubic symphysis and the fetal head, at the size of the image
    <name>_overlay.png   the image with the outline of the mask and the four landmarks
and prints one JSON line with the landmarks PS1, PS2, FH1 and FH2 in pixels of the image and the angle of
progression (AoP) in degrees, taken at PS2 between the symphysis axis and the line to FH2 (FH1 is the head point
of MF-Video's head-symphysis distance; the other releases have no such point).

The image is read and resized to 256 x 256 as in training, and the mask is averaged with the mask of the
horizontally flipped image as in the evaluation (--no-tta turns this off). --dataset gives DescentNet the label of
one of the four releases; without it the model averages the gates of its three domains (PSFHS with JNU-IFM, MF-Video, IUGC 2025). The script
runs on a CPU, where the Mamba layers use the plain PyTorch scan.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')]

RELEASES = {'PSFHS': 'PSFHS', 'JNU-IFM': 'JNU-IFM', 'MF-Video': 'MF-Video', 'IUGC': 'IUGC2024'}
POINTS = ('PS1', 'PS2', 'FH1', 'FH2')
MHA = ('.mha', '.mhd', '.nii', '.nii.gz', '.nrrd')


def aop_degrees(ps1, ps2, fh2):
    a, b = np.asarray(ps1, float) - ps2, np.asarray(fh2, float) - ps2
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def read_native(path):
    """the image as 8-bit greyscale at its own size"""
    from PIL import Image
    if str(path).lower().endswith(MHA):
        from descentnet.data import _read_mha_as_array
        return (_read_mha_as_array(path) * 255).astype(np.uint8)
    return np.array(Image.open(path).convert('L'))


def draw(native, mask, pts):
    import cv2
    rgb = cv2.cvtColor(native, cv2.COLOR_GRAY2BGR)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    t = max(1, round(min(native.shape) / 300))
    cv2.drawContours(rgb, contours, -1, (80, 200, 255), t)
    colours = {'PS1': (60, 60, 230), 'PS2': (60, 160, 255), 'FH1': (200, 120, 40), 'FH2': (60, 200, 60)}
    for name, (x, y) in zip(POINTS, pts):
        p = (int(round(x)), int(round(y)))
        cv2.circle(rgb, p, 3 * t, colours[name], -1, lineType=cv2.LINE_AA)
        cv2.putText(rgb, name, (p[0] + 4 * t, p[1] - 4 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * t, colours[name], t,
                    cv2.LINE_AA)
    return rgb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('images', nargs='+', help='PNG, JPG or MHA files')
    ap.add_argument('--model', default='main', help='experiment name as in scripts/run.py --list (main = DescentNet)')
    ap.add_argument('--weights', required=True, help='a <tag>_best.pth file of that experiment')
    ap.add_argument('--dataset', choices=sorted(RELEASES), help='release label for DescentNet (optional)')
    ap.add_argument('--pixel-size', type=float, default=0.5,
                    help='mm per pixel the model is told (the paper used 0.5, and 1.0 for PSFHS); default 0.5')
    ap.add_argument('--no-tta', action='store_true', help='no flip averaging of the mask')
    ap.add_argument('--out', default='predictions', help='output folder (default predictions/)')
    a = ap.parse_args(argv)

    import cv2
    import torch
    from descentnet import config as C
    from descentnet.data import DNDataset
    from descentnet.losses import soft_argmax
    import evaluate as E

    m, tag, key, kw = E.build(a.model)
    missing, unexpected = E.load_weights(m, a.weights, key, 'cpu')
    if missing or unexpected:
        print(f'warning: {missing} missing and {unexpected} unexpected weights for {a.model}', file=sys.stderr)
    dev = C.DEVICE
    m.eval().to(dev)
    dom = None if a.dataset is None else torch.tensor([C.DOMAIN_MAP[RELEASES[a.dataset]]], device=dev)
    ps = torch.tensor([a.pixel_size], dtype=torch.float32, device=dev)
    reader = DNDataset([], augment=False)
    os.makedirs(a.out, exist_ok=True)

    for path in a.images:
        x = torch.from_numpy(reader._load_img(path))[None, None].to(dev)
        with torch.no_grad():
            o = m(x, dom, ps, **kw)
            prob = o['mask']
            if not a.no_tta:
                prob = (prob + torch.flip(m(torch.flip(x, dims=[-1]), dom, ps, **kw)['mask'], dims=[-1])) / 2.0
            hm = o['heatmaps_tp']
            pts = (soft_argmax(hm) * (256.0 / hm.shape[-1]))[0].cpu().numpy()
        native = read_native(path)
        h, w = native.shape
        pts_native = pts * np.array([w / 256.0, h / 256.0])
        mask = cv2.resize((prob[0, 0].cpu().numpy() > 0.5).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        stem = os.path.splitext(os.path.basename(path))[0]
        cv2.imwrite(os.path.join(a.out, f'{stem}_mask.png'), mask * 255)
        cv2.imwrite(os.path.join(a.out, f'{stem}_overlay.png'), draw(native, mask, pts_native))
        print(json.dumps({
            'image': path, 'model': a.model, 'size': [w, h],
            'landmarks_px': {n: [round(float(px), 2), round(float(py), 2)] for n, (px, py) in zip(POINTS, pts_native)},
            'aop_deg': round(aop_degrees(pts_native[0], pts_native[1], pts_native[3]), 2),
            'mask_area_px': int(mask.sum())}))


if __name__ == '__main__':
    main()
