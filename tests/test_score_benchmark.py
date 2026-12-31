"""The scorer of scripts/score_benchmark.py on made-up images (no data needed).

    python -m pytest tests/test_score_benchmark.py      or      python tests/test_score_benchmark.py
"""
import os
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')]
import score_benchmark as SB  # noqa: E402

GT = {'PS1': (100.0, 60.0), 'PS2': (110.0, 110.0), 'FH1': None, 'FH2': (190.0, 120.0)}


def disk(cx, cy, r, n=256):
    y, x = np.mgrid[:n, :n]
    return (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2


def samples(tmp):
    out = []
    for i, (lmk, seg) in enumerate([(True, False), (True, False), (False, True), (False, True)]):
        p = os.path.join(tmp, f'img{i}.png')
        Image.fromarray((disk(128, 128, 40) * 255).astype(np.uint8)).save(p)
        out.append({'dataset': 'IUGC2024' if lmk else 'PSFHS', 'image_path': p, 'segmentation_path': p if seg else None,
                    'landmarks': dict(GT) if lmk else {}, 'task': {'has_landmarks': lmk, 'has_segmentation': seg}})
    return out


def test_scores():
    with tempfile.TemporaryDirectory() as tmp:
        s = samples(tmp)
        pts = {('IUGC2024', 'img0'): {k: v for k, v in GT.items() if v},                        # exact
               ('IUGC2024', 'img1'): {k: (v[0] + 3, v[1] + 4) for k, v in GT.items() if v}}    # 5 px off, same angle
        masks = os.path.join(tmp, 'pred')
        os.makedirs(masks)
        Image.fromarray((disk(128, 128, 40) * 255).astype(np.uint8)).resize((512, 512), Image.NEAREST).save(
            os.path.join(masks, 'img2.png'))                                                  # same mask, other size
        rows = SB.score(s, pts, masks, gt_mask=lambda x: SB.read_mask(x['segmentation_path']))
        r0, r1, r2, r3 = rows
        assert r0['landmark_error_px'] == 0 and r0['aop_abs_error_deg'] < 1e-9 and r0['points_within_4px'] == 3
        assert abs(r1['landmark_error_px'] - 5.0) < 1e-9 and r1['points_within_4px'] == 0 and r1['aop_abs_error_deg'] < 1e-9
        assert r0['points_missing'] == 0 and r1['points'] == 3
        assert r2['dice'] == 1.0 and r2['hd95_px'] == 0.0
        assert r3['mask'] == 'missing'
        summ = SB.summarise(rows).set_index('release')
        assert summ.loc['all', 'missing_mask'] == 1 and abs(summ.loc['IUGC 2025', 'landmark_error_px'] - 2.5) < 1e-9
        assert summ.loc['IUGC 2025', 'within_4px'] == 0.5 and summ.loc['IUGC 2025', 'n_points'] == 6


def test_set_aside():
    import csv
    code = {'PSFHS': 'PSFHS', 'JNU-IFM': 'JNU-IFM', 'MF-Video': 'MF-Video', 'IUGC 2025': 'IUGC2024'}
    with open(os.path.join(ROOT, 'release', 'split', 'benchmark_split.csv'), newline='') as fh:
        test = [dict(dataset=code[r['release']], image_path=r['image']) for r in csv.DictReader(fh) if r['split'] == 'test']
    left = SB.without_set_aside(test)
    assert (len(test), len(left)) == (2830, 2497), (len(test), len(left))


def test_read_points(tmp_path=None):
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, 'points.csv')
        open(p, 'w').write('release,image,PS1_x,PS1_y,PS2_x,PS2_y,FH2_x,FH2_y\n'
                           'IUGC 2025,Dataset/Testing/1_1.jpg,1,2,3,4,5,6\n')
        pts = SB.read_points(p)
        assert pts == {('IUGC2024', '1_1'): {'PS1': (1.0, 2.0), 'PS2': (3.0, 4.0), 'FH2': (5.0, 6.0)}}


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('passed', name)
