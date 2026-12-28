"""Check the training on frames in their true shape (DN_SHAPE, Finding 3) without data, weights or a GPU.

    python tests/test_true_shape.py

1. One drawn frame of 1295 x 1026 pixels is stored as the four releases store theirs (full size, squeezed to a square, or
   cropped to a square in its true shape). With DN_SHAPE=crop and pad every version gives the same round disc at the same
   place, and the landmarks stay on the marks that were drawn for them. Without DN_SHAPE the images are resized as before.
2. scripts/shape_eval.py maps points and masks back to the 256 grid, at every width of the test image, with a stand-in
   network that finds the drawn marks.
3. kaggle/run_jobs.py runs the protocols benchmark-crop and benchmark-pad with the right settings in their own folders.

Takes about ten seconds. kaggle/run_jobs.py runs 1 and 2 (--drawn) at the start of a session that trains in the true shape, so
that another version of Pillow or OpenCV there cannot spoil hours of training.
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts'), os.path.join(ROOT, 'kaggle'), os.path.join(ROOT, 'tests')]
os.environ['DN_WORKERS'] = '0'

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

W, H = 1295, 1026
MARKS = ('PS1', 'PS2', 'FH1', 'FH2')


def drawn_frame(cx, cy, radius=230):
    """a true frame with a disc (the mask) and four bright squares left of, below, right of and above its centre"""
    y, x = np.mgrid[:H, :W]
    disc = (x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2
    img = np.where(disc, 77, 13).astype(np.uint8)
    pts = {'PS1': (cx - radius, cy), 'PS2': (cx, cy + radius), 'FH1': (cx + radius, cy), 'FH2': (cx, cy - radius)}
    for px, py in pts.values():
        img[py - 10:py + 11, px - 10:px + 11] = 255
    return img, (disc * 255).astype(np.uint8), pts


def write_mha(path, a):
    import SimpleITK as sitk
    sitk.WriteImage(sitk.GetImageFromArray(np.repeat(a[None], 3, 0) if 'image' in path else a), path)


def stored(folder, n=2):
    """samples of every kind of image that the releases hold, all made from drawn frames"""
    out, rng = [], np.random.default_rng(3)
    for i in range(n):
        cx, cy = 648 + int(rng.integers(-25, 26)), 540 + int(rng.integers(-25, 26))
        img, mask, pts = drawn_frame(cx, cy)
        left = (W - H) / 2
        small = lambda a, size, box=None: np.asarray(Image.fromarray(a).resize(size, Image.BILINEAR, box=box))
        for kind, ds, sub, name in (('full', 'JNU-IFM', 'image', f'v_{i}.png'), ('squeezed', 'MF-Video', 'train', f'm_{i}.png'),
                                    ('squeezed', 'PSFHS', 'image_mha', f'{i}.mha'), ('squeezed', 'IUGC2024', 'Training/Labeled cases', f'2_{i}.jpg'),
                                    ('squeezed', 'IUGC2024', 'Validation', f'2_{i}.jpg'), ('square', 'IUGC2024', 'Validation', f'4_{i}.jpg'),
                                    ('square', 'IUGC2024', 'Testing', f'1_{i}.jpg'), ('square', 'IUGC2024', 'Testing', f'4_{i}.jpg')):
            box = (left, 0, left + H, H) if kind == 'square' else None
            a, b = (img, mask) if kind == 'full' else (small(x, (256, 256) if ds == 'PSFHS' else (512, 512), box) for x in (img, mask))
            b = (b > 127).astype(np.uint8) * 255
            ip, mp = os.path.join(folder, ds, sub, name), os.path.join(folder, ds, 'masks_of_' + sub.replace('/', '_'), name)
            for p in (ip, mp):
                os.makedirs(os.path.dirname(p), exist_ok=True)
            if name.endswith('.mha'):
                write_mha(ip, a)
                write_mha(mp, b)
            else:
                Image.fromarray(a).save(ip, **(dict(quality=98) if name.endswith('.jpg') else {}))
                mp = os.path.splitext(mp)[0] + '.png'
                Image.fromarray(b).save(mp)
            grid = {k: (((x - left) / H if kind == 'square' else x / W) * 256, y / H * 256) for k, (x, y) in pts.items()}
            out.append(dict(id=f'{ds}{sub}{name}', kind=kind, dataset=ds, image_path=ip, segmentation_path=mp, landmarks=grid, domain=1,
                            frame=(cx, cy), task={'has_segmentation': True, 'has_landmarks': True}, metadata={'pixel_size': 0.5}))
    return out


def test_true_shape(tmp):
    from descentnet.data import DNDataset, WIDTH, true_width
    samples = stored(os.path.join(tmp, 'frames'))
    for shape, unit in (('crop', 256 / H), ('pad', 203 / H)):
        data = DNDataset(samples, augment=False, shape=shape)
        for s, d in ((s, data[i]) for i, s in enumerate(samples)):
            assert true_width(s) == (1.0 if s['kind'] == 'square' else WIDTH), s['image_path']
            img, m = d['image'][0].numpy(), d['mask'][0].numpy() > 0
            y, x = np.nonzero(m)
            wide, high = np.ptp(x) + 1, np.ptp(y) + 1
            assert abs(wide / high - 1) < 0.03, (shape, s['image_path'], wide, high)                 # the disc is round
            assert abs(high - 460 * unit) < 2, (shape, s['image_path'], high)
            assert abs(x.mean() - (127.5 + (s['frame'][0] - (W - 1) / 2) * unit)) < 1.2, (shape, s['image_path'], x.mean())
            assert abs(y.mean() - (127.5 + (s['frame'][1] - (H - 1) / 2) * unit)) < 1.2, (shape, s['image_path'], y.mean())
            assert d['lmk_tp_valid'].numpy().all()
            for k, name in enumerate(MARKS):                                                         # every landmark on its mark
                px, py = d['lmk_tp'][k].numpy()
                yy, xx = np.nonzero(img[int(py) - 6:int(py) + 7, int(px) - 6:int(px) + 7] > 0.7)
                assert len(yy) > 4, (shape, s['image_path'], name)
                assert abs(xx.mean() + int(px) - 6 - px) < 0.9 and abs(yy.mean() + int(py) - 6 - py) < 0.9, (shape, s['image_path'], name)
    plain = DNDataset(samples, augment=False, shape='')
    for i, s in enumerate(samples):
        if s['image_path'].endswith('.mha'):
            continue
        want = np.asarray(Image.open(s['image_path']).convert('L').resize((256, 256), Image.BILINEAR), np.float32) / 255
        assert np.array_equal(plain[i]['image'][0].numpy(), want)
        assert np.allclose(plain[i]['lmk_tp'].numpy(), [s['landmarks'][k] for k in MARKS], atol=1e-4)
        if s['kind'] == 'square':                                                     # the test images are not touched by crop
            assert np.array_equal(DNDataset([s], augment=False, shape='crop')[0]['image'].numpy(), plain[i]['image'].numpy())
    os.environ['DN_SHAPE'] = 'pad'
    assert DNDataset(samples).shape == 'pad'
    os.environ['DN_SHAPE'] = ''
    assert DNDataset(samples).shape == ''
    print('passed test_true_shape')


def test_shape_eval(tmp):
    import pandas as pd
    import torch
    import evaluate as E
    import shape_eval as S
    from test_kaggle_pipeline import Oracle
    samples = stored(os.path.join(tmp, 'frames_eval'))
    run_dir = os.path.join(tmp, 'oracle_shape')
    os.makedirs(run_dir)
    open(os.path.join(run_dir, 'oracle_best.pth'), 'w').write('x')
    keep = E.build, E.load_weights
    E.build = lambda name: (Oracle(torch), 'oracle', 'ema', {})
    E.load_weights = lambda m, path, key, device: (0, 0)
    try:
        for shape in ('crop', 'pad'):
            out = os.path.join(tmp, 'ev_' + shape)
            with contextlib.redirect_stdout(io.StringIO()):
                S.main(['--run-dir', run_dir, '--name', 'abl_oracle', '--seed', '1', '--shape', shape, '--out', out, '--device', 'cpu',
                        '--batch', '3'], samples=samples)
            d = pd.read_csv(os.path.join(out, 'per_image.csv'))
            assert len(d) == len(samples) and os.path.exists(os.path.join(out, 'DONE'))
            assert d.landmark_error_px.max() < 1.6, (shape, d.landmark_error_px.max())
            assert d.aop_error.abs().max() < 1.5 and (d.dice > 0.97).all(), (shape, d.aop_error.abs().max(), d.dice.min())
            assert (d.mask_share_seen > 0.999).all(), d.mask_share_seen.min()                        # the disc lies inside the central square
            assert (d.aop_true_shape - 45).abs().max() < 1.5, (shape, d.aop_true_shape.tolist())     # the marks form an angle of 45 degrees
            true = np.array([[s['landmarks'][k] for k in ('PS1', 'PS2', 'FH2')] for s in samples if '/Testing/' in s['image_path']])
            w = pd.read_csv(os.path.join(out, 'widths.csv'), dtype={'image': str})
            assert set(w.test_image) == {'as released', 'squeezed', 'width only', 'both axes'} | ({'full size'} if shape == 'pad' else set())
            for cond, g in w.groupby(['test_image', 'width_scale', 'height_scale']):
                p = g[['PS1_x', 'PS1_y', 'PS2_x', 'PS2_y', 'FH2_x', 'FH2_y']].to_numpy().reshape(-1, 3, 2)
                assert p.shape == true.shape and np.linalg.norm(p - true, axis=-1).max() < 2.5, (shape, cond, np.linalg.norm(p - true, axis=-1).max())
            t = pd.read_csv(os.path.join(out, 'widths_summary.csv'))
            assert (t.images == len(true)).all() and (t.landmark_error_px < 2).all()
            assert np.load(os.path.join(out, 'masks.npz'))['bits'].shape == (len(samples), 256 * 256 // 8)
    finally:
        E.build, E.load_weights = keep
    print('passed test_shape_eval')


FAKE = r'''
import json, os, sys
mode = sys.argv[1]
env = {k: os.environ.get(k) for k in ('DN_SPLIT', 'DN_SHAPE', 'DN_TRAIN_MATCH')}
if mode == 'train':
    d = os.path.join(sys.argv[4], 'seed' + sys.argv[3], sys.argv[2])
    os.makedirs(d, exist_ok=True)
    json.dump(env, open(os.path.join(d, 'env.json'), 'w'))
    open(os.path.join(d, 'x_best.pth'), 'w').write('weights')
    open(os.path.join(d, 'DONE'), 'w').write('ok')
else:
    os.makedirs(sys.argv[3], exist_ok=True)
    json.dump(env, open(os.path.join(sys.argv[3], 'env.json'), 'w'))
    open(os.path.join(sys.argv[3], 'DONE'), 'w').write('ok')
'''


def test_run_jobs_shapes(tmp):
    fake, work, inp = (os.path.join(tmp, x) for x in ('fake_shape.py', 'work_shape', 'input_shape'))
    open(fake, 'w').write(FAKE)
    os.makedirs(work)
    os.makedirs(inp)
    jobs = [['benchmark-crop', 'abl_A4', 42], ['benchmark-pad', 'abl_A4', 1], ['benchmark', 'abl_A4', 2]]
    p = subprocess.run([sys.executable, os.path.join(ROOT, 'kaggle', 'run_jobs.py'), '--notebook', 'R1', '--jobs', json.dumps(jobs),
                        '--hours', '1', '--input-root', inp, '--work', work, '--tmp', os.path.join(tmp, 't'), '--fake', fake],
                       env=dict(os.environ, DN_POLL_S='0.05'), capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    for folder, jid, seed, shape in (('runs_benchmarkcrop', 'benchmarkcrop__abl_A4__s42', 42, 'crop'),
                                     ('runs_benchmarkpad', 'benchmarkpad__abl_A4__s1', 1, 'pad'), ('runs_benchmark', 'benchmark__abl_A4__s2', 2, '')):
        for f in (os.path.join(work, folder, f'seed{seed}', 'abl_A4', 'env.json'), os.path.join(work, 'eval', jid, 'env.json')):
            e = json.load(open(f))
            assert e['DN_SPLIT'] == 'benchmark' and (e['DN_SHAPE'] or '') == shape and not e['DN_TRAIN_MATCH'], (f, e)
    assert json.load(open(os.path.join(work, 'status.json')))['all_done']
    print('passed test_run_jobs_shapes')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='dn_shape_') as folder:
        test_true_shape(folder)
        test_shape_eval(folder)
        if '--drawn' not in sys.argv[1:]:
            test_run_jobs_shapes(folder)
