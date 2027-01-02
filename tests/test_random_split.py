"""Check the random-split experiment (scripts/random_split.py, Finding 1) on drawn images, without data or a GPU.

    python tests/test_random_split.py

It draws a small JNU-IFM, PSFHS and MF-Video in the file formats of the releases, with near-copies and shared patients planted in
them, prepares the three splits, trains both networks for two epochs on both sides and checks that
1. the masks of the three formats are read into the right structure,
2. both sides have the same size and the same test and validation images, no near-copy or known patient of a test image is on the
   grouped side, and most test images have one on the random side,
3. an interrupted run continues and every run leaves one row per test image.
Takes about two minutes on a CPU.
"""
import csv
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')]
W, H = 1295, 1026


def scene(rng, k):
    """a smooth picture (the recording), and a head and a symphysis on it"""
    base = np.asarray(Image.fromarray((rng.random((9, 9)) * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), dtype=np.float32) * .6
    return base, (500 + int(rng.integers(0, 200)), 600 + int(rng.integers(-40, 40)))


def frame(base, c, shift, rng):
    y, x = np.mgrid[:H, :W]
    fh = ((x - c[0] - shift) / 260) ** 2 + ((y - c[1]) / 220) ** 2 <= 1
    ps = ((x - 300 - shift) / 110) ** 2 + ((y - 230) / 45) ** 2 <= 1
    img = np.clip(base + 70 * fh + 110 * ps + rng.normal(0, 3, base.shape), 0, 255).astype(np.uint8)
    return img, ps, fh & ~ps


def build(root):
    import SimpleITK as sitk
    rng = np.random.default_rng(0)
    videos = [r['video'] for r in csv.DictReader(open(os.path.join(ROOT, 'release', 'split', 'jnu_ifm_patients.csv')))]
    j, p, m = (os.path.join(root, d) for d in ('JNU_IFM_dataset', 'PSFHS', 'MF_Video/train/train'))
    for d in (j + '/image', j + '/enhance_mask', p + '/image_mha', p + '/label_mha', m + '/seg'):
        os.makedirs(d)
    lab, num, scenes = [], 3744, []
    small = lambda a, mode: np.asarray(Image.fromarray(a).resize((256, 256), mode))

    def mha(img, ps, fh):
        nonlocal num
        a = np.repeat(small(img, Image.BILINEAR)[None], 3, 0)
        b = small((ps * 1 + fh * 2).astype(np.uint8), Image.NEAREST)
        sitk.WriteImage(sitk.GetImageFromArray(a), f'{p}/image_mha/{num:05d}.mha')
        sitk.WriteImage(sitk.GetImageFromArray(b), f'{p}/label_mha/{num:05d}.mha')
        num += 1
    for v in videos[:24]:
        base, c = scene(rng, v)
        scenes.append((v, base, c))
        for f in range(5):
            img, ps, fh = frame(base, c, 3 * f, rng)
            Image.fromarray(img).save(f'{j}/image/{v}_{10 * f}.png')
            if f % 2:                                                   # both kinds of mask file that the release holds
                Image.fromarray((ps * 7 + fh * 8).astype(np.uint8)).save(f'{j}/enhance_mask/{v}_{10 * f}_mask.png')
            else:
                Image.fromarray(np.stack([ps * 255, fh * 255, ps * 0], -1).astype(np.uint8)).save(f'{j}/enhance_mask/{v}_{10 * f}_mask.png')
            lab.append((v, 10 * f, 6))
        lab.append((v, 99, 3))
    for v, base, c in scenes[:8]:                                       # images that PSFHS shares with JNU-IFM
        mha(*frame(base, c, 3, rng))
    for k in range(32):
        base, c = scene(rng, k)
        for _ in range(1 + k % 2):
            mha(*frame(base, c, 0, rng))
    with open(j + '/frame_label.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['', 'video_name', 'frame_id', 'frame_label'])
        w.writerows([[i, *r] for i, r in enumerate(lab)])
    from random_split import mfvideo_pairs
    pairs = mfvideo_pairs()
    assert len(pairs) == 2474
    done = 0
    for mf, jn, _ in pairs:                                             # three MF-Video masks, 512 pixels, 7 and 8
        v, fr = jn.rsplit('_', 1)
        hit = [s for s in scenes if s[0] == v]
        if hit and int(fr) in (0, 10, 20, 30, 40) and done < 3:
            _, ps, fh = frame(hit[0][1], hit[0][2], 3 * int(fr) // 10, rng)
            c, fi = mf.rsplit('_', 1)
            os.makedirs(f'{m}/seg/{c}/mask', exist_ok=True)
            Image.fromarray(np.asarray(Image.fromarray((ps * 7 + fh * 8).astype(np.uint8)).resize((512, 512), Image.NEAREST))).save(f'{m}/seg/{c}/mask/{c}_{int(fi)}.png')
            done += 1
    return j, p, os.path.join(root, 'MF_Video')


def run(*args, ok=True):
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'scripts', 'random_split.py'), *args], capture_output=True, text=True, env=dict(os.environ, DN_WORKERS='0'))
    if ok and r.returncode:
        raise AssertionError(r.stdout[-3000:] + r.stderr[-3000:])
    return r.stdout


def test_random_split():
    with tempfile.TemporaryDirectory(prefix='dn_rs_') as t:
        j, p, m = build(t)
        out = os.path.join(t, 'out')
        text = run('prepare', '--out', out, '--jnu', j, '--psfhs', p, '--mfvideo', m, '--any-size')
        print(text)
        assert 'a symphysis or without a head in the label: 0' in text
        z = np.load(os.path.join(out, 'images.npz'))
        assert z['X'].shape == (120 + 56, 256, 256) and set(np.unique(z['M'])) == {0, 1, 2}
        rows = list(csv.DictReader(open(os.path.join(out, 'splits.csv'))))
        for d in '123':
            q = [r for r in rows if r['draw'] == d]
            pick = lambda k: {r['image'] for r in q if r[k] == '1'}
            te, va, a, b = pick('test'), pick('val'), pick('train_random'), pick('train_grouped')
            assert te and va and len(a) == len(b) and not (te & va) and not (te & a) and not (te & b) and not (va & a) and not (va & b)
            g = {r['image']: r['group'] for r in q}
            assert not ({g[i] for i in te} & {g[i] for i in b | va})
            assert sum(g[i] in {g[k] for k in a} for i in te) > 0.6 * len([i for i in te if '_' in i])
        agree = list(csv.DictReader(open(os.path.join(out, 'mask_agreement.csv'))))
        assert {r['release'] for r in agree} == {'PSFHS', 'MF-Video'} and min(float(r['dice_head']) for r in agree) > .97 and min(float(r['dice_symphysis']) for r in agree) > .93
        for net in ('A4', 'nnunet'):
            for side in ('random', 'grouped'):
                text = run('train', '--out', out, '--net', net, '--side', side, '--draw', '1', '--smoke', '2')
                assert 'Ep 02/2' in text and os.path.exists(os.path.join(out, 'runs', f'{net}_draw1_{side}', 'DONE'))
                rows = list(csv.DictReader(open(os.path.join(out, 'runs', f'{net}_draw1_{side}', 'per_image.csv'))))
                assert len(rows) == 16 and all(0 <= float(r['dice_both']) <= 1 for r in rows)
        assert 'nnunet' in run('table', '--out', out)
        # a run that is stopped after its first epoch continues with the second
        cmd = [sys.executable, os.path.join(ROOT, 'scripts', 'random_split.py'), 'train', '--out', out, '--net', 'nnunet', '--side', 'random', '--draw', '2', '--smoke', '3']
        q = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, env=dict(os.environ, DN_WORKERS='0'))
        for line in q.stdout:
            if 'Ep 01' in line:
                q.kill()
                break
        q.wait()
        text = run(*cmd[2:])
        assert 'continues from epoch 2' in text and 'Ep 03/3' in text


if __name__ == '__main__':
    test_random_split()
    print('ok')
