"""Check, on a small synthetic dataset and a CPU, the two training changes made for the controlled retraining.

    python tests/test_resume_and_scale.py

1. Scale augmentation (abl_A4_scale): the zoom moves image, mask and landmarks together about the image centre.
2. Resume: a run stopped after its first epoch continues from the second epoch, for the DescentNet trainer (A4), a
   segmentation baseline (SegFormer-B0) and a landmark baseline (Separable U-Net + prior). The learning-rate schedule
   ends on the same step as an uninterrupted run, which the old resume code got wrong.

No data, weights or GPU are needed. Takes a few minutes on a laptop.
"""
import contextlib
import io
import os
import shutil
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')]
os.environ['DN_WORKERS'] = '0'

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

EPOCHS = 3


def make_samples(folder, n=12):
    """n synthetic frames with an ellipse as the mask and four landmarks on its outline"""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:256, 0:256]
    samples = []
    for i in range(n):
        cx, cy, a, b = 128 + rng.integers(-20, 20), 140 + rng.integers(-20, 20), 60, 45
        m = (((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2) <= 1
        img = (0.2 + 0.6 * m + 0.1 * rng.random((256, 256))).clip(0, 1)
        ip, mp = os.path.join(folder, f'img{i}.png'), os.path.join(folder, f'mask{i}.png')
        Image.fromarray((img * 255).astype(np.uint8)).save(ip)
        Image.fromarray((m * 255).astype(np.uint8)).save(mp)
        lm = {'PS1': (float(cx - a), float(cy)), 'PS2': (float(cx), float(cy + b)),
              'FH1': (float(cx + a), float(cy)), 'FH2': (float(cx), float(cy - b))}
        samples.append(dict(id=f's{i}', dataset='MF-Video', image_path=ip, segmentation_path=mp, landmarks=lm,
                            task={'has_segmentation': True, 'has_landmarks': True}, domain=1,
                            metadata={'pixel_size': 0.5}))
    return samples


def ctx_cfg(samples):
    from descentnet import config as C
    cfg = dict(C.CFG)
    cfg.update(EPOCHS=EPOCHS, WARMUP=1, PATIENCE=99, BATCH=2, ACCUM=1)
    ctx = dict(all_samples=samples, tr=samples[:8], va=samples[8:10], te=samples[10:], seed=42, smoke=False)
    return ctx, cfg


class Stop(Exception):
    pass


@contextlib.contextmanager
def stop_after_first_epoch(module):
    """make the run raise right after it wrote its end-of-epoch-1 checkpoint, as a stopped Kaggle session would"""
    orig = module._atomic_save

    def save(obj, path):
        orig(obj, path)
        if path.endswith('_last.pth') and obj.get('epoch') == 1:
            raise Stop()
    module._atomic_save = save
    try:
        yield
    finally:
        module._atomic_save = orig


def train_twice(label, module, run):
    """run once until the stop, then again; return the second run's output and the final checkpoint state"""
    try:
        with stop_after_first_epoch(module), contextlib.redirect_stdout(io.StringIO()):
            run()
        raise AssertionError(f'{label}: the first run was not stopped')
    except Stop:
        pass
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run()
    return buf.getvalue()


def test_scale_augmentation():
    from descentnet.data import _scale_img_mask_lmk, TARGET
    img = np.zeros((TARGET, TARGET), np.float32)
    mask = np.zeros((TARGET, TARGET), np.float32)
    mask[100:156, 180:220] = 1.0
    img[100:156, 180:220] = 1.0
    lmk = np.array([[200.0, 128.0], [127.5, 127.5], [40.0, 60.0], [10.0, 250.0]], np.float32)
    for s in (0.8, 1.25):
        i2, m2, l2 = _scale_img_mask_lmk(img, mask, lmk, s)
        want = 127.5 + s * (lmk - 127.5)
        assert np.allclose(l2, want, atol=1e-3), (s, l2, want)
        ys, xs = np.nonzero(m2 > 0.5)
        cx, cy = xs.mean(), ys.mean()
        assert abs(cx - (127.5 + s * (199.5 - 127.5))) < 1.0 and abs(cy - (127.5 + s * (127.5 - 127.5))) < 1.0, (cx, cy)
        assert abs(m2.sum() - mask.sum() * s * s) / (mask.sum() * s * s) < 0.1
        assert np.allclose(i2, m2, atol=0.51)
    print('passed test_scale_augmentation')


def test_scale_augmentation_in_dataset(samples):
    from descentnet.data import DNDataset
    os.environ['DN_AUG_SCALE'] = '0.8,1.25'
    try:
        ds = DNDataset(samples[:4], augment=True)
        DNDataset.AUGMENT_P, keep = 1.0, DNDataset.AUGMENT_P
        try:
            for k in range(8):
                b = ds[k % 4]
                pts = b['lmk_tp'].numpy()[b['lmk_tp_valid'].numpy() > 0]
                m = b['mask'][0].numpy() > 0.5
                for x, y in pts:   # the landmarks sit on the mask outline, so each must touch the moved mask
                    xi, yi = int(round(x)), int(round(y))
                    assert m[max(yi - 4, 0):yi + 5, max(xi - 4, 0):xi + 5].any(), (k, x, y)
        finally:
            DNDataset.AUGMENT_P = keep
    finally:
        os.environ.pop('DN_AUG_SCALE', None)
    print('passed test_scale_augmentation_in_dataset')


def test_resume_descentnet_trainer(samples, root):
    from descentnet import engine
    ctx, cfg = ctx_cfg(samples)
    save = os.path.join(root, 'a4')
    entry = next(e for e in engine.ABLATIONS if e[0] == 'A4')

    def run():
        torch.manual_seed(0)
        engine.train_and_eval(entry[2](), ctx, cfg, save, tag='abl_A4', loss_kw=entry[3])
    out = train_twice('A4', engine, run)
    assert '[resume] abl_A4: from epoch 2' in out, out[-2000:]
    ck = torch.load(os.path.join(save, 'abl_A4_last.pth'), map_location='cpu', weights_only=False)
    assert ck['epoch'] == EPOCHS, ck['epoch']
    assert ck['scheduler']['last_epoch'] == EPOCHS, ck['scheduler']['last_epoch']   # no double step on resume
    assert os.path.exists(os.path.join(save, 'abl_A4_best.pth.trained'))
    print('passed test_resume_descentnet_trainer')


def test_resume_segmentation_baseline(samples, root):
    from descentnet import sota
    ctx, cfg = ctx_cfg(samples)
    save = os.path.join(root, 'segformer')

    def run():
        torch.manual_seed(0)
        sota.train_sota_seg('segformer', ctx, cfg, save)
    out = train_twice('SegFormer-B0', sota, run)
    assert '[resume] segformer: from epoch 2' in out, out[-2000:]
    ck = torch.load(os.path.join(save, 'segformer_last.pth'), map_location='cpu', weights_only=False)
    assert ck['epoch'] == EPOCHS and ck['scheduler']['last_epoch'] == EPOCHS, (ck['epoch'], ck['scheduler']['last_epoch'])
    assert os.path.exists(os.path.join(save, 'segformer_best.pth.trained'))
    print('passed test_resume_segmentation_baseline')


def test_resume_landmark_baseline(samples, root):
    from descentnet import sota
    ctx, cfg = ctx_cfg(samples)
    save = os.path.join(root, 'lunet')

    def run():
        torch.manual_seed(0)
        sota.train_sota_lmk('lunet_lmk', ctx, cfg, save)
    out = train_twice('Separable U-Net + prior', sota, run)
    assert '[resume] lunet_lmk: from epoch 2' in out, out[-2000:]
    ck = torch.load(os.path.join(save, 'lunet_lmk_last.pth'), map_location='cpu', weights_only=False)
    assert ck['epoch'] == EPOCHS and ck['scheduler']['last_epoch'] == EPOCHS, (ck['epoch'], ck['scheduler']['last_epoch'])
    print('passed test_resume_landmark_baseline')


if __name__ == '__main__':
    tmp = tempfile.mkdtemp(prefix='dn_resume_')
    try:
        data = make_samples(os.path.join(tmp, 'data') if os.makedirs(os.path.join(tmp, 'data')) is None else tmp)
        test_scale_augmentation()
        test_scale_augmentation_in_dataset(data)
        test_resume_descentnet_trainer(data, tmp)
        test_resume_segmentation_baseline(data, tmp)
        test_resume_landmark_baseline(data, tmp)
        print('ALL PASSED')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
