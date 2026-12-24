#!/usr/bin/env python
"""The three earlier states of the pipeline that the paper reports, switched on for the comparison runs only.

    python tests/test_earlier_states.py

  DN_LANDMARK_ORDER=shipped   IUGC 2025 points as the files give them (Finding 3)
  DN_STALE_BN=1               averaged weights with the BatchNorm statistics of the untrained network
  DN_PROB_HEATMAPS=1          SimCC-style and TokenPose-style return probabilities instead of logits
"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts'), os.path.join(ROOT, 'tests')]
os.environ['DN_WORKERS'] = '0'

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from descentnet import config as C  # noqa: E402


def iugc_folder(base):
    train, val = os.path.join(base, 'Dataset', 'Training', 'Labeled cases'), os.path.join(base, 'Dataset', 'Validation')
    os.makedirs(train), os.makedirs(val), os.makedirs(os.path.join(base, 'Dataset', 'Testing'))
    for d, name in ((train, '2_1.jpg'), (val, '1_1.jpg')):
        Image.fromarray(np.full((512, 512), 90, np.uint8)).save(os.path.join(d, name))
    with open(os.path.join(train, 'label.csv'), 'w') as fh:
        fh.write('Filename,PS1,PS2,FH1,AOP\n2_1.jpg,"(300, 80)","(200, 70)","(340, 170)",120.0\n')
    with open(os.path.join(val, 'landmarks_data.csv'), 'w') as fh:
        fh.write('Filename,PS1,PS2,AOP Tangency\n1_1.jpg,"(300, 80)","(200, 70)","(340, 170)"\n')
    return base


def test_landmark_order():
    from descentnet.data import IUGC2024Dataset
    with tempfile.TemporaryDirectory() as t:
        base, got = iugc_folder(os.path.join(t, 'IUGC')), {}
        try:
            for order in ('anatomical', 'shipped'):
                C.LANDMARK_ORDER = order
                got[order] = {s['id']: s['landmarks'] for s in IUGC2024Dataset(base).load()}
        finally:
            C.LANDMARK_ORDER = 'anatomical'
    a, s = got['anatomical'], got['shipped']
    near = lambda p, q: np.allclose(p, q, atol=1e-3)
    for i in ('2_1', '1_1'):
        assert near(a[i]['PS1'], s[i]['PS2']) and near(a[i]['PS2'], s[i]['PS1']), i      # the two ends are swapped
        assert a[i]['FH1'] is None and near(a[i]['FH2'], (170, 85)), i                   # one head point, always in FH2
    assert near(s['2_1']['FH1'], (170, 85)) and s['2_1']['FH2'] is None                  # training file: named fh1
    assert s['1_1']['FH1'] is None and near(s['1_1']['FH2'], (170, 85))                  # validation file: aop tangency


def test_probability_heatmaps():
    from descentnet import sota
    x = torch.rand(1, 1, 256, 256)
    for tag in ('simcc', 'tokenpose'):
        torch.manual_seed(0)
        m, out = sota.LMK_SOTA_MODELS[tag]().eval(), {}
        try:
            for on in (False, True):
                C.PROB_HEATMAPS = on
                with torch.no_grad():
                    out[on] = m(x)['heatmaps_tp']
        finally:
            C.PROB_HEATMAPS = False
        assert out[False].min() < 0 and out[True].min() >= 0 and out[True].max() <= 1 + 1e-6, tag
        p = torch.softmax(out[True].flatten(2), -1)                  # softmax over probabilities is almost flat
        assert p.max() < 3 / p.shape[-1], (tag, float(p.max()))


def test_stale_batchnorm():
    from test_resume_and_scale import ctx_cfg, make_samples
    from descentnet import sota
    with tempfile.TemporaryDirectory() as t:
        ctx, cfg = ctx_cfg(make_samples(t))
        cfg.update(EPOCHS=1)
        for stale in (False, True):
            C.STALE_BN = stale
            try:
                d = os.path.join(t, f'stale{stale}')
                os.makedirs(d)
                sota.train_sota_seg('segformer', ctx, cfg, d, resume=False)
            finally:
                C.STALE_BN = False
            ck = torch.load(os.path.join(d, 'segformer_best.pth'), map_location='cpu', weights_only=False)
            means = [v for k, v in ck['ema'].items() if k.endswith('running_mean')]
            raw = [v for k, v in ck['model'].items() if k.endswith('running_mean')]
            assert means and any(v.abs().sum() > 0 for v in raw)
            assert all(v.abs().sum() == 0 for v in means) == stale, stale


def test_switches_from_the_environment():
    code = ("from descentnet import config as C; print(C.LANDMARK_ORDER, C.STALE_BN, C.PROB_HEATMAPS, C.CFG['SPLIT_SEED'], C.SAVE_ROOT)")
    def ask(**env):
        env = dict({k: v for k, v in os.environ.items() if not k.startswith('DN_') and k != 'SAVE_ROOT'}, PYTHONPATH=os.path.join(ROOT, 'src'), **env)
        return subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout.split()
    assert ask() == ['anatomical', 'False', 'False', '42', './runs']
    assert ask(DN_LANDMARK_ORDER='shipped', DN_SPLIT_SEED='none') == ['shipped', 'False', 'False', 'None', './runs_original_landmark_order']
    assert ask(DN_STALE_BN='1', DN_PROB_HEATMAPS='1', DN_SPLIT_SEED='7') == ['anatomical', 'True', 'True', '7', './runs_stale_batchnorm']


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('passed', name)
