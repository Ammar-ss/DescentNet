#!/usr/bin/env python
"""audit/squeeze_test.py --runs on random weights and six made-up images: the right folders, conditions and columns.

    python tests/test_squeeze_runs.py
"""
import os
import sys
import tempfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts'), os.path.join(ROOT, 'audit')]
os.environ.setdefault('DESCENTNET_SSM', 'torch')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import evaluate as E  # noqa: E402
import evaluate_iugc_test as T  # noqa: E402
import squeeze_test as S  # noqa: E402

PICK = [('runs', 'lmk_phdnet', 42), ('retraining/runs_benchmark', 'abl_A4', 42), ('runs_stale_batchnorm', 'lmk_phdnet', 42)]


def test_all_runs():
    before = T.iugc_testing_samples
    with tempfile.TemporaryDirectory() as t:
        folder, rng, samples = os.path.join(t, 'Dataset', 'Testing'), np.random.default_rng(0), []
        os.makedirs(folder)
        for i in range(6):
            p = os.path.join(folder, f'{1 if i < 3 else 4}_{i}.jpg')
            Image.fromarray(rng.integers(0, 255, (256, 256), dtype=np.uint8)).save(p)
            samples.append(dict(image_path=p, dataset='IUGC2024', pixel_size=0.5, domain=3, task=dict(has_landmarks=True, has_segmentation=False),
                                landmarks={'PS1': (60 + i, 60), 'PS2': (140, 40 + 5 * i), 'FH1': None, 'FH2': (170, 100 + 20 * i)}))
        for where, name, seed in PICK:
            torch.manual_seed(1)
            m, tag, _, _ = E.build(name)
            d = os.path.join(t, 'repo', where, f'seed{seed}', name)
            os.makedirs(d)
            torch.save(dict(model=m.state_dict(), ema=m.state_dict(), epoch=7, best_val=1.0), os.path.join(d, f'{tag}_best.pth'))
        T.iugc_testing_samples = lambda *a, **k: samples
        try:
            assert S.all_runs(os.path.join(t, 'repo'), os.path.join(t, 'out'), 4) == 0
        finally:
            T.iugc_testing_samples = before
        made = {n: pd.read_csv(os.path.join(t, 'out', n)) for n in ('squeeze_runs.csv', 'squeeze_points.csv.gz', 'first_runs_points.csv.gz')}
        for n, d in made.items():
            assert list(d) == list(pd.read_csv(os.path.join(ROOT, 'release', 'shape', n), nrows=5)), n
        runs = made['squeeze_runs.csv'].groupby(['split', 'network']).size().to_dict()
        assert runs == {('earlier', 'PHD-Net-style'): 2, ('de-duplicated', 'A4'): 6}, runs       # A4 with seed 42 has the other widths too
        assert len(made['squeeze_points.csv.gz']) == 2 * 2 * 6 and len(made['first_runs_points.csv.gz']) == 6


if __name__ == '__main__':
    test_all_runs()
    print('passed test_all_runs')
