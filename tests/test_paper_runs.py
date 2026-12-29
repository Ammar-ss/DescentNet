#!/usr/bin/env python
"""configs/paper_runs.csv names every training run behind the paper, and scripts/train_paper.py can start each of them.

    python tests/test_paper_runs.py
"""
import glob
import os
import re
import sys
import zipfile
from collections import Counter

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')]
import train_paper as T  # noqa: E402

REL = os.path.join(ROOT, 'release')
STORED = {'runs': 'runs', 'runs_original_landmark_order': 'runs_original_landmark_order', 'runs_other_splits': 'runs_other_splits'}


def test_number_of_runs():
    n = Counter(r['group'] for r in T.read_runs())
    assert n == {'main': 54, 'splits': 45, 'without_mfvideo': 8, 'true_shape': 12, 'shipped_order': 42, 'other_splits': 2, 'stale_batchnorm': 17, 'second_softmax': 2}, n


def test_every_stored_result_has_a_run():
    listed = {r['folder'] for r in T.read_runs()}
    want = set()
    for d in STORED:
        want |= {f'{d}/{"/".join(p.split(os.sep)[-3:-1])}' for p in glob.glob(os.path.join(REL, d, 'seed*', '*', 'metrics.json'))}
    want |= {f'runs_stale_batchnorm/seed42/{p.split(os.sep)[-2]}' for p in glob.glob(os.path.join(REL, 'runs_stale_batchnorm', '*', 'metrics.json'))}
    want |= {f'runs_second_softmax/seed42/{p.split(os.sep)[-2]}'
             for p in glob.glob(os.path.join(REL, 'runs_original_landmark_order', 'broken_baselines', '*', 'metrics.json'))}
    folder = {v: k for k, v in T.KIND.items()}
    for z in glob.glob(os.path.join(REL, 'retraining', '*.zip')) + glob.glob(os.path.join(REL, 'shape', 'true_shape', '*.zip')) + glob.glob(os.path.join(REL, 'without_mfvideo', '*.zip')):
        for n in zipfile.ZipFile(z).namelist():
            m = re.match(r'eval/([a-z]+)__(.+)__s(\d+)/DONE$', n)
            if m and m.group(1) in folder:
                want.add(f'retraining/{folder[m.group(1)]}/seed{m.group(3)}/{m.group(2)}')
    assert listed == want, (sorted(listed - want)[:5], sorted(want - listed)[:5])


def test_every_run_can_start():
    from descentnet.registry import build_registry
    known = set(build_registry())
    zooms = scores = shaped = 0
    for r in T.read_runs():
        assert r['name'] in known, r
        steps = T.steps(r)
        cmd, env, _ = steps[0]
        root = cmd[cmd.index('--save-root') + 1]
        assert f'{root}/seed{r["seed"]}/{r["name"]}' == r['folder'], (cmd, r)
        assert (env['DN_LANDMARK_ORDER'] == 'shipped') == (r['group'] not in ('main', 'splits', 'without_mfvideo', 'true_shape'))
        assert (env['DN_SPLIT'] == 'benchmark') == ('runs_benchmark' in r['folder'])
        assert bool(env['DN_TRAIN_MATCH']) == ('runs_papersmall' in r['folder'])
        assert bool(env['DN_LEAVE_OUT']) == ('runs_paperwithoutmfvideo' in r['folder'])
        assert env['DN_SHAPE'] == {'true_shape': r['folder'].split('/')[1][14:]}.get(r['group'], ''), r
        shaped += sum('scripts/shape_eval.py' in s[0] for s in steps)
        scores += len(steps) - 1
        zooms += sum('--zooms' in s[0] for s in steps)
    assert scores == 45 + 11 + 9 + 12 + 8 and zooms == 9 and shaped == 12, (scores, zooms, shaped)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('passed', name)
