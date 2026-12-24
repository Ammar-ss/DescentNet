#!/usr/bin/env python
"""Every computed number of the paper's tables must round to the printed value (no images, no weights, no GPU).

    python tests/test_paper_tables.py

A second run on scores that were changed on purpose must be caught, so the comparison cannot pass by accident.
"""
import csv
import os
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))


def compare(root, out):
    p = subprocess.run([sys.executable, '-I', '-W', 'ignore', os.path.join(ROOT, 'analysis', 'paper_tables.py'), root,
                        os.path.join(root, 'release', 'retraining'), out], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    assert 'NOT BUILT' not in p.stdout, p.stdout
    with open(os.path.join(out, 'differences.csv'), newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh)), p.stdout


def test_all_numbers_agree():
    with tempfile.TemporaryDirectory() as out:
        different, text = compare(ROOT, out)
        assert not different, different[:10]
        assert '4018 of 4018' in text, text[-300:]


def test_a_changed_score_is_found():
    with tempfile.TemporaryDirectory() as t:
        for d in ('release', 'figures/plot_data', 'scripts'):
            shutil.copytree(os.path.join(ROOT, d), os.path.join(t, d))
        f = os.path.join(t, 'release', 'runs', 'eval_iugc_test', 'per_image.csv')
        d = pd.read_csv(f)
        d.loc[d.model == 'lmk_simcc', 'mre_mm'] *= 1.05
        d.to_csv(f, index=False)
        different, _ = compare(t, os.path.join(t, 'out'))
        assert {'V', 'S12', 'S14'} <= {x['table'] for x in different}, different


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('passed', name)
