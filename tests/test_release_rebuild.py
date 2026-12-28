#!/usr/bin/env python
"""The analysis scripts, run on the files in release/, must give the stored results again (no images, no weights, no GPU).

    python tests/test_release_rebuild.py

Every CSV that a script writes is compared with the stored file of the same name: text must be equal, and numbers may differ
by one part in a million.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
OUT = '{out}'
# script and arguments, and the folder of the stored results
JOBS = [
    (['analysis/single_run.py', '.', 'release/retraining', OUT], 'release/single_run'),
    (['analysis/three_run_means.py', '.', 'release/retraining', OUT], 'release/single_run'),
    (['analysis/final_test_part.py', '--out', OUT], 'release/single_run'),
    (['analysis/split_lists.py', 'release/split', OUT], 'release/split'),
    (['analysis/review_checks.py', '.', 'release/retraining', OUT], 'release/review_checks'),
    (['analysis/evidence_checks.py', '.', 'release/retraining', OUT], 'release/review_checks'),
    (['analysis/patients_and_cutoff.py', '.', 'release/retraining', OUT], 'release/patients_and_cutoff'),
    (['analysis/second_measure_effect.py', '.', 'release/second_measure', OUT], 'release/second_measure'),
    (['analysis/agreement_deduplicated.py', 'release/retraining', 'release/outline_reading/per_image.csv',
      OUT + '/agreement_deduplicated.csv'], 'release/review_checks'),
    (['analysis/gpu_time.py', 'release/retraining', OUT + '/gpu_time.csv'], 'release/review_checks'),
    (['analysis/altered_copies_common.py', '.', 'release/retraining', OUT + '/common_masks.csv'], 'release/altered_copies'),
    (['analysis/outline_failures.py', 'release/outline_reading', OUT + '/failures.csv'], 'release/outline_reading'),
    (['scripts/zoom_change.py', '--results', 'release/zoom_range/results', '--out', OUT], 'release/zoom_range'),
    (['figures/make_plot_data.py', '.', OUT], 'figures/plot_data'),
]


def same(new, old):
    a, b = pd.read_csv(new), pd.read_csv(old)
    assert list(a.columns) == list(b.columns) and len(a) == len(b), f'{old}: other columns or rows'
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            assert np.allclose(x, y, rtol=1e-6, atol=1e-9, equal_nan=True), f'{old}: column {c}'
        else:
            assert a[c].fillna('').astype(str).tolist() == b[c].fillna('').astype(str).tolist(), f'{old}: column {c}'


def rebuild(args, stored):
    with tempfile.TemporaryDirectory() as out:
        cmd = [sys.executable] + [x.replace(OUT, out) for x in args]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert p.returncode == 0, f'{args[0]}: {p.stderr[-2000:]}'
        done = 0
        for name in sorted(os.listdir(out)):
            old = os.path.join(ROOT, stored, name)
            if name.endswith('.csv') and os.path.exists(old):
                same(os.path.join(out, name), old)
                done += 1
            elif name.endswith('.json') and os.path.exists(old):
                assert json.load(open(os.path.join(out, name))) == json.load(open(old)), old
                done += 1
        assert done, f'{args[0]} wrote no file that {stored} holds'
        return done


def test_release_rebuild():
    for args, stored in JOBS:
        print(f'{args[0]}: {rebuild(args, stored)} files as stored in {stored}/', flush=True)


if __name__ == '__main__':
    test_release_rebuild()
    print('passed test_release_rebuild')
