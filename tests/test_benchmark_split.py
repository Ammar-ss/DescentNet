"""The de-duplicated benchmark split (release/split/benchmark_split.csv) and the split: benchmark option.

    python -m pytest tests/test_benchmark_split.py      or      python tests/test_benchmark_split.py

Checks, without any image, that the split file is complete and consistent (every image once, every merged unit
in one split, the official IUGC 2025 test set in test), that the image names of the loader match the file for every
test image of the paper's runs, and that the configuration switches to the benchmark split.
"""
import csv
import os
import subprocess
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
SPLIT = os.path.join(ROOT, 'release', 'split', 'benchmark_split.csv')


def rows():
    with open(SPLIT, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def test_split_file_is_consistent():
    r = rows()
    assert len(r) == len({(x['subset'], x['image']) for x in r}), 'an image appears twice'
    assert {x['split'] for x in r} == {'train', 'val', 'test'}
    unit_split = {}
    for x in r:
        assert unit_split.setdefault(x['merged_unit'], x['split']) == x['split'], f'unit {x["merged_unit"]} is split'
    test = [x for x in r if x['subset'] == 'IUGC25-test']
    assert len(test) == 501 and all(x['split'] == 'test' for x in test)


def test_paper_test_images_are_in_the_split():
    """every in-split and held-out test image of the paper's runs is found under its loader name"""
    from descentnet.data import benchmark_key, read_benchmark_split
    want, _ = read_benchmark_split(SPLIT)
    for f in ('eval', 'eval_iugc_test'):
        with open(os.path.join(ROOT, 'release', 'runs', f, 'per_image.csv'), newline='', encoding='utf-8') as fh:
            ids = {(x['dataset'], x['id']) for x in csv.DictReader(fh)}
        missing = [k for k in ids if benchmark_key(*k) not in want]
        assert not missing, f'{len(missing)} of {len(ids)} images of runs/{f} are not in the split, e.g. {missing[:3]}'


def test_config_switch():
    code = ('import descentnet.config as C; '
            'print(C.CFG["SPLIT"], C.SAVE_ROOT, __import__("os").path.isfile(C.BENCHMARK_SPLIT_FILE))')
    env = dict(os.environ, DN_SPLIT='benchmark', PYTHONPATH=os.path.join(ROOT, 'src'))
    env.pop('SAVE_ROOT', None)
    out = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[-3:] == ['benchmark', './runs_benchmark', 'True'], out.stdout


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('passed', name)
