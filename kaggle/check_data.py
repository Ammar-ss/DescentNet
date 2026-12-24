#!/usr/bin/env python
"""Check that the four releases load exactly as the split files of the repository expect, before any training.

    python kaggle/check_data.py --protocols benchmark,paper

For "benchmark" every image of release/split/benchmark_split.csv that the loader reads must be found. For "paper" the
earlier split made by the training code must hold the same images in train, validation and test as
release/split/paper_split.csv. A missing release, a wrong folder or a changed loader then stops the session in its
first minutes instead of after hours of training on the wrong images. Exits with status 1 on any difference.
"""
import argparse
import csv
import os
import sys
from collections import Counter

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path[:0] = [os.path.join(ROOT, 'src')]


def stem(path):
    return os.path.splitext(os.path.basename(str(path).replace('\\', '/')))[0]


def keys_of(samples):
    return {(s['dataset'], stem(s['image_path'])) for s in samples}


def compare_paper(parts, split_file):
    """parts: {'train': samples, 'val': ..., 'test': ...}; returns a list of problems (empty if the split matches)"""
    want = {'train': set(), 'val': set(), 'test': set()}
    with open(split_file, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            want[r['split']].add((r['dataset'], stem(r['image'])))
    problems = []
    for k in ('train', 'val', 'test'):
        got = keys_of(parts[k])
        if got != want[k]:
            miss, extra = want[k] - got, got - want[k]
            problems.append(f'paper split, {k}: {len(got)} images loaded, {len(want[k])} expected; '
                            f'{len(miss)} missing (e.g. {sorted(miss)[:3]}), {len(extra)} unexpected '
                            f'(e.g. {sorted(extra)[:3]})')
    return problems


def compare_benchmark(all_samples, split_file):
    """returns (train, val, test sizes, problems)"""
    from descentnet.data import read_benchmark_split, benchmark_key
    want, skipped = read_benchmark_split(split_file)
    found = {benchmark_key(s['dataset'], s['image_path']) for s in all_samples} & set(want)
    missing = set(want) - found
    sizes = Counter(want[k] for k in found)
    problems = []
    if missing:
        by = Counter(k[0] for k in missing)
        problems.append(f'benchmark split: {len(missing)} of {len(want)} images were not loaded ({dict(by)}), '
                        f'e.g. {sorted(missing)[:3]}')
    return sizes, skipped, problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--protocols', default='benchmark,paper')
    a = ap.parse_args(argv)
    problems = []
    for proto in [p.strip() for p in a.protocols.split(',') if p.strip()]:
        os.environ['DN_SPLIT'] = proto
        for mod in [m for m in sys.modules if m == 'descentnet' or m.startswith('descentnet.')]:
            del sys.modules[mod]                      # the split is read when the config is imported
        from descentnet import config as C
        from descentnet.data import load_all_datasets, make_split
        print(f'\n=== {proto} ===', flush=True)
        if proto == 'benchmark':
            samples = load_all_datasets(C.PATHS, benchmark=True)
            sizes, skipped, pr = compare_benchmark(samples, C.BENCHMARK_SPLIT_FILE)
            print(f'benchmark split: train {sizes["train"]}, val {sizes["val"]}, test {sizes["test"]} '
                  f'({skipped} JNU-IFM frames of classes the loader skips)')
        elif proto == 'paper':
            samples = load_all_datasets(C.PATHS)
            seed = C.CFG.get('SPLIT_SEED')
            tr, va, te = make_split(samples, seed=42 if seed is None else int(seed))
            print(f'paper split: train {len(tr)}, val {len(va)}, test {len(te)} (split seed {seed})')
            pr = compare_paper(dict(train=tr, val=va, test=te), os.path.join(ROOT, 'release', 'split', 'paper_split.csv'))
            if seed is None or int(seed) != 42:
                pr.append(f'split_seed is {seed!r}, not 42: configs/config.yaml was not read (is pyyaml installed?), so '
                          'seeds 1 and 2 would each get their own split instead of the paper\'s split')
        else:
            raise SystemExit(f'unknown protocol {proto}')
        print('  ' + ('\n  '.join(pr) if pr else 'all images found, the split matches the split file'), flush=True)
        problems += pr
    if problems:
        print('\nDATA CHECK FAILED:\n- ' + '\n- '.join(problems))
        sys.exit(1)
    print('\nDATA CHECK PASSED')


if __name__ == '__main__':
    main()
