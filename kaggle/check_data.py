#!/usr/bin/env python
"""Check that the four releases load exactly as the split files of the repository expect, before any training.

    python kaggle/check_data.py --protocols benchmark,paper

For "benchmark" every image of release/split/benchmark_split.csv that the loader reads must be found. For "paper" the
earlier split made by the training code must hold the same images in train, validation and test as
release/split/paper_split.csv. A missing release, a wrong folder or a changed loader then stops the session in its
first minutes instead of after hours of training on the wrong images. Exits with status 1 on any difference.

With --shapes crop or pad it also checks the frames in their true shape (DN_SHAPE, Finding 3): the shape of every image file,
that no landmark is cut off, and that the angles agree with release/shape/labels_shape.csv. --picture writes a sheet with
some frames as the network sees them.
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


def check_shapes(samples, shape, picture=None, labels=None):
    """returns the problems of the frames in their true shape, with the counts and mean angles printed"""
    import numpy as np
    from PIL import Image
    from descentnet.data import DNDataset, canvas_map, true_width
    problems, sizes, points, cut, angles = [], Counter(), 0, 0, {}
    for s in samples:
        path, width = str(s['image_path']), true_width(s)
        if not path.lower().endswith('.mha'):
            with Image.open(path) as im:
                sizes[s['dataset'], im.size, round(width, 3)] += 1
        if not s['task'].get('has_landmarks'):
            continue
        ax, bx, ay, by = canvas_map(width, shape)
        p = {k: np.array([ax * v[0] + bx, ay * v[1] + by]) for k, v in s['landmarks'].items() if v is not None and None not in v}
        points += len(p)
        cut += sum(not (1 <= q[0] < 255 and 1 <= q[1] < 255) for q in p.values())
        if {'PS1', 'PS2', 'FH2'} <= set(p):
            u, v = p['PS1'] - p['PS2'], p['FH2'] - p['PS2']
            folder = path.replace('\\', '/').split('/')[-2].lower()
            key = 'MF-Video' if s['dataset'] == 'MF-Video' else ('IUGC 2025 Testing' if folder.startswith('test') else
                                                                 'IUGC 2025 Validation' if folder.startswith('val') else 'IUGC 2025')
            c = (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))
            angles.setdefault(key, []).append(float(np.degrees(np.arccos(np.clip(c, -1, 1)))))
    total, odd = Counter(), Counter()
    for (ds, size, width), n in sorted(sizes.items(), key=str):
        # a file is a frame of 1295 x 1026 pixels or that frame squeezed to a square, and the images with a true width of 1
        # are squares. JNU-IFM keeps the frame, so a square file there would be a copy that somebody resized
        ratio = size[0] / size[1]
        ok = [abs(ratio / r - 1) < 0.01 for r in (1.0, 1295 / 1026)]
        good = ok[1] if ds == 'JNU-IFM' else (ok[0] if width == 1 else any(ok))
        total[ds] += n
        odd[ds] += 0 if good else n
        print(f'  {ds}: {n} files of {size[0]} x {size[1]} pixels, true width {width}' + ('' if good else '   <- unexpected'))
    for ds, n in odd.items():
        if n > 0.01 * total[ds]:                      # a few odd files do not matter, a whole release of the wrong shape does
            problems.append(f'{n} of {total[ds]} images of {ds} do not have the expected shape')
    print(f'  {points} landmarks, {cut} of them outside the {shape} canvas')
    if cut > 0.001 * points:
        problems.append(f'{cut} of {points} landmarks lie outside the {shape} canvas')
    want = {}
    with open(labels or os.path.join(ROOT, 'release', 'shape', 'labels_shape.csv'), newline='') as f:
        for r in csv.DictReader(f):
            want.setdefault(r['release'], []).append(float(r['aop_width_restored']))
    for key, v in sorted(angles.items()):
        ref = float(np.mean(want[key]))
        print(f'  {key}: mean AoP {np.mean(v):.2f} degrees over {len(v)} images on the canvas, {ref:.2f} in labels_shape.csv')
        if abs(np.mean(v) - ref) > 0.25:
            problems.append(f'{key}: mean AoP {np.mean(v):.2f} on the canvas against {ref:.2f} in labels_shape.csv')
    if picture:
        sheet = Image.new('RGB', (8 * 256, 4 * 256))
        groups = {'PSFHS': 0, 'JNU-IFM': 1, 'MF-Video': 2, 'IUGC2024': 3}
        for ds, row in groups.items():
            pick = [s for s in samples if s['dataset'] == ds]
            if ds == 'IUGC2024':                                       # four labelled training images and four test images
                test = [s for s in pick if true_width(s) == 1]
                pick = [s for s in pick if true_width(s) != 1]
                pick = pick[::max(1, len(pick) // 4)][:4] + test[::max(1, len(test) // 4)][:4]
            else:
                pick = pick[::max(1, len(pick) // 8)][:8]
            frames = DNDataset(pick, augment=False, shape=shape)
            for col in range(len(pick)):
                item = frames[col]
                im = np.repeat((item['image'][0].numpy() * 255).astype(np.uint8)[..., None], 3, -1)
                edge = item['mask'][0].numpy() > 0
                edge = edge & ~(np.roll(edge, 1, 0) & np.roll(edge, -1, 0) & np.roll(edge, 1, 1) & np.roll(edge, -1, 1))
                im[edge] = (255, 200, 0)
                for k in range(4):
                    if item['lmk_tp_valid'][k] > 0:
                        x, y = (int(round(float(c))) for c in item['lmk_tp'][k])
                        im[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = [(0, 160, 255), (0, 255, 255), (0, 200, 0), (255, 60, 60)][k]
                sheet.paste(Image.fromarray(im), (col * 256, row * 256))
        sheet.save(f'{picture}_{shape}.png')
        print(f'  frames as the network sees them: {picture}_{shape}.png')
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--protocols', default='benchmark,paper')
    ap.add_argument('--shapes', default='', help='crop, pad or both: check the frames in their true shape as well')
    ap.add_argument('--picture', default=None, help='with --shapes: start of the name of the picture to write')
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
        if proto == 'benchmark':
            for shape in [x.strip() for x in a.shapes.split(',') if x.strip()]:
                print(f'\n=== frames in their true shape, {shape} ===', flush=True)
                problems += check_shapes(samples, shape, a.picture)
    if problems:
        print('\nDATA CHECK FAILED:\n- ' + '\n- '.join(problems))
        sys.exit(1)
    print('\nDATA CHECK PASSED')


if __name__ == '__main__':
    main()
