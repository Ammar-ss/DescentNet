#!/usr/bin/env python3
"""
step6.py: build the de-duplicated benchmark split over the labelled images of the four releases, exactly.
CPU only, no models. Run it after step 5 has finished (both use all CPU cores).

    python audit/step6.py

What it does (about 20 to 40 minutes, mostly reading 45,000 images):
  1. reads every image of the nine release subsets the same way step 2 did (64 x 64 thumbnails, audit/dataset_overlap_audit.py)
  2. puts every labelled image in its recording group: JNU-IFM video, MF-Video recording, IUGC 2025 session (the number
     before "_" in the file name), and one group per PSFHS image
  3. links two groups whenever ANY two of their images correlate at r >= 0.95 (all pairs, not only the closest), and
     merges linked groups (union-find), so near-copies can never sit on both sides of the split
  4. keeps every group that touches the official IUGC 2025 test set in the test split, then draws the other groups
     per release (seed 42) to about 70 / 10 / 20 % train / val / test
  5. checks the result: for every test image, the most similar image in train or val must be below 0.95
  6. lists the IUGC 2025 unlabelled images that are near-copies of a test image (anyone who trains on the unlabelled
     pool must drop these)
Writes $DESCENTNET_WORK/out/step6 and packs $DESCENTNET_WORK/out/step6.zip

options:  --threshold 0.95   --seed 42
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE]

import argparse  # noqa: E402
import collections  # noqa: E402
import csv  # noqa: E402
import datetime as dt  # noqa: E402
import platform  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402

VERSION = '2026-12-05'
HOME = os.path.expanduser('~')
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root: src/, configs/, runs/, cache/
WORK = os.environ.get('DESCENTNET_WORK', os.path.join(HOME, 'descentnet_work'))  # data/ and out/
KIT = os.path.join(REPO, 'audit')  # dataset_overlap_audit.py, cpu_mamba/
RES = REPO  # the code and, after training, runs/ (checkpoints and stored results)
DATA = os.path.join(WORK, 'data')
S6 = os.path.join(WORK, 'out', 'step6')
PACK = os.path.join(WORK, 'out', 'step6.zip')
LABELLED = ['PSFHS', 'JNU-IFM', 'MFV-train', 'MFV-val', 'MFV-test', 'IUGC25-train-labelled', 'IUGC25-val', 'IUGC25-test']
UNLABELLED = 'IUGC25-train-unlabelled'


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, s):
        self.stream.write(s)
        try:
            self.log.write(s)
        except ValueError:
            pass
        return len(s)

    def flush(self):
        self.stream.flush()
        try:
            self.log.flush()
        except ValueError:
            pass

    def isatty(self):
        return False

    def fileno(self):
        return self.stream.fileno()


def say(msg=''):
    print(msg, flush=True)


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def md_table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def subsets():
    iugc = os.path.join(DATA, 'IUGC_Ultrasound_Dataset', 'Dataset')
    cache = os.path.join(RES, 'cache')
    return [('PSFHS', os.path.join(DATA, 'PSFHS_10969427')),
            ('JNU-IFM', os.path.join(DATA, 'JNU_IFM_dataset')),
            ('IUGC25-train-labelled', os.path.join(iugc, 'Training', 'Labeled cases')),
            ('IUGC25-train-unlabelled', os.path.join(iugc, 'Training', 'Unlabeled cases')),
            ('IUGC25-val', os.path.join(iugc, 'Validation')),
            ('IUGC25-test', os.path.join(iugc, 'Testing')),
            ('MFV-train', os.path.join(cache, 'mfv_frames_train')),
            ('MFV-val', os.path.join(cache, 'mfv_frames_val')),
            ('MFV-test', os.path.join(cache, 'mfv_frames_test'))]


def jnu_videos():
    """frame file -> video name, from JNU-IFM's frame_label.csv (wherever it sits under the JNU folder)"""
    out, labels = {}, {}
    root = os.path.join(DATA, 'JNU_IFM_dataset')
    for dp, dns, fns in os.walk(root):
        if 'frame_label.csv' in fns:
            with open(os.path.join(dp, 'frame_label.csv'), newline='', encoding='utf-8') as fh:
                for r in csv.DictReader(fh):
                    name = f'{r["video_name"]}_{r["frame_id"]}.png'
                    out[name] = r['video_name']
                    labels[name] = r.get('frame_label', '')
            break
    return out, labels


def recording(ds, key, jv):
    base = key.split('/')[-1]
    stem = re.sub(r'\.(nii\.gz|[A-Za-z0-9]+)$', '', base)
    if ds == 'PSFHS':
        return f'PSFHS:{stem}'
    if ds == 'JNU-IFM':
        return 'JNU:' + jv.get(base, stem.rsplit('_', 1)[0])
    if ds == 'MFV-train':
        return 'MFV:' + re.split(r'I\d+', stem)[0]
    if ds == 'MFV-val':
        parts = stem.split('_')
        return 'MFVval:' + (parts[1] if len(parts) > 2 else stem)
    if ds == 'MFV-test':
        return 'MFVtest:' + re.split(r'I\d+$', stem)[0]
    if ds.startswith('IUGC25'):
        return 'IUGC:' + stem.split('_')[0]
    return f'{ds}:{stem}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--threshold', type=float, default=0.95)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    os.makedirs(S6, exist_ok=True)
    log = open(os.path.join(S6, 'step6.log'), 'a', encoding='utf-8')
    sys.stdout, sys.stderr = Tee(sys.__stdout__, log), Tee(sys.__stderr__, log)
    t_all = time.time()
    say(f'\n===== step6.py {VERSION}, started {dt.datetime.now():%Y-%m-%d %H:%M} =====')
    say(f'Python {platform.python_version()} at {sys.executable}; threshold {a.threshold}; seed {a.seed}')
    if not os.path.isfile(os.path.join(KIT, 'dataset_overlap_audit.py')):
        raise SystemExit(f'{KIT}/dataset_overlap_audit.py is missing')
    sys.path.insert(0, KIT)
    import numpy as np
    import dataset_overlap_audit as OA
    skip = OA.SKIP_DEFAULT + r'|^IUGC_Ultrasound_Dataset/'

    # 1. thumbnails (saved, so a second run starts at step 2)
    cache = os.path.join(S6, 'thumbs.npz')
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        sets = {n: {'keys': list(z[f'{n}__keys']), 'T': z[f'{n}__T']} for n in z['names']}
        say(f'thumbnails from {cache}')
    else:
        sets = {}
        for name, path in subsets():
            if not os.path.isdir(path):
                say(f'NOT FOUND, left out: {name} ({path})')
                continue
            t = time.time()
            d = OA.load(name, path, skip, 0)
            sets[name] = {'keys': d['keys'], 'T': d['T']}
            say(f'  {name}: {len(d["keys"])} thumbnails ({d["failed"]} unreadable) in {time.time() - t:.0f} s')
        np.savez(cache, names=np.array(list(sets)), **{f'{n}__keys': np.array(v['keys'], dtype=object) for n, v in sets.items()},
                 **{f'{n}__T': v['T'] for n, v in sets.items()})
    missing = [n for n in LABELLED if n not in sets]
    if missing:
        raise SystemExit(f'labelled subsets not found: {", ".join(missing)}')

    # 2. recording groups
    jv, jl = jnu_videos()
    if not jv:
        say('JNU-IFM frame_label.csv not found: JNU frames grouped by the name before the last "_"')
    items = [(n, k) for n in LABELLED for k in sets[n]['keys']]
    T = np.concatenate([sets[n]['T'] for n in LABELLED]).astype(np.float32)
    rec = [recording(n, k, jv) for n, k in items]
    say(f'{len(items)} labelled images, {len(set(rec))} recording groups')

    # 3. all pairs at r >= threshold -> union-find over recording groups
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rec:
        find(r)
    t = time.time()
    links = 0
    block = 1024
    for i0 in range(0, len(T), block):
        s = T[i0:i0 + block] @ T.T
        ii, jj = np.nonzero(s >= a.threshold)
        for i, j in zip(ii + i0, jj):
            if i < j and rec[i] != rec[j]:
                ra, rb = find(rec[i]), find(rec[j])
                if ra != rb:
                    parent[ra] = rb
                    links += 1
    unit = [find(r) for r in rec]
    say(f'all {len(T):,} x {len(T):,} pairs compared in {time.time() - t:.0f} s; {links} merges')

    # 4. assign units to splits
    by_unit = collections.defaultdict(list)
    for idx, u in enumerate(unit):
        by_unit[u].append(idx)
    release = ['MF-Video' if n.startswith('MFV') else 'IUGC 2025' if n.startswith('IUGC') else n for n, _ in items]
    assign = {u: 'test' for u, ids in by_unit.items() if any(items[i][0] == 'IUGC25-test' for i in ids)}
    per_rel = collections.defaultdict(list)
    for u, ids in by_unit.items():
        if u not in assign:
            per_rel[collections.Counter(release[i] for i in ids).most_common(1)[0][0]].append(u)
    rng = random.Random(a.seed)
    for rel in sorted(per_rel):
        us = sorted(per_rel[rel])
        rng.shuffle(us)
        total = sum(len(by_unit[u]) for u in us)
        tst = val = 0
        for u in us:
            n = len(by_unit[u])
            if tst < 0.2 * total and n <= 0.25 * total:
                assign[u] = 'test'
                tst += n
            elif val < 0.1 * total and n <= 0.15 * total:
                assign[u] = 'val'
                val += n
            else:
                assign[u] = 'train'
    split = [assign[u] for u in unit]

    # 5. exact check: most similar train/val image of every test image
    test_idx = np.array([i for i, s in enumerate(split) if s == 'test'])
    fit_idx = np.array([i for i, s in enumerate(split) if s != 'test'])
    best = np.full(len(test_idx), -1.0, np.float32)
    for k in range(0, len(test_idx), block):
        best[k:k + block] = (T[test_idx[k:k + block]] @ T[fit_idx].T).max(1)
    worst = float(best.max()) if len(best) else float('nan')
    say(f'check: most similar train/val image of any test image r = {worst:.4f} (must be < {a.threshold})')

    # 6. unlabelled pool images that are near-copies of a test image
    pool_rows = []
    if UNLABELLED in sets and len(sets[UNLABELLED]['keys']):
        U = sets[UNLABELLED]['T'].astype(np.float32)
        for k in range(0, len(U), block):
            s = U[k:k + block] @ T[test_idx].T
            j = s.argmax(1)
            b = s[np.arange(len(j)), j]
            for q in np.nonzero(b >= a.threshold)[0]:
                ti = test_idx[j[q]]
                pool_rows.append({'unlabelled_image': sets[UNLABELLED]['keys'][k + q], 'correlation': round(float(b[q]), 4),
                                  'test_subset': items[ti][0], 'test_image': items[ti][1]})
        write_csv(os.path.join(S6, 'unlabelled_pool_near_copies_of_test.csv'), pool_rows)

    # write split
    rows = []
    for (n, k), r, u, s in zip(items, rec, unit, split):
        rows.append({'release': 'MF-Video' if n.startswith('MFV') else 'IUGC 2025' if n.startswith('IUGC') else n,
                     'subset': n, 'image': k, 'recording_group': r, 'merged_unit': u, 'split': s,
                     'jnu_frame_label': jl.get(k.split('/')[-1], '') if n == 'JNU-IFM' else ''})
    write_csv(os.path.join(S6, 'benchmark_split.csv'), rows)
    tbl = []
    for n in LABELLED:
        c = collections.Counter(s for (m, _), s in zip(items, split) if m == n)
        tbl.append([n, sum(c.values()), c['train'], c['val'], c['test']])
    sizes = sorted(((len(ids), len({rec[i] for i in ids}), ', '.join(sorted({release[i] for i in ids})), assign[u])
                    for u, ids in by_unit.items()), reverse=True)[:10]
    rep = [f'# De-duplicated benchmark split (r >= {a.threshold}, all pairs)', '',
           f'{dt.datetime.now():%Y-%m-%d %H:%M}, step6.py {VERSION}', '',
           md_table(['subset', 'images', 'train', 'val', 'test'], tbl), '',
           f'Check: most similar train or val image of any test image: r = {worst:.4f}.', '',
           f'Merged units: {len(by_unit)}. Largest 10:', '',
           md_table(['images', 'recordings', 'releases', 'split'], sizes), '',
           f'IUGC 2025 unlabelled images that are near-copies of a test image: {len(pool_rows)} '
           '(listed in unlabelled_pool_near_copies_of_test.csv; drop them before any training on the unlabelled pool).']
    with open(os.path.join(S6, 'BENCHMARK_SPLIT.md'), 'w') as fh:
        fh.write('\n'.join(rep) + '\n')
    say('\n'.join(rep))
    say(f'total time {(time.time() - t_all) / 60:.0f} min')
    tmp = PACK + '.tmp'
    os.makedirs(os.path.dirname(PACK), exist_ok=True)
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(S6)):
            if not f.endswith(('.npz', '.tmp')):
                z.write(os.path.join(S6, f), os.path.join('step6', f))
    os.replace(tmp, PACK)
    say(f'\nPACKED: {PACK} ({os.path.getsize(PACK) / 1e6:.1f} MB).')
    sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    log.close()


if __name__ == '__main__':
    main()
