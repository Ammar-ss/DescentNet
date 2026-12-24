#!/usr/bin/env python3
"""leak_check.py: look for test images of the released split that still have a close training or validation image
below the r = 0.95 near-copy threshold, and measure how the thumbnail correlation r behaves on pairs whose answer is
known (no human raters). CPU only, no models.

    python3 -I audit/leak_check.py --data ~/descentnet_work/data --cache ~/DescentNet/cache --out ~/leak_check

--data holds PSFHS_10969427, JNU_IFM_dataset and IUGC_Ultrasound_Dataset; --cache holds mfv_frames_train, _val and
_test. The thumbnails are those of audit/step6.py (64 x 64, area-averaged, mean removed, unit length). If step 6 left
its thumbs.npz on this computer (~/descentnet_work/out/step6/thumbs.npz, or give --thumbs), they are read from there,
which takes seconds and gives exactly the r the split was built with. Otherwise the labelled images are read again
(10 to 20 minutes); install opencv-python-headless first, since step 6 used OpenCV for the resizing.

What it writes to --out (send leak_check.zip):
  test_neighbours.csv   every test image with its closest training or validation image and their r
  thresholds.csv        test images that would leave the test set at r = 0.90 ... 0.95, per image and per merged unit
  known_pairs.csv       r on pairs with a known answer:
                          different patients: each JNU-IFM frame against all frames of videos recorded 3 or more days
                                           apart (labour does not last that long), the closest one kept
                          adjacent frames: successive labelled frames of one JNU-IFM video
                          made copies:     240 images (60 per release) against altered copies of themselves
                                           (JPEG, resizing, brightness, gamma, cropping 2% or 5% from each side, drawn marks,
                                           and a mix of 5% cropping, brightening, resizing and JPEG)
  LEAK_CHECK.md         the summary
"""
import argparse
import collections
import csv
import datetime as dt
import glob
import importlib.util
import io
import os
import random
import re
import sys
import time
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
LABELLED = ['PSFHS', 'JNU-IFM', 'MFV-train', 'MFV-val', 'MFV-test', 'IUGC25-train-labelled', 'IUGC25-val', 'IUGC25-test']
RELEASE = {'PSFHS': 'PSFHS', 'JNU-IFM': 'JNU-IFM', 'MFV-train': 'MF-Video', 'MFV-val': 'MF-Video', 'MFV-test': 'MF-Video',
           'IUGC25-train-labelled': 'IUGC 2025', 'IUGC25-val': 'IUGC 2025', 'IUGC25-test': 'IUGC 2025'}
THRESHOLDS = [0.90, 0.91, 0.92, 0.93, 0.94, 0.95]
LEVELS = [0.90, 0.93, 0.95, 0.99]
JNU_NAME = re.compile(r'(20\d{6})T(\d{6})_(\d+)$')


def say(msg=''):
    print(msg, flush=True)


def load_oa():
    """audit/dataset_overlap_audit.py, loaded by its path (the reading and thumbnail code of step 6)"""
    path = os.path.join(HERE, 'dataset_overlap_audit.py')
    if not os.path.isfile(path):
        sys.exit(f'{path} is missing: run this script from the repository (audit/leak_check.py)')
    spec = importlib.util.spec_from_file_location('dataset_overlap_audit', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def subset_paths(data, cache):
    iugc = os.path.join(data, 'IUGC_Ultrasound_Dataset', 'Dataset')
    return {'PSFHS': os.path.join(data, 'PSFHS_10969427'),
            'JNU-IFM': os.path.join(data, 'JNU_IFM_dataset'),
            'IUGC25-train-labelled': os.path.join(iugc, 'Training', 'Labeled cases'),
            'IUGC25-val': os.path.join(iugc, 'Validation'),
            'IUGC25-test': os.path.join(iugc, 'Testing'),
            'MFV-train': os.path.join(cache, 'mfv_frames_train'),
            'MFV-val': os.path.join(cache, 'mfv_frames_val'),
            'MFV-test': os.path.join(cache, 'mfv_frames_test')}


def find_step6_thumbs(given):
    if given:
        p = os.path.abspath(os.path.expanduser(given))
        if not os.path.isfile(p):
            sys.exit(f'--thumbs {p} does not exist')
        return p
    cands = []
    work = os.environ.get('DESCENTNET_WORK')
    if work:
        cands.append(os.path.join(work, 'out', 'step6', 'thumbs.npz'))
    cands.append(os.path.expanduser('~/descentnet_work/out/step6/thumbs.npz'))
    for pat in ('~/*/out/step6/thumbs.npz', '~/*/*/out/step6/thumbs.npz'):
        cands += sorted(glob.glob(os.path.expanduser(pat)), key=os.path.getmtime, reverse=True)
    for p in cands:
        if os.path.isfile(p):
            return p
    return None


def read_thumbs(a, OA, paths):
    """{subset: {'keys': [...], 'T': array}} for the labelled subsets"""
    if not a.rebuild:
        p = find_step6_thumbs(a.thumbs)
        if p:
            z = np.load(p, allow_pickle=True)
            names = [str(n) for n in z['names']]
            if all(n in names for n in LABELLED):
                say(f'thumbnails of step 6 read from {p}')
                return {n: {'keys': [str(k) for k in z[f'{n}__keys']], 'T': z[f'{n}__T'].astype(np.float32)}
                        for n in LABELLED}, f'step 6 cache ({p})'
            say(f'{p} lacks some labelled subsets; reading the images instead')
    own = os.path.join(a.out, 'thumbs_labelled.npz')
    if os.path.isfile(own) and not a.rebuild:
        z = np.load(own, allow_pickle=True)
        say(f'thumbnails read from {own} (made by an earlier run of this script)')
        return ({n: {'keys': [str(k) for k in z[f'{n}__keys']], 'T': z[f'{n}__T'].astype(np.float32)} for n in LABELLED},
                f'earlier run of this script ({str(z["resize"])})')
    resize = 'OpenCV'
    if OA.cv2 is None:
        sys.exit('OpenCV is needed to read the images the way step 6 did: pip install opencv-python-headless')
    if OA.sitk is None:
        sys.exit('SimpleITK is needed for the PSFHS .mha images: pip install SimpleITK')
    miss = [f'{n}: {p}' for n, p in paths.items() if not os.path.isdir(p)]
    if miss:
        sys.exit('folders not found (check --data and --cache):\n  ' + '\n  '.join(miss))
    skip = OA.SKIP_DEFAULT + r'|^IUGC_Ultrasound_Dataset/'
    sets = {}
    for n in LABELLED:
        t = time.time()
        d = OA.load(n, paths[n], skip, 0)
        sets[n] = {'keys': d['keys'], 'T': d['T'].astype(np.float32)}
        say(f'  {n}: {len(d["keys"])} thumbnails ({d["failed"]} unreadable) in {time.time() - t:.0f} s')
    np.savez(own, names=np.array(LABELLED), resize=np.array(resize),
             **{f'{n}__keys': np.array(v['keys'], dtype=object) for n, v in sets.items()},
             **{f'{n}__T': v['T'] for n, v in sets.items()})
    return sets, f'images read again ({resize})'


def write_csv(path, rows, fields=None):
    fields = fields or (list(rows[0]) if rows else ['empty'])
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def md_table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def shares(vals, levels=LEVELS):
    v = np.asarray(vals, np.float64)
    return {f'share_ge_{lv:.2f}': (round(float((v >= lv).mean()), 4) if len(v) else '') for lv in levels}


def stats(vals):
    v = np.asarray(vals, np.float64)
    return {'min': round(float(v.min()), 4), 'p1': round(float(np.percentile(v, 1)), 4),
            'median': round(float(np.median(v)), 4), 'p99': round(float(np.percentile(v, 99)), 4),
            'max': round(float(v.max()), 4)}


# ------------------------------------------------------------------------------------------- made copies
def to_u8(arr):
    hi = float(arr.max()) if arr.size else 0.0
    if hi <= 0:
        return np.zeros(arr.shape, np.uint8)
    scale = 255.0 / hi if hi > 255 else 1.0
    return np.clip(arr * scale, 0, 255).astype(np.uint8)


def alterations(arr):
    """altered copies of one picture, as float32 arrays"""
    from PIL import Image, ImageDraw
    u8 = to_u8(arr)
    h, w = u8.shape
    out = {}

    def jpeg(img, q):
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=q)
        return Image.open(io.BytesIO(buf.getvalue())).convert('L')

    im = Image.fromarray(u8)
    out['jpeg_q50'] = np.asarray(jpeg(im, 50), np.float32)
    out['resized_half'] = np.asarray(im.resize((max(2, w // 2), max(2, h // 2)), Image.Resampling.BILINEAR), np.float32)
    out['resized_512'] = np.asarray(im.resize((512, 512), Image.Resampling.BILINEAR), np.float32)
    out['brighter_25pct'] = np.clip(u8.astype(np.float32) * 1.25 + 10, 0, 255)
    out['gamma_0.7'] = (255.0 * (u8.astype(np.float32) / 255.0) ** 0.7).astype(np.float32)
    for f in (0.02, 0.05):
        dy, dx = int(round(f * h)), int(round(f * w))
        crop = u8[dy:h - dy, dx:w - dx] if h - 2 * dy > 8 and w - 2 * dx > 8 else u8
        out[f'cropped_{round(f * 100)}pct_each_side'] = crop.astype(np.float32)
    mk = im.copy()
    d = ImageDraw.Draw(mk)
    for fx, fy in ((0.3, 0.4), (0.6, 0.55), (0.5, 0.75)):
        x, y, s = int(fx * w), int(fy * h), max(3, w // 40)
        d.line([(x - s, y), (x + s, y)], fill=255, width=max(1, w // 300))
        d.line([(x, y - s), (x, y + s)], fill=255, width=max(1, w // 300))
    d.text((int(0.05 * w), int(0.05 * h)), 'AoP 123.4 deg  2020-01-03', fill=255)
    out['marks_and_text'] = np.asarray(mk, np.float32)
    mix = Image.fromarray(np.clip(crop.astype(np.float32) * 1.15 + 5, 0, 255).astype(np.uint8))
    mix = jpeg(mix.resize((max(2, mix.width * 3 // 4), max(2, mix.height * 3 // 4)), Image.Resampling.BILINEAR), 60)
    out['mix_crop_bright_resize_jpeg'] = np.asarray(mix, np.float32)
    return out


# ------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--split', default=os.path.join(REPO, 'release', 'split', 'benchmark_split.csv'))
    ap.add_argument('--data', required=True, help='folder with PSFHS_10969427, JNU_IFM_dataset, IUGC_Ultrasound_Dataset')
    ap.add_argument('--cache', required=True, help='folder with mfv_frames_train, mfv_frames_val, mfv_frames_test')
    ap.add_argument('--out', default=os.path.expanduser('~/leak_check'))
    ap.add_argument('--thumbs', default=None, help="step 6's thumbs.npz (found by itself in the usual places)")
    ap.add_argument('--rebuild', action='store_true', help='read the images again even if thumbnails are stored')
    ap.add_argument('--copies-per-release', type=int, default=60)
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args(argv)
    a.data, a.cache = (os.path.abspath(os.path.expanduser(p)) for p in (a.data, a.cache))
    a.out = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    say(f'leak_check.py, {dt.datetime.now():%Y-%m-%d %H:%M}, Python {sys.version.split()[0]}')
    OA = load_oa()
    paths = subset_paths(a.data, a.cache)

    # 1. thumbnails and the split
    sets, source = read_thumbs(a, OA, paths)
    index = {(n, k): (n, i) for n in LABELLED for i, k in enumerate(sets[n]['keys'])}
    rows = list(csv.DictReader(open(a.split, newline='', encoding='utf-8')))
    say(f'{len(rows)} images in {a.split}')
    missing = [r for r in rows if (r['subset'], r['image']) not in index]
    if missing:
        say(f'{len(missing)} images of the split have no thumbnail, for example:')
        for r in missing[:10]:
            say(f'  {r["subset"]}: {r["image"]}')
        if source.startswith('images'):
            sys.exit('stopping: the folders do not hold the images the split was built from (check --data and --cache)')
        sys.exit(f'stopping: the stored thumbnails ({source}) do not match the split; run again with --rebuild')
    T = np.stack([sets[r['subset']]['T'][index[(r['subset'], r['image'])][1]] for r in rows]).astype(np.float32)
    split = np.array([r['split'] for r in rows])
    test = np.nonzero(split == 'test')[0]
    fit = np.nonzero(split != 'test')[0]
    say(f'{len(test)} test images, {len(fit)} training and validation images')

    # 2. closest training or validation image of every test image
    best = np.full(len(test), -1.0, np.float32)
    arg = np.zeros(len(test), np.int64)
    for k in range(0, len(test), 512):
        s = T[test[k:k + 512]] @ T[fit].T
        j = s.argmax(1)
        best[k:k + 512] = s[np.arange(len(j)), j]
        arg[k:k + 512] = j
    worst = float(best.max())
    n95 = int((best >= 0.95).sum())
    exact = n95 == 0 or (n95 <= 2 and worst < 0.9505)
    say(f'check: closest training or validation image of any test image r = {worst:.4f} (the split reports 0.9500)')
    if not exact:
        say(f'WARNING: {n95} test images reach r >= 0.95, so these thumbnails differ from the ones the split was built '
            'with (most likely Pillow instead of OpenCV). The r values below are then approximate.')
    nb = []
    for q, ti in enumerate(test):
        fi = fit[arg[q]]
        nb.append({'subset': rows[ti]['subset'], 'release': RELEASE[rows[ti]['subset']], 'image': rows[ti]['image'],
                   'recording_group': rows[ti]['recording_group'], 'merged_unit': rows[ti]['merged_unit'],
                   'best_r': round(float(best[q]), 4), 'best_subset': rows[fi]['subset'], 'best_image': rows[fi]['image'],
                   'best_split': rows[fi]['split'], 'best_merged_unit': rows[fi]['merged_unit']})
    write_csv(os.path.join(a.out, 'test_neighbours.csv'), nb)

    # 3. what would leave the test set, per image and per merged unit (a unit is never divided)
    unit_max = collections.defaultdict(lambda: -1.0)
    for r in nb:
        unit_max[r['merged_unit']] = max(unit_max[r['merged_unit']], r['best_r'])
    trows = []
    for thr in THRESHOLDS:
        for rule in ('image', 'unit'):
            hit = [r for r in nb if (r['best_r'] if rule == 'image' else unit_max[r['merged_unit']]) >= thr]
            row = {'threshold': thr, 'rule': rule, 'test_images': len(nb),
                   'iugc_test_flagged': sum(r['subset'] == 'IUGC25-test' for r in hit)}
            drop = [r for r in hit if r['subset'] != 'IUGC25-test']
            row['images_leaving_test'] = len(drop)
            for rel in ('PSFHS', 'JNU-IFM', 'MF-Video', 'IUGC 2025'):
                row[f'leaving_{rel}'] = sum(r['release'] == rel for r in drop)
            row['units_leaving'] = len({r['merged_unit'] for r in drop})
            trows.append(row)
    write_csv(os.path.join(a.out, 'thresholds.csv'), trows)

    # 4. known answers
    kp = []
    # 4a. different patients: JNU-IFM frames of videos recorded >= 3 days apart
    jn = [i for i, r in enumerate(rows) if r['subset'] == 'JNU-IFM']
    info = []
    for i in jn:
        stem = os.path.splitext(rows[i]['image'].split('/')[-1])[0]
        m = JNU_NAME.search(stem)
        info.append((dt.datetime.strptime(m.group(1), '%Y%m%d').date(), m.group(1) + 'T' + m.group(2), int(m.group(3)))
                    if m else None)
    ok = [q for q, x in enumerate(info) if x is not None]
    say(f'JNU-IFM: {len(ok)} of {len(jn)} frames carry a recording date in their name')
    diff_best = []
    if ok:
        J = T[[jn[q] for q in ok]]
        day = np.array([(info[q][0] - dt.date(2000, 1, 1)).days for q in ok])
        for k in range(0, len(ok), 1024):
            s = J[k:k + 1024] @ J.T
            far = np.abs(day[k:k + 1024, None] - day[None, :]) >= 3
            s[~far] = -2.0
            diff_best += list(s.max(1))
        diff_best = [float(x) for x in diff_best if x > -1.5]
    row = {'kind': 'different patients (JNU-IFM, videos >= 3 days apart), closest frame per frame', 'n': len(diff_best)}
    row.update(shares(diff_best))
    if diff_best:
        row.update(stats(diff_best))
    kp.append(row)
    # 4b. adjacent labelled frames of one JNU-IFM video
    vids = collections.defaultdict(list)
    for q in ok:
        vids[info[q][1]].append((info[q][2], jn[q]))
    adj, gaps = [], []
    for v, fr in vids.items():
        fr.sort()
        for (f1, i1), (f2, i2) in zip(fr, fr[1:]):
            adj.append(float(T[i1] @ T[i2]))
            gaps.append(f2 - f1)
    row = {'kind': 'adjacent labelled frames of one JNU-IFM video', 'n': len(adj)}
    row.update(shares(adj))
    if adj:
        row.update(stats(adj), note=f'median gap between the two frame numbers {int(np.median(gaps))}')
    kp.append(row)
    # 4c. made copies
    rng = random.Random(a.seed)
    per_rel = collections.defaultdict(list)
    for i, r in enumerate(rows):
        per_rel[RELEASE[r['subset']]].append(i)
    sample = []
    for rel in sorted(per_rel):
        ids = sorted(per_rel[rel])
        rng.shuffle(ids)
        sample += ids[:a.copies_per_release]
    have_files = all(os.path.isdir(paths[n]) for n in LABELLED)
    made = collections.defaultdict(list)
    if not have_files:
        say('image folders not all found: the made-copies check is left out')
    else:
        t = time.time()
        failed = 0
        for i in sample:
            r = rows[i]
            src = ('file', os.path.join(paths[r['subset']], *r['image'].split('/')))
            try:
                arr = OA.read_gray(src)
                base = OA.thumb(arr)
                for name, alt in alterations(arr).items():
                    tt = OA.thumb(alt)
                    if tt is not None and base is not None:
                        made[name].append(float(base @ tt))
            except Exception as exc:  # noqa: BLE001  (one unreadable file must not stop the check)
                failed += 1
                if failed <= 3:
                    say(f'  could not alter {r["subset"]} {r["image"]}: {exc}')
        say(f'made copies of {len(sample) - failed} images in {time.time() - t:.0f} s ({failed} unreadable)')
    for name, vals in made.items():
        row = {'kind': f'made copy: {name}', 'n': len(vals)}
        row.update(shares(vals))
        row.update(stats(vals))
        kp.append(row)
    write_csv(os.path.join(a.out, 'known_pairs.csv'), kp,
              ['kind', 'n'] + [f'share_ge_{lv:.2f}' for lv in LEVELS] + ['min', 'p1', 'median', 'p99', 'max', 'note'])

    # 5. summary
    hdr = ['threshold', 'rule', 'images_leaving_test', 'leaving_PSFHS', 'leaving_JNU-IFM', 'leaving_MF-Video',
           'leaving_IUGC 2025', 'units_leaving', 'iugc_test_flagged']
    rep = ['# Leak check of the released split', '', f'{dt.datetime.now():%Y-%m-%d %H:%M}; thumbnails: {source}', '',
           f'Closest training or validation image of any test image: r = {worst:.4f} '
           f'({"matches" if exact else "DOES NOT match"} the split\'s 0.9500).', '',
           '## Test images with a training or validation image at or above each threshold', '',
           '"image": the image itself; "unit": every test image of a merged unit that holds such an image. '
           'Official IUGC 2025 test images are flagged, not removed.', '',
           md_table(hdr, [[r[h] for h in hdr] for r in trows]), '',
           '## r on pairs with a known answer', '',
           md_table(['kind', 'n'] + [f'>= {lv:.2f}' for lv in LEVELS] + ['min', 'median', 'max'],
                    [[r['kind'], r['n']] + [r.get(f'share_ge_{lv:.2f}', '') for lv in LEVELS] +
                     [r.get('min', ''), r.get('median', ''), r.get('max', '')] for r in kp]), '',
           f'total time {time.time() - t0:.0f} s']
    with open(os.path.join(a.out, 'LEAK_CHECK.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(rep) + '\n')
    say('\n'.join(rep))
    pack = os.path.join(a.out, 'leak_check.zip')
    with zipfile.ZipFile(pack, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in ('LEAK_CHECK.md', 'test_neighbours.csv', 'thresholds.csv', 'known_pairs.csv'):
            z.write(os.path.join(a.out, f), os.path.join('leak_check', f))
    say(f'\nPACKED: {pack}')


if __name__ == '__main__':
    main()
