"""dataset_overlap_audit.py - do the public intrapartum ultrasound datasets share images or recordings?

Two checks, both on a CPU:
  1. pictures: every image of every dataset is compared with every image of every other dataset (and, with
     --within, with the other images of its own dataset) on small grey thumbnails. Same measure as the final
     pipeline (DescentNet-final, ffc/dedup.py): 64 x 64 area-averaged thumbnail, mean removed, unit length,
     so the dot product of two thumbnails is their correlation (1 = the same picture).
  2. recording times: file and folder names that hold a recording time (JNU-IFM and IUGC 2024 use names such as
     20191129T105514) are compared across datasets: same second, within 10 minutes, same day.

usage (one --data per dataset, NAME=PATH; PATH is a folder or a .zip):
  python3 dataset_overlap_audit.py --data JNU=JNU-IFM.zip --data IUGC24=cache/mfv_frames_train --out overlap_out

options:
  --within          also look for near-copies inside each dataset (other recordings only, when names hold times)
  --max-images N    read at most N images per dataset (quick trial)
  --skip REGEX      paths to leave out (default: anything that looks like a mask or a label file)

Images read: .png .jpg .jpeg .bmp .tif .tiff, and .mha .nii .nii.gz .nrrd when SimpleITK is installed.
Videos and everything else are counted and skipped. Writes to --out: OVERLAP_REPORT.md, image_matches.csv,
within_matches.csv (with --within), time_matches.csv, examples.png.
"""
import argparse
import csv
import datetime as dt
import io
import os
import re
import sys
import tempfile
import zipfile

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2
except ImportError:
    cv2 = None
try:
    import SimpleITK as sitk
except ImportError:
    sitk = None

THUMB = 64
LEVELS = (0.95, 0.98, 0.99)
DUPLICATE = 0.99        # what the paper calls a duplicate
PIL_EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
ITK_EXT = ('.mha', '.nii', '.nii.gz', '.nrrd')
SKIP_DEFAULT = r'(?i)(label|mask|annot|segment|(^|/)gt(/|_|\.|$))'
NEAR_MINUTES = 10


# ---------------------------------------------------------------- listing and reading

def ext_of(name):
    n = name.lower()
    return '.nii.gz' if n.endswith('.nii.gz') else os.path.splitext(n)[1]


def list_dataset(path, skip):
    """[(key, source)], plus counts of what was left out. key = path inside the dataset."""
    items, left = [], {'mask or label (skipped)': 0, 'not an image (skipped)': 0, 'needs SimpleITK (skipped)': 0}

    def consider(key, src):
        base = os.path.basename(key)
        if '__MACOSX' in key or base.startswith('._') or base == '.DS_Store':
            return
        e = ext_of(key)
        if e not in PIL_EXT + ITK_EXT:
            left['not an image (skipped)'] += 1
            return
        if re.search(skip, key):
            left['mask or label (skipped)'] += 1
            return
        if e in ITK_EXT and sitk is None:
            left['needs SimpleITK (skipped)'] += 1
            return
        items.append((key, src))

    if os.path.isdir(path):
        for dp, dns, fns in os.walk(path):
            dns.sort()
            for f in sorted(fns):
                full = os.path.join(dp, f)
                consider(os.path.relpath(full, path).replace(os.sep, '/'), ('file', full))
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if not info.is_dir():
                    consider(info.filename, ('zip', path, info.filename))
    else:
        sys.exit(f'{path} is neither a folder nor a .zip file')
    return items, left


_ZIPS = {}


def raw_bytes(src):
    if src[0] == 'file':
        with open(src[1], 'rb') as fh:
            return fh.read()
    z = _ZIPS.get(src[1])
    if z is None:
        z = _ZIPS[src[1]] = zipfile.ZipFile(src[1])
    return z.read(src[2])


def read_gray(src):
    """2-D float32 picture, or None."""
    name = src[-1]
    e = ext_of(name)
    if e in PIL_EXT:
        im = Image.open(io.BytesIO(raw_bytes(src)))
        im.load()
        if getattr(im, 'n_frames', 1) > 1:
            im.seek(0)
        if im.mode in ('I;16', 'I;16B', 'I;16L', 'I', 'F'):
            return np.asarray(im, dtype=np.float32)
        return np.asarray(im.convert('L'), dtype=np.float32)
    if src[0] == 'file':
        img = sitk.ReadImage(src[1])
    else:
        with tempfile.NamedTemporaryFile(suffix=e) as tmp:
            tmp.write(raw_bytes(src))
            tmp.flush()
            img = sitk.ReadImage(tmp.name)
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    if img.GetNumberOfComponentsPerPixel() > 1:
        arr = arr.mean(axis=-1)
    while arr.ndim > 2:
        arr = arr[arr.shape[0] // 2]
    return arr


def thumb(arr):
    if arr is None or arr.ndim != 2 or min(arr.shape) < 2:
        return None
    if cv2 is not None:
        t = cv2.resize(arr, (THUMB, THUMB), interpolation=cv2.INTER_AREA)
    else:
        t = np.asarray(Image.fromarray(arr, mode='F').resize((THUMB, THUMB), Image.BOX), dtype=np.float32)
    t = t.ravel().astype(np.float32)
    t -= t.mean()
    n = float(np.linalg.norm(t))
    return t / n if n > 1e-6 else None


# ---------------------------------------------------------------- recording times in names

T_ISO = re.compile(r'(?<!\d)(20\d{6})T(\d{6})(?!\d)')            # 20191129T105514
T_LONG = re.compile(r'(?<!\d)(20\d{12})\d{0,12}I\d+')            # 202101071849301901010I3
T_SHORT = re.compile(r'^(\d{12})$')                              # 240508164059 (whole name only)


def recording_time(key):
    parts = key.split('/')
    stem = re.sub(r'\.(nii\.gz|[A-Za-z0-9]+)$', '', parts[-1])
    for comp in [stem] + parts[-2::-1]:
        for rx, fmt in ((T_ISO, '%Y%m%d%H%M%S'), (T_LONG, '%Y%m%d%H%M%S'), (T_SHORT, '%y%m%d%H%M%S')):
            m = rx.search(comp)
            if m:
                txt = ''.join(m.groups())
                try:
                    t = dt.datetime.strptime(txt, fmt)
                except ValueError:
                    continue
                if 2010 <= t.year <= 2030:
                    return t
    return None


# ---------------------------------------------------------------- comparisons

def best_match(A, B, exclude=None, block=512):
    """For every row of A: best correlation and index in B. exclude(k0, k1) -> bool mask (rows, len(B))."""
    best = np.full(len(A), -1.0, np.float32)
    arg = np.full(len(A), -1, np.int64)
    if len(A) == 0 or len(B) == 0:
        return best, arg
    for k in range(0, len(A), block):
        s = A[k:k + block] @ B.T
        if exclude is not None:
            s[exclude(k, min(k + block, len(A)))] = -2.0
        j = s.argmax(1)
        best[k:k + block] = s[np.arange(len(j)), j]
        arg[k:k + block] = j
    return best, arg


def md_table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def pct(x):
    return f'{100.0 * x:.1f}%'


def load(name, path, skip, max_images):
    items, left = list_dataset(path, skip)
    if max_images:
        items = items[:max_images]
    keys, T, times, failed = [], [], [], 0
    for i, (key, src) in enumerate(items):
        try:
            t = thumb(read_gray(src))
        except Exception as exc:                          # unreadable file: count it and go on
            t = None
            if failed < 3:
                print(f'  {name}: could not read {key}: {exc}')
        if t is None:
            failed += 1
            continue
        keys.append(key)
        T.append(t)
        times.append(recording_time(key))
        if (i + 1) % 1000 == 0:
            print(f'  {name}: {i + 1}/{len(items)} read')
    T = np.stack(T) if T else np.zeros((0, THUMB * THUMB), np.float32)
    return {'name': name, 'path': path, 'keys': keys, 'T': T, 'times': times, 'failed': failed, 'left': left,
            'listed': len(items)}


def tile(ds, key, size=160):
    src = None
    for k, s in list_dataset(ds['path'], r'(?!x)x')[0]:
        if k == key:
            src = s
            break
    try:
        a = read_gray(src)
        a = a - a.min()
        a = (255.0 * a / max(float(a.max()), 1e-6)).astype(np.uint8)
        return Image.fromarray(a).resize((size, size))
    except Exception:
        return Image.new('L', (size, size), 0)


def examples(sets, matches, out_png, per_group=4):
    """Pairs at the top, around 0.98 and just above 0.95: a person can judge where 'same picture' starts."""
    good = sorted([m for m in matches if m[4] >= LEVELS[0]], key=lambda m: -m[4])
    if not good:
        return False
    pick, seen = [], set()

    def add(cands):
        for m in cands:
            if len([p for p in pick if p in cands]) >= per_group:
                break
            if (m[0], m[1]) not in seen:
                pick.append(m)
                seen.add((m[0], m[1]))

    add(good[:per_group])
    add(sorted(good, key=lambda m: abs(m[4] - 0.98))[:per_group])
    add(sorted(good, key=lambda m: m[4])[:per_group])
    size, pad, text_h = 160, 8, 30
    W = 2 * size + 3 * pad
    H = len(pick) * (size + text_h + pad) + pad
    canvas = Image.new('L', (W, H), 255)
    draw = ImageDraw.Draw(canvas)
    for r, (da, ka, db, kb, c) in enumerate(pick):
        y = pad + r * (size + text_h + pad)
        canvas.paste(tile(sets[da], ka, size), (pad, y + text_h))
        canvas.paste(tile(sets[db], kb, size), (2 * pad + size, y + text_h))
        draw.text((pad, y), f'{da}: {os.path.basename(ka)[:24]}', fill=0)
        draw.text((2 * pad + size, y), f'{db}: {os.path.basename(kb)[:24]}', fill=0)
        draw.text((pad, y + 13), f'correlation {c:.3f}', fill=0)
    canvas.save(out_png)
    return True


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', action='append', required=True, help='NAME=PATH (folder or .zip); give 2 or more')
    ap.add_argument('--out', required=True)
    ap.add_argument('--within', action='store_true')
    ap.add_argument('--max-images', type=int, default=0)
    ap.add_argument('--skip', default=SKIP_DEFAULT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sets = {}
    for d in a.data:
        if '=' not in d:
            sys.exit(f'--data needs NAME=PATH, got {d}')
        name, path = d.split('=', 1)
        print(f'reading {name} from {path}')
        sets[name] = load(name, path, a.skip, a.max_images)
    names = list(sets)

    R = ['# Do the datasets share images or recordings?', '',
         f'Thumbnails {THUMB} x {THUMB}, area-averaged ({"OpenCV" if cv2 is not None else "Pillow BOX"}), mean removed, '
         'unit length: correlation 1 = the same picture. 0.95 is the threshold the final pipeline uses to call '
         'a training image a near-copy of a test image. Ultrasound pictures share a dark fan-shaped frame, so '
         'different patients can still reach 0.9; look at examples.png before trusting any threshold.', '',
         '## Datasets read', '']
    rows = []
    for n in names:
        s = sets[n]
        t = [x for x in s['times'] if x is not None]
        span = f'{min(t).date()} to {max(t).date()}' if t else ''
        left = ', '.join(f'{v} {k}' for k, v in s['left'].items() if v)
        rows.append([n, s['path'], s['listed'], len(s['keys']), s['failed'], len(t), len(set(t)), span, left])
    R += [md_table(['dataset', 'path', 'image files', 'read', 'unreadable', 'with a time in the name',
                    'distinct times (recordings)', 'times from', 'left out'], rows), '']

    # pictures, across datasets
    matches = []
    rows = []
    share = {n: {} for n in names}          # percent of the images of a set with a duplicate (r >= 0.99) in each set
    with open(os.path.join(a.out, 'image_matches.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['dataset', 'image', 'other dataset', 'closest image there', 'correlation'])
        for da in names:
            for db in names:
                if da == db:
                    continue
                A, B = sets[da], sets[db]
                best, arg = best_match(A['T'], B['T'])
                for i, (c, j) in enumerate(zip(best, arg)):
                    if j >= 0:
                        w.writerow([da, A['keys'][i], db, B['keys'][j], f'{c:.4f}'])
                        matches.append((da, A['keys'][i], db, B['keys'][j], float(c)))
                n = len(best)
                share[da][db] = 100 * float((best >= DUPLICATE).mean()) if n else float('nan')
                rows.append([da, db, n] + [f'{int((best >= L).sum())} ({pct((best >= L).mean())})' if n else '0'
                                           for L in LEVELS] + [f'{np.median(best):.3f}' if n else ''])
    R += ['## Pictures: images of one dataset with a near-copy in another', '',
          md_table(['dataset', 'compared with', 'images'] + [f'closest >= {L}' for L in LEVELS]
                   + ['median closest'], rows), '',
          'Every pair of datasets is shown both ways: "PSFHS compared with JNU" counts PSFHS images that have a '
          'near-copy somewhere in JNU. image_matches.csv lists the closest image for every image.', '']

    # pictures, inside each dataset
    if a.within:
        rows = []
        with open(os.path.join(a.out, 'within_matches.csv'), 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['dataset', 'image', 'closest other image', 'correlation',
                        'closest image of another recording', 'correlation (other recording)'])
            for n in names:
                S = sets[n]
                if len(S['keys']) < 2:
                    continue
                idx = np.arange(len(S['keys']))
                tid = {t: k for k, t in enumerate(sorted({x for x in S['times'] if x is not None}))}
                rec = np.array([tid[t] if t is not None else -1 - i for i, t in enumerate(S['times'])])
                b1, a1 = best_match(S['T'], S['T'], exclude=lambda k0, k1: idx[k0:k1, None] == idx[None, :])
                b2, a2 = best_match(S['T'], S['T'], exclude=lambda k0, k1: rec[k0:k1, None] == rec[None, :])
                share[n][n] = 100 * float((b1 >= DUPLICATE).mean())
                for i in range(len(S['keys'])):
                    w.writerow([n, S['keys'][i], S['keys'][a1[i]], f'{b1[i]:.4f}',
                                S['keys'][a2[i]] if a2[i] >= 0 else '', f'{b2[i]:.4f}'])
                has_t = sum(t is not None for t in S['times'])
                rows.append([n, len(b1)] + [pct((b1 >= L).mean()) for L in LEVELS] +
                            ([pct((b2 >= LEVELS[0]).mean())] if has_t else ['no times in names']))
        R += ['## Pictures: near-copies inside each dataset', '',
              md_table(['dataset', 'images'] + [f'another image >= {L}' for L in LEVELS]
                       + [f'an image of another recording >= {LEVELS[0]}'], rows), '',
              'This is how much a random per-image split can leak: an image whose near-copy lands in training is '
              'not a new test case. "Another recording" leaves out frames whose names carry the same time.', '']

    # the share of duplicates from the unrounded correlations (Table S1 and Fig. 3a of the paper)
    with open(os.path.join(a.out, 'duplicate_share_percent.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow([''] + names)
        for da in names:
            w.writerow([da] + [round(share[da][db], 3) if db in share[da] else '' for db in names])

    # recording times
    rows = []
    with open(os.path.join(a.out, 'time_matches.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['dataset', 'recording time', 'other dataset', 'closest recording time there', 'gap (seconds)'])
        for da in names:
            ta = sorted({t for t in sets[da]['times'] if t is not None})
            if not ta:
                continue
            for db in names:
                if da == db:
                    continue
                tb = sorted({t for t in sets[db]['times'] if t is not None})
                if not tb:
                    continue
                tbs = np.array([x.timestamp() for x in tb])
                days_b = {x.date() for x in tb}
                exact = near = day = 0
                for t in ta:
                    k = int(np.abs(tbs - t.timestamp()).argmin())
                    gap = abs(tbs[k] - t.timestamp())
                    w.writerow([da, t.strftime('%Y-%m-%d %H:%M:%S'), db, tb[k].strftime('%Y-%m-%d %H:%M:%S'),
                                int(gap)])
                    exact += gap == 0
                    near += gap <= NEAR_MINUTES * 60
                    day += t.date() in days_b
                rows.append([da, db, len(ta), f'{exact} ({pct(exact / len(ta))})',
                             f'{near} ({pct(near / len(ta))})', f'{day} ({pct(day / len(ta))})'])
    if rows:
        R += ['## Recording times in the names', '',
              md_table(['dataset', 'compared with', 'recordings with a time', 'same second',
                        f'within {NEAR_MINUTES} minutes', 'same day'], rows), '',
              'Same second = almost certainly the same recording. Within minutes or the same day = very likely the '
              'same patient (not certain: JNU-IFM recorded 51 patients on 25 days). Names only: confirm with the picture tables.', '']
    else:
        R += ['## Recording times in the names', '', 'No dataset pair has recording times in its file names.', '']

    if examples(sets, matches, os.path.join(a.out, 'examples.png')):
        R += ['## Examples', '', '`examples.png`: the closest cross-dataset pairs, pairs near 0.98, and pairs just above '
              '0.95, side by side. If the bottom pairs are clearly different scans, raise the threshold.', '']
    with open(os.path.join(a.out, 'OVERLAP_REPORT.md'), 'w') as fh:
        fh.write('\n'.join(R) + '\n')
    print('written:', os.path.join(a.out, 'OVERLAP_REPORT.md'))


if __name__ == '__main__':
    main()
