#!/usr/bin/env python3
"""Download, unpack and check the four public releases that the paper uses.

    python3 scripts/get_data.py                              into ../data, next to this repository
    python3 scripts/get_data.py --iugc ~/Downloads/iugc.zip  with the IUGC 2025 zip that you downloaded from Kaggle
    python3 scripts/get_data.py --files ~/Downloads          take every zip that is already in a folder
    python3 scripts/get_data.py --check                      only count the images that are there

  PSFHS      https://doi.org/10.5281/zenodo.10969427         PSFHS.zip, 132 MB, CC BY 4.0
  JNU-IFM    https://doi.org/10.6084/m9.figshare.14371652    about 1.7 GB
  MF-Video   https://doi.org/10.5281/zenodo.17655183         DatasetV3.zip, 1.1 GB, CC BY 4.0
  IUGC 2025  https://www.kaggle.com/datasets/aspirexxx/iugc-ultrasound-dataset-miccai-2025    1.2 GB, CC BY-NC 4.0

PSFHS and MF-Video come from Zenodo and JNU-IFM from figshare, without an account. Kaggle needs one: with the kaggle command
installed and logged in (pip install kaggle) the script fetches IUGC 2025 as well, otherwise download the zip in a browser
and give it with --iugc. By downloading you accept the terms of each provider.

The result is one folder per release, in the layout that the loader and the audit read:

  data/PSFHS_10969427/PSFHS/PSFHS/{image_mha,label_mha}
  data/JNU_IFM_dataset/{image,mask,enhance_mask,frame_label.csv}
  data/MF_Video/.../{train,val,test}/{videos,seg,cls}
  data/IUGC_Ultrasound_Dataset/Dataset/{Training,Validation,Testing}

A step that is done is skipped, so after a stop the same command goes on. Needs about 12 GB of free disk while it unpacks.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
ZENODO = {'PSFHS': ('10969427', 'PSFHS.zip', '86fe4e0556179c7b7d23e78ff0126e0e'),
          'MF-Video': ('17655183', 'DatasetV3.zip', '548cd5d52e3459521522a526d0d25b1b')}
FIGSHARE = '14371652'
KAGGLE = 'aspirexxx/iugc-ultrasound-dataset-miccai-2025'
PAGE = {'PSFHS': 'https://doi.org/10.5281/zenodo.10969427', 'JNU-IFM': 'https://doi.org/10.6084/m9.figshare.14371652',
        'MF-Video': 'https://doi.org/10.5281/zenodo.17655183', 'IUGC 2025': f'https://www.kaggle.com/datasets/{KAGGLE}'}
FOLDER = {'PSFHS': 'PSFHS_10969427', 'JNU-IFM': 'JNU_IFM_dataset', 'MF-Video': 'MF_Video', 'IUGC 2025': 'IUGC_Ultrasound_Dataset'}
IMAGES = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
# images behind the paper (Table II)
EXPECTED = {'PSFHS': {'images': 1358, 'masks': 1358},
            'JNU-IFM': {'frames': 6224, 'masks': 6224},
            'MF-Video': {'train masks': 2575, 'val masks': 40, 'test masks': 300},      # the loader reads 2,569 of the 2,575, see docs/DATA.md
            'IUGC 2025': {'labelled training': 300, 'unlabelled training': 33466, 'validation': 100, 'test': 501}}


# ------------------------------------------------------------------------------------------------------------- download
def md5_of(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def fetch(url, dest, md5=None, tries=5, wait=10.0):
    """download to dest, continue a cut-off transfer, check the md5 if there is one"""
    if os.path.exists(dest) and (md5 is None or md5_of(dest) == md5):
        return dest
    part = dest + '.part'
    for k in range(tries):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        head = {'User-Agent': 'DescentNet/1.0', **({'Range': f'bytes={have}-'} if have else {})}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=head), timeout=120) as r:
                with open(part, 'ab' if have and r.status == 206 else 'wb') as f:
                    shutil.copyfileobj(r, f, 1 << 22)
            got = md5_of(part)
            if md5 is None or got == md5:
                os.replace(part, dest)
                return dest
            print(f'  md5 {got} instead of {md5}, downloading again')
            os.remove(part)
        except Exception as e:
            print(f'  try {k + 1} of {tries} failed: {e!r:.200}')
        time.sleep(wait * (k + 1))
    raise SystemExit(f'could not download {url}. Download it in a browser and give the folder with --files.')


def download(release, zips):
    os.makedirs(zips, exist_ok=True)
    if release in ZENODO:
        record, name, md5 = ZENODO[release]
        print(f'{release}: downloading {name} from Zenodo record {record}')
        return [fetch(f'https://zenodo.org/records/{record}/files/{name}?download=1', os.path.join(zips, name), md5)]
    if release == 'JNU-IFM':
        print(f'{release}: downloading from figshare article {FIGSHARE}')
        with urllib.request.urlopen(urllib.request.Request(f'https://api.figshare.com/v2/articles/{FIGSHARE}',
                                                           headers={'User-Agent': 'DescentNet/1.0'}), timeout=120) as r:
            files = json.load(r)['files']
        return [fetch(f['download_url'], os.path.join(zips, 'JNU_' + re.sub(r'[^\w.\-]', '_', f['name'])), f.get('computed_md5') or None)
                for f in files]
    exe = shutil.which('kaggle')
    if exe:
        print(f'{release}: downloading {KAGGLE} with the kaggle command')
        if subprocess.run([exe, 'datasets', 'download', '-d', KAGGLE, '-p', zips]).returncode == 0:
            return [os.path.join(zips, KAGGLE.split('/')[1] + '.zip')]
    print(f'{release}: this release needs a Kaggle account. Download the zip from\n    {PAGE[release]}\n'
          '  and run this script again with  --iugc /path/to/the.zip')
    return []


# --------------------------------------------------------------------------------------------------------------- unpack
def unpack(path, out):
    with zipfile.ZipFile(path) as z:
        for i in z.infolist():                               # nothing outside the folder, no files that a Mac adds
            parts = i.filename.replace('\\', '/').split('/')
            if i.filename.startswith('/') or '..' in parts or '__MACOSX' in parts or parts[-1].startswith('._'):
                continue
            z.extract(i, out)


def unpack_all(files, out):
    os.makedirs(out, exist_ok=True)
    for f in files:
        if zipfile.is_zipfile(f):
            print(f'  unpacking {os.path.basename(f)}')
            unpack(f, out)
        else:
            shutil.copy2(f, out)
    while True:                                              # zips inside the zip
        inner = [p for p in glob.glob(os.path.join(glob.escape(out), '**', '*.zip'), recursive=True)]
        if not inner:
            return
        for p in inner:
            print(f'  unpacking {os.path.basename(p)} (inside)')
            unpack(p, p[:-4])
            os.remove(p)


def find(root, *wanted):
    """the first folder that holds every wanted entry"""
    for d, sub, files in os.walk(root):
        sub.sort()
        if set(wanted) <= set(sub) | set(files):
            return d
    return None


def arrange(release, raw, data):
    """move the images to the layout that the code reads"""
    base = os.path.join(data, FOLDER[release])
    if release == 'MF-Video':
        found = {}
        for d, sub, _ in os.walk(raw):
            sub.sort()
            if os.path.basename(d) in ('train', 'val', 'test') and 'videos' in sub:
                found.setdefault(os.path.basename(d), d)
        moves = [(found.get(s), os.path.join(base, s)) for s in ('train', 'val', 'test')]
    else:
        wanted, target = {'PSFHS': (('image_mha', 'label_mha'), ('PSFHS', 'PSFHS')),
                          'JNU-IFM': (('image', 'frame_label.csv'), ()),
                          'IUGC 2025': (('Training', 'Testing'), ('Dataset',))}[release]
        moves = [(find(raw, *wanted), os.path.join(base, *target))]
    if any(src is None for src, _ in moves):
        raise SystemExit(f'{release}: the download does not hold the folders that this code reads. The release may have changed; '
                         f'compare it with docs/DATA.md. It was unpacked to {raw}')
    for src, dst in moves:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(src, dst)
    shutil.rmtree(raw)


# ---------------------------------------------------------------------------------------------------------------- check
def n_files(folder, ext=IMAGES, deep=False, keep=lambda p: True):
    if not folder or not os.path.isdir(folder):
        return 0
    n = 0
    for d, sub, files in os.walk(folder):
        n += sum(f.lower().endswith(ext) and not f.startswith('.') and keep(os.path.join(d, f)) for f in files)
        if not deep:
            break
    return n


def count(release, data):
    base = os.path.join(data, FOLDER[release])
    if release == 'PSFHS':
        d = find(base, 'image_mha', 'label_mha') or base
        return {'images': n_files(os.path.join(d, 'image_mha'), '.mha'), 'masks': n_files(os.path.join(d, 'label_mha'), '.mha')}
    if release == 'JNU-IFM':
        d = find(base, 'image', 'frame_label.csv') or base
        return {'frames': n_files(os.path.join(d, 'image')), 'masks': n_files(os.path.join(d, 'enhance_mask'))}
    if release == 'MF-Video':
        out = {}
        for s in ('train', 'val', 'test'):
            d = next((x for x, sub, _ in os.walk(base) if os.path.basename(x) == s and 'videos' in sub), None)
            inside = (lambda p: os.path.basename(os.path.dirname(p)) == 'mask') if s == 'train' else (lambda p: True)
            out[f'{s} masks'] = n_files(d and os.path.join(d, 'seg'), deep=True, keep=inside)
        return out
    d = find(base, 'Training', 'Testing') or base
    t = os.path.join(d, 'Training')
    return {'labelled training': n_files(os.path.join(t, 'Labeled cases')),
            'unlabelled training': n_files(os.path.join(t, 'Unlabeled cases'), deep=True),
            'validation': n_files(os.path.join(d, 'Validation')), 'test': n_files(os.path.join(d, 'Testing'))}


def check(data):
    good = True
    print(f'\nImages in {data}')
    for r, want in EXPECTED.items():
        have = count(r, data)
        ok = have == want
        good &= ok
        print(f'  {r:10s} ' + ', '.join(f'{k} {have[k]:,}' + ('' if have[k] == v else f' (the paper used {v:,})') for k, v in want.items())
              + ('' if ok else '   <- differs'))
    print('All images of the paper are there.' if good else 'Not the images of the paper yet, see the lines marked above.')
    return good


def taken(release, folder):
    """a zip of this release that is already in the folder"""
    names = {'PSFHS': ('PSFHS*.zip',), 'JNU-IFM': ('JNU*.zip', 'jnu*.zip'), 'MF-Video': ('DatasetV3*.zip', 'MF_Video*.zip'),
             'IUGC 2025': ('iugc*.zip', 'IUGC*.zip')}[release]
    return sorted({p for n in names for p in glob.glob(os.path.join(glob.escape(folder), n))})[:1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join(ROOT, '..', 'data'), help='the data folder (default: data/ next to the repository)')
    ap.add_argument('--files', help='folder that already holds some of the zips')
    ap.add_argument('--iugc', help='the IUGC 2025 zip from Kaggle')
    ap.add_argument('--check', action='store_true', help='only count the images')
    ap.add_argument('--keep-zips', action='store_true', help='keep the downloaded zips')
    a = ap.parse_args(argv)
    data = os.path.abspath(os.path.expanduser(a.out))
    if not a.check:
        zips = os.path.join(data, 'zips')
        for r, want in EXPECTED.items():
            if count(r, data) == want:
                print(f'{r}: already there')
                continue
            if os.path.isdir(os.path.join(data, FOLDER[r])):
                print(f'{r}: {os.path.join(data, FOLDER[r])} exists but is not complete. Move it away to fetch it again.')
                continue
            files = [os.path.expanduser(a.iugc)] if r == 'IUGC 2025' and a.iugc else taken(r, os.path.expanduser(a.files)) if a.files else []
            own = not files
            files = files or download(r, zips)
            if not files:
                continue
            raw = os.path.join(data, '_unpacked_' + FOLDER[r])
            shutil.rmtree(raw, ignore_errors=True)
            unpack_all(files, raw)
            arrange(r, raw, data)
            if own and not a.keep_zips:
                for f in files:
                    os.remove(f)
        if os.path.isdir(zips) and not os.listdir(zips):
            os.rmdir(zips)
    return 0 if check(data) else 1


if __name__ == '__main__':
    sys.exit(main())
