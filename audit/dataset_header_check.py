#!/usr/bin/env python3
"""dataset_header_check.py

Reads only file headers inside the dataset zips (or unpacked folders) and reports,
per archive or folder:
  - file counts by type
  - MHA / MHD images: ElementSpacing values and DimSize values, with counts,
    and the numeric file-name range per folder (for example 03744 .. 05101)
  - PNG images: width x height read from the PNG header (a sample per archive)

It changes nothing, uploads nothing and needs no extra packages.

Usage:
  python3 dataset_header_check.py                  # scans $DESCENTNET_WORK/data
  python3 dataset_header_check.py /path/to/folder  # scans that folder instead

The report is printed and also written to $DESCENTNET_WORK/HEADERS.md
(or to ./HEADERS.md when $DESCENTNET_WORK does not exist).
"""
import io
import os
import struct
import sys
import zipfile
from collections import Counter, defaultdict

MAX_NESTED_BYTES = 400 * 1024 * 1024   # zips inside zips larger than this are skipped
PNG_SAMPLE_PER_SOURCE = 3000           # PNG headers read per archive or folder
HEADER_BYTES = 8192                    # bytes read from the start of each MHA file
IMAGE_EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def is_junk(name):
    """macOS metadata entries are not images."""
    base = os.path.basename(name)
    return '__MACOSX/' in name or base.startswith('._') or base == '.DS_Store'


def parse_mha_header(raw):
    """Key/value pairs of an MHA/MHD text header (stops at ElementDataFile)."""
    text = raw.decode('latin-1', errors='replace')
    out = {}
    for line in text.splitlines():
        if '=' not in line:
            continue
        key, val = line.split('=', 1)
        key = key.strip()
        val = val.strip()
        out[key] = val
        if key == 'ElementDataFile':
            break
    return out


def as_tuple(text):
    vals = []
    for tok in text.split():
        try:
            vals.append(round(float(tok), 6))
        except ValueError:
            return (text,)
    return tuple(vals)


def png_size(head):
    if len(head) >= 24 and head[:8] == b'\x89PNG\r\n\x1a\n' and head[12:16] == b'IHDR':
        w, h = struct.unpack('>II', head[16:24])
        return w, h
    return None


class Source(object):
    def __init__(self, label):
        self.label = label
        self.ext = Counter()
        self.spacing = defaultdict(Counter)    # folder -> Counter(spacing tuple)
        self.dims = defaultdict(Counter)       # folder -> Counter(dim tuple)
        self.numbers = defaultdict(list)       # folder -> numeric file-name stems
        self.mha_unread = 0
        self.png_sizes = Counter()
        self.png_read = 0
        self.png_total = 0
        self.notes = []

    def add_mha(self, name, raw):
        folder = os.path.dirname(name) or '.'
        hdr = parse_mha_header(raw)
        if 'ElementSpacing' in hdr or 'DimSize' in hdr:
            self.spacing[folder][as_tuple(hdr.get('ElementSpacing', 'missing'))] += 1
            self.dims[folder][as_tuple(hdr.get('DimSize', 'missing'))] += 1
        else:
            self.mha_unread += 1
        stem = os.path.basename(name).split('.')[0]
        if stem.isdigit():
            self.numbers[folder].append(int(stem))

    def add_png(self, head):
        size = png_size(head)
        if size:
            self.png_sizes[size] += 1


def ext_of(name):
    low = name.lower()
    if low.endswith('.nii.gz'):
        return '.nii.gz'
    return os.path.splitext(low)[1] or '(none)'


def scan_zip(fileobj, label, sources):
    src = Source(label)
    sources.append(src)
    try:
        zf = zipfile.ZipFile(fileobj)
    except zipfile.BadZipFile:
        src.notes.append('not a readable zip (cut download?)')
        return
    except Exception as exc:  # noqa: BLE001
        src.notes.append('could not open: %s' % exc)
        return
    with zf:
        for info in zf.infolist():
            name = info.filename
            if name.endswith('/') or is_junk(name):
                continue
            ext = ext_of(name)
            src.ext[ext] += 1
            try:
                if ext in ('.mha', '.mhd'):
                    with zf.open(info) as fh:
                        src.add_mha(name, fh.read(HEADER_BYTES))
                elif ext == '.png':
                    src.png_total += 1
                    if src.png_read < PNG_SAMPLE_PER_SOURCE:
                        with zf.open(info) as fh:
                            src.add_png(fh.read(24))
                        src.png_read += 1
                elif ext == '.zip':
                    if info.file_size <= MAX_NESTED_BYTES:
                        scan_zip(io.BytesIO(zf.read(info)), label + ' > ' + name, sources)
                    else:
                        src.notes.append('nested zip skipped (too large): %s' % name)
            except Exception as exc:  # noqa: BLE001
                src.notes.append('could not read %s: %s' % (name, exc))


def scan_folder(top, sources):
    loose = {}
    for root, dirs, files in os.walk(top, followlinks=True):
        dirs[:] = [d for d in dirs if d != '__MACOSX' and not d.startswith('.')]
        for fname in sorted(files):
            path = os.path.join(root, fname)
            if is_junk(path):
                continue
            ext = ext_of(fname)
            if ext == '.zip':
                scan_zip(path, os.path.relpath(path, top), sources)
                continue
            rel = os.path.relpath(path, top)
            first = rel.split(os.sep)[0] if os.sep in rel else '.'
            src = loose.get(first)
            if src is None:
                src = Source('folder ' + first)
                loose[first] = src
                sources.append(src)
            src.ext[ext] += 1
            try:
                if ext in ('.mha', '.mhd'):
                    with open(path, 'rb') as fh:
                        src.add_mha(os.path.relpath(path, os.path.join(top, first)), fh.read(HEADER_BYTES))
                elif ext == '.png':
                    src.png_total += 1
                    if src.png_read < PNG_SAMPLE_PER_SOURCE:
                        with open(path, 'rb') as fh:
                            src.add_png(fh.read(24))
                        src.png_read += 1
            except Exception as exc:  # noqa: BLE001
                src.notes.append('could not read %s: %s' % (rel, exc))


def fmt(t):
    parts = []
    for v in t:
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        parts.append(str(v))
    return ' x '.join(parts)


def report(top, sources):
    lines = ['# Dataset header check', '', 'Scanned: `%s`' % top, '']
    if not sources:
        lines.append('No zips or image files found here.')
        return lines
    for src in sources:
        lines.append('## %s' % src.label)
        if src.ext:
            lines.append('- files by type: ' + ', '.join('%s %d' % (k, v) for k, v in src.ext.most_common()))
        else:
            lines.append('- no files')
        for folder in sorted(set(list(src.spacing) + list(src.numbers))):
            sp = src.spacing.get(folder, Counter())
            dm = src.dims.get(folder, Counter())
            n = sum(sp.values())
            lines.append('- MHA folder `%s`: %d headers read' % (folder, n))
            if sp:
                top_sp = ', '.join('%s (%d)' % (fmt(k), v) for k, v in sp.most_common(8))
                lines.append('  - ElementSpacing: %d distinct value(s): %s' % (len(sp), top_sp))
                lines.append('  - DimSize: %d distinct value(s): %s' % (
                    len(dm), ', '.join('%s (%d)' % (fmt(k), v) for k, v in dm.most_common(5))))
            nums = sorted(src.numbers.get(folder, []))
            if nums:
                gaps = (nums[-1] - nums[0] + 1) - len(set(nums))
                lines.append('  - numeric file names: %d, from %05d to %05d, %d missing inside that range' % (
                    len(nums), nums[0], nums[-1], gaps))
        if src.mha_unread:
            lines.append('- MHA files without a readable header: %d' % src.mha_unread)
        if src.png_total:
            sizes = ', '.join('%s (%d)' % (fmt(k), v) for k, v in src.png_sizes.most_common(6))
            lines.append('- PNG: %d files, %d headers read; sizes (width x height): %s' % (
                src.png_total, src.png_read, sizes or 'none readable'))
            lines.append('  - PNG files give no pixel size in mm for the ultrasound image')
        for note in src.notes[:10]:
            lines.append('- note: %s' % note)
        if len(src.notes) > 10:
            lines.append('- note: %d more problems not shown' % (len(src.notes) - 10))
        lines.append('')
    return lines


def main():
    home = os.path.expanduser('~')
    top = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get('DESCENTNET_WORK', os.path.join(home, 'descentnet_work')), 'data')
    top = os.path.abspath(os.path.expanduser(top))
    if not os.path.isdir(top):
        print('Folder not found: %s' % top)
        print('Run it with the folder that holds your dataset zips, for example:')
        print('  python3 dataset_header_check.py ~/descentnet_work/data')
        return 1
    sources = []
    scan_folder(top, sources)
    lines = report(top, sources)
    text = '\n'.join(lines) + '\n'
    print(text)
    out_dir = os.environ.get('DESCENTNET_WORK', os.path.join(home, 'descentnet_work')) if os.path.isdir(os.environ.get('DESCENTNET_WORK', os.path.join(home, 'descentnet_work'))) else os.getcwd()
    out = os.path.join(out_dir, 'HEADERS.md')
    with open(out, 'w') as fh:
        fh.write(text)
    print('Saved: %s' % out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
