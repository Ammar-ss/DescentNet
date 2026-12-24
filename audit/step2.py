#!/usr/bin/env python3
"""step2.py: the overlap between the releases, on every image (Section III of the paper). CPU only, no models.

    python audit/step2.py

Parts, in this order. A part that already finished is not repeated, so after any stop run the same command again.

  data     checks that the four release folders are in $DESCENTNET_WORK/data (scripts/get_data.py puts them there), or
           unpacks one combined zip of them given with --zip
  labels   copies every label and text file of the releases (.csv .json .md .txt .docx) into the output
  overlap  near-copies and shared recording times between 9 image sets: PSFHS, JNU-IFM, the four IUGC 2025
           folders (labelled training, unlabelled training, validation, testing) and the MF-Video train, val
           and test frames
  pack     $DESCENTNET_WORK/out/step2.zip

options:
  --only PART[,PART]   run only these parts (pack always runs at the end)
  --skip PART[,PART]   leave these parts out
  --zip PATH           one zip that holds the four release folders
"""
import os
import sys

# never import from the folder this script sits in (it holds other .py files with common names)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE]

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime as dt  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import zipfile  # noqa: E402
import zlib  # noqa: E402

VERSION = '2026-11-30'
HOME = os.path.expanduser('~')
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root: src/, configs/, runs/, cache/
WORK = os.environ.get('DESCENTNET_WORK', os.path.join(HOME, 'descentnet_work'))  # data/ and out/
KIT = os.path.join(REPO, 'audit')  # dataset_overlap_audit.py, cpu_mamba/
RES = REPO  # the code and, after training, runs/ (checkpoints and stored results)
DATA = os.path.join(WORK, 'data')
OUT = os.path.join(WORK, 'out')
S2 = os.path.join(OUT, 'step2')
PACK = os.path.join(WORK, 'out', 'step2.zip')

PARTS = ('data', 'labels', 'overlap')
DATASET_DIRS = ('PSFHS_10969427', 'JNU_IFM_dataset', 'IUGC_Ultrasound_Dataset', 'MF_Video')
SKIP_PREFIXES = ('JNU_IFM_dataset/IUGC_Ultrasound_Dataset/',)      # byte-identical second copy of IUGC 2025
SKIP_FILES = ('PSFHS_10969427/PSFHS.zip',)                          # same files as PSFHS_10969427/PSFHS/
LABEL_EXT = ('.csv', '.json', '.md', '.txt', '.docx')
LMK = ('PS1', 'PS2', 'FH1', 'FH2')


# ------------------------------------------------------------------------------------------------ small helpers
class Tee:
    """everything printed goes to the terminal and to step2.log"""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, s):
        self.stream.write(s)
        try:
            self.log.write(s)
        except ValueError:                      # log already closed at exit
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


def gb(n):
    return f'{n / 1e9:.2f} GB'


def mb(n):
    return f'{n / 1e6:.1f} MB'


def rel_work(p):
    """path relative to $DESCENTNET_WORK (keeps user names out of the pack)"""
    if not p:
        return ''
    p = str(p)
    try:
        r = os.path.relpath(p, WORK)
    except ValueError:
        return p
    return p if r.startswith('..') else r.replace(os.sep, '/')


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


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def md_table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v and abs(v) != float('inf') else None


def mean_of(values):
    v = [x for x in (num(y) for y in values) if x is not None]
    return (sum(v) / len(v), len(v)) if v else (None, 0)


def fmt(x, d=4):
    return '' if x is None else f'{x:.{d}f}'


def same_size(path, size):
    try:
        return os.path.getsize(path) == size
    except OSError:
        return False


# ------------------------------------------------------------------------------------------------------- data
def find_dataset_zip(explicit):
    if explicit:
        p = os.path.abspath(os.path.expanduser(explicit))
        if not os.path.isfile(p):
            raise SystemExit(f'--zip: there is no file at {p}')
        return p
    return None


def plan_members(z):
    """(prefix, [(info, path inside $DESCENTNET_WORK/data)], [left-out infos], [unsafe names])"""
    files = [i for i in z.infolist() if not i.is_dir()]
    prefix = ''
    tops = {i.filename.split('/', 1)[0] for i in files}
    if len(tops) == 1 and all('/' in i.filename for i in files) and next(iter(tops)) not in DATASET_DIRS:
        prefix = next(iter(tops)) + '/'
    plan, left, odd = [], [], []
    for i in files:
        name = i.filename
        base = name.rsplit('/', 1)[-1]
        if name.startswith('__MACOSX/') or '/__MACOSX/' in name or base.startswith('._') or base == '.DS_Store':
            continue
        rel = name[len(prefix):] if prefix and name.startswith(prefix) else name
        if rel.startswith(SKIP_PREFIXES) or rel in SKIP_FILES:
            left.append(i)
            continue
        parts = rel.split('/')
        if rel.startswith('/') or '\\' in rel or '..' in parts or '' in parts or ':' in parts[0]:
            odd.append(rel)
            continue
        plan.append((i, rel))
    return prefix, plan, left, odd


def part_data(state, args):
    zp = find_dataset_zip(args.zip)
    if zp is None:
        missing = [d for d in DATASET_DIRS if not os.path.isdir(os.path.join(DATA, d))]
        if not missing:
            return 'the four release folders are in $DESCENTNET_WORK/data'
        raise SystemExit(f'not in {DATA}: ' + ', '.join(missing) + '. Run scripts/get_data.py, or give one zip of the four '
                         'folders with --zip.')
    state['zip'] = zp
    say(f'dataset zip: {zp} ({gb(os.path.getsize(zp))})')
    os.makedirs(DATA, exist_ok=True)
    rows, problems = [], []
    with zipfile.ZipFile(zp) as z:
        prefix, plan, left, odd = plan_members(z)
        dst_of = {rel: os.path.join(DATA, *rel.split('/')) for _, rel in plan}
        todo = [(i, rel) for i, rel in plan if not same_size(dst_of[rel], i.file_size)]
        need = sum(i.file_size for i, _ in todo)
        free = shutil.disk_usage(DATA).free
        say(f'{len(plan):,} files belong in $DESCENTNET_WORK/data ({gb(sum(i.file_size for i, _ in plan))}); '
            f'{len(plan) - len(todo):,} already there; {len(todo):,} to unpack ({gb(need)}); free disk {gb(free)}')
        say(f'left out on purpose: {len(left):,} files ({gb(sum(i.file_size for i in left))}), the second IUGC copy '
            'inside JNU_IFM_dataset and PSFHS.zip (both byte-identical to folders that are unpacked)')
        if odd:
            say(f'NOT unpacked, unsafe names ({len(odd)}): {odd[:5]}')
        if need + 1e9 > free:
            raise SystemExit(f'not enough free disk: {gb(need + 1e9)} needed, {gb(free)} free')
        t0, done_b, last = time.time(), 0, 0
        for k, (i, rel) in enumerate(todo, 1):
            dst = dst_of[rel]
            tmp = dst + '.part'
            try:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with z.open(i) as src, open(tmp, 'wb') as fh:       # zipfile checks the CRC at the end of each file
                    shutil.copyfileobj(src, fh, 1 << 20)
                os.replace(tmp, dst)
            except (zipfile.BadZipFile, zlib.error, OSError, EOFError) as e:
                problems.append(f'{rel}: {type(e).__name__}: {e}')
                say(f'   PROBLEM {problems[-1]}')
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                if len(problems) >= 20:
                    raise SystemExit('20 files could not be unpacked, stopped (see the lines above)')
                continue
            done_b += i.file_size
            if done_b - last >= 5e8 or k == len(todo):
                last = done_b
                say(f'   unpacked {gb(done_b)} of {gb(need)} ({k:,} of {len(todo):,} files, {time.time() - t0:.0f} s)')
        bad = [rel for i, rel in plan if not same_size(dst_of[rel], i.file_size)]
        for d in DATASET_DIRS + ('(other)',):
            mine = [(i, rel) for i, rel in plan
                    if (rel.startswith(d + '/') if d != '(other)' else rel.split('/')[0] not in DATASET_DIRS)]
            if not mine and d == '(other)':
                continue
            ok = sum(1 for i, rel in mine if same_size(dst_of[rel], i.file_size))
            rows.append([d, f'{len(mine):,}', f'{ok:,}', gb(sum(i.file_size for i, _ in mine))])
    state['data_table'] = md_table(['folder in $DESCENTNET_WORK/data', 'files in the zip', 'in place, right size', 'size'], rows)
    state['data_left_out'] = f'{len(left):,} files ({gb(sum(i.file_size for i in left))})'
    say(state['data_table'])
    if bad:
        raise SystemExit(f'{len(bad)} files are missing or have the wrong size, e.g. {bad[:3]}')
    return f'{len(plan):,} of {len(plan):,} files in place with the right size; {state["data_left_out"]} left out'


# ----------------------------------------------------------------------------------------------------- labels
def part_labels(state, args):
    dst_root = os.path.join(S2, 'labels')
    n = total = 0
    for d in DATASET_DIRS:
        root = os.path.join(DATA, d)
        for dp, dns, fns in os.walk(root):
            if d == 'JNU_IFM_dataset' and os.path.abspath(dp) == os.path.abspath(root):
                dns[:] = [x for x in dns if x != 'IUGC_Ultrasound_Dataset']
            dns.sort()
            for f in sorted(fns):
                if f.startswith('.') or not f.lower().endswith(LABEL_EXT):
                    continue
                src = os.path.join(dp, f)
                out = os.path.join(dst_root, os.path.relpath(src, DATA))
                os.makedirs(os.path.dirname(out), exist_ok=True)
                shutil.copy2(src, out)
                n += 1
                total += os.path.getsize(src)
    notes = [f'{n} label and text files ({mb(total)})']
    if n == 0:
        raise SystemExit('no label files found in $DESCENTNET_WORK/data (did the data part run?)')
    return '; '.join(notes)


# ---------------------------------------------------------------------------------------------------- overlap
def run_logged(cmd):
    say('running: ' + ' '.join(f'"{c}"' if ' ' in c else c for c in cmd))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         encoding='utf-8', errors='replace')
    for line in p.stdout:
        sys.stdout.write(line)
    return p.wait()


def part_overlap(state, args):
    out = os.path.join(S2, 'overlap9')
    report = os.path.join(out, 'OVERLAP_REPORT.md')
    if os.path.exists(report):
        return 'already done'
    script = os.path.join(KIT, 'dataset_overlap_audit.py')
    if not os.path.isfile(script):
        raise SystemExit(f'{script} is missing')
    iugc = os.path.join(DATA, 'IUGC_Ultrasound_Dataset', 'Dataset')
    cache = os.path.join(RES, 'cache')
    sets = [('PSFHS', os.path.join(DATA, 'PSFHS_10969427')),
            ('JNU-IFM', os.path.join(DATA, 'JNU_IFM_dataset')),
            ('IUGC25-train-labelled', os.path.join(iugc, 'Training', 'Labeled cases')),
            ('IUGC25-train-unlabelled', os.path.join(iugc, 'Training', 'Unlabeled cases')),
            ('IUGC25-val', os.path.join(iugc, 'Validation')),
            ('IUGC25-test', os.path.join(iugc, 'Testing')),
            ('MFV-train', os.path.join(cache, 'mfv_frames_train')),
            ('MFV-val', os.path.join(cache, 'mfv_frames_val')),
            ('MFV-test', os.path.join(cache, 'mfv_frames_test'))]
    missing = [n for n, p in sets if not os.path.isdir(p)]
    sets = [(n, p) for n, p in sets if os.path.isdir(p)]
    if missing:                              # an incomplete comparison would be kept as finished
        raise SystemExit(f'image sets not found: {", ".join(missing)}. Run scripts/get_data.py, and kaggle/check_data.py for the MF-Video frames')
    skip = r'(?i)(label(?!l?ed)|mask|annot(?!ated)|segment|(^|[/_.-])gt([/_.-]|$))'
    try:
        if KIT not in sys.path:
            sys.path.insert(0, KIT)
        import dataset_overlap_audit as OA
        skip = OA.SKIP_DEFAULT
    except Exception:
        pass
    skip += r'|^IUGC_Ultrasound_Dataset/'     # the second IUGC copy, in case it sits inside JNU_IFM_dataset
    cmd = [sys.executable, script] + [x for n, p in sets for x in ('--data', f'{n}={p}')] + \
          ['--out', out, '--within', '--skip', skip]
    code = run_logged(cmd)
    if code != 0 or not os.path.exists(report):
        raise SystemExit(f'the overlap check stopped (exit code {code}); see step2.log')
    return f'{len(sets)} image sets compared'


# ------------------------------------------------------------------------------------------------ report, pack
def write_report(state, args):
    st = state['status']
    L = ['# DescentNet step 2', '',
         f'{dt.datetime.now():%Y-%m-%d %H:%M}, step2.py version {VERSION}, Python {platform.python_version()}, '
         f'{platform.machine()}, {os.cpu_count()} CPU threads' +
         (f', PyTorch {state["torch"].__version__}' if state.get('torch') is not None else ''), '',
         md_table(['part', 'result', 'minutes', 'note'],
                  [[p, st[p][0], f'{st[p][1] / 60:.1f}', st[p][2]] for p in st]), '']
    if state.get('zip'):
        L += [f'Dataset zip: `{os.path.basename(state["zip"])}`, {gb(os.path.getsize(state["zip"]))}.', '']
    if state.get('data_table'):
        L += ['## Data in $DESCENTNET_WORK/data', '', state['data_table'], '',
              f'Left out on purpose: {state.get("data_left_out", "")}: the second copy of IUGC_Ultrasound_Dataset '
              'inside JNU_IFM_dataset and PSFHS_10969427/PSFHS.zip, both byte-identical to unpacked folders.', '']
    if os.path.exists(os.path.join(S2, 'overlap9', 'OVERLAP_REPORT.md')):
        L += ['## Overlap', '', 'See `overlap9/OVERLAP_REPORT.md` and `overlap9/examples.png`.', '']
    with open(os.path.join(S2, 'STEP2_REPORT.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')


def pack():
    items = []
    for dp, dns, fns in os.walk(S2):
        dns.sort()
        for f in sorted(fns):
            if f.endswith(('.part', '.tmp')):
                continue
            full = os.path.join(dp, f)
            items.append((full, os.path.join('step2', os.path.relpath(full, S2))))
    os.makedirs(os.path.dirname(PACK), exist_ok=True)
    tmp = PACK + '.tmp'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for full, arc in items:
            z.write(full, arc)
    os.replace(tmp, PACK)
    return len(items), os.path.getsize(PACK)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--only', default='', help='comma-separated parts: ' + ', '.join(PARTS))
    ap.add_argument('--skip', default='', help='comma-separated parts to leave out')
    ap.add_argument('--zip', default=None, help='one zip that holds the four release folders')
    a = ap.parse_args()
    only = [p for p in a.only.split(',') if p]
    skip = [p for p in a.skip.split(',') if p]
    bad = [p for p in only + skip if p not in PARTS]
    if bad:
        ap.error(f'unknown part(s): {", ".join(bad)}; parts are {", ".join(PARTS)}')
    parts = [p for p in PARTS if (not only or p in only) and p not in skip]

    os.makedirs(S2, exist_ok=True)
    log = open(os.path.join(S2, 'step2.log'), 'a', encoding='utf-8')
    sys.stdout, sys.stderr = Tee(sys.__stdout__, log), Tee(sys.__stderr__, log)
    say(f'\n===== step2.py {VERSION}, started {dt.datetime.now():%Y-%m-%d %H:%M} =====')
    say(f'Python {platform.python_version()} at {sys.executable}')
    try:
        __import__('numpy')
    except ImportError:
        say('This Python has no numpy, so only the data and labels parts can run.')
        parts = [p for p in parts if p in ('data', 'labels')]
    state = {'status': {}}
    t_all = time.time()
    for part in parts:
        say(f'\n===== {part} =====')
        t = time.time()
        try:
            note = {'data': part_data, 'labels': part_labels, 'overlap': part_overlap}[part](state, a) or ''
            result = 'done'
        except SystemExit as e:
            result, note = 'FAILED', str(e)
        except Exception as e:
            result, note = 'FAILED', f'{type(e).__name__}: {e}'
            traceback.print_exc()
        state['status'][part] = (result, time.time() - t, note)
        say(f'----- {part}: {result} ({(time.time() - t) / 60:.1f} min) {note}')
    say('\n===== pack =====')
    write_report(state, a)
    say(open(os.path.join(S2, 'STEP2_REPORT.md')).read())
    say(f'total time {(time.time() - t_all) / 60:.0f} min')
    n, size = pack()
    say(f'\nPACKED: {PACK} ({mb(size)}, {n} files)')
    failed = [p for p, v in state['status'].items() if v[0] != 'done']
    say('ALL PARTS DONE' if not failed else f'NOT DONE: {", ".join(failed)} ')
    sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    log.close()
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
