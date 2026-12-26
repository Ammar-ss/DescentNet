#!/usr/bin/env python3
"""step3.py: the split, the AoP of four models, the label values in the masks and the BatchNorm comparison. CPU only, no training.

    python audit/step3.py

Parts, in this order (a part that already finished is not repeated, so after any stop run the same command again):
  models  checks the four models analysed in detail (main, joint_dtnet, lmk_phdnet, abl_A4) in runs/seed42/ of the
          repository, or copies them there from the folder given with --from
  check   loads the four releases. The test images must be exactly those of runs/eval/per_image.csv. Also writes the
          split (train/val/test), labels and pixel size of every image as the code uses them
  aop     AoP and landmark error of the four models on the in-split test images with landmarks and on the 501 IUGC
          Testing images. Each image's landmark error is compared with the stored result: about 0 means these are
          the same trained models that produced the stored numbers
  masks   pixel count of every label value in every scored mask (how much of the scored area is symphysis)
  bn      the 17 baselines of runs_stale_batchnorm: averaged copy (the one that was scored) against the raw copy of the
          same training run, on the same 96 test images
  pack    $DESCENTNET_WORK/out/step3.zip

options:  --only PART[,PART]   --skip PART[,PART]   --from FOLDER (holds the four model folders)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE]

import argparse  # noqa: E402
import collections  # noqa: E402
import csv  # noqa: E402
import datetime as dt  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
import zipfile  # noqa: E402

VERSION = '2026-12-01b'
HOME = os.path.expanduser('~')
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root: src/, configs/, runs/, cache/
WORK = os.environ.get('DESCENTNET_WORK', os.path.join(HOME, 'descentnet_work'))  # data/ and out/
KIT = os.path.join(REPO, 'audit')  # dataset_overlap_audit.py, cpu_mamba/
RES = REPO  # the code and, after training, runs/ (checkpoints and stored results)
DATA = os.path.join(WORK, 'data')
OUT = os.path.join(WORK, 'out')
S3 = os.path.join(OUT, 'step3')
PACK = os.path.join(WORK, 'out', 'step3.zip')

PARTS = ('models', 'check', 'aop', 'masks', 'bn')
DATA_KEYS = {'PSFHS': ('psfhs',), 'JNU': ('jnu',), 'IUGC': ('iugc',), 'MFVIDEO': ('mf_video', 'mfvideo', 'mf-video')}
WANT = {'main': 'main_best.pth', 'joint_dtnet': 'dtnet_best.pth', 'lmk_phdnet': 'phdnet_best.pth',
        'abl_A4': 'abl_A4_best.pth'}
KNOWN_WRONG = {   # md5 of checkpoints from other runs, which must not be scored as the main runs
    '40076351543cb74ee07581a342322826': 'DescentNet trained on another split (runs_other_splits/seed1)',
    'b54c6521d1e3a07170f89471655e5750': 'DTNet from the run with stale BatchNorm statistics (runs_stale_batchnorm)',
    'dcc5e5025f4e34dd0b20caed9836e80b': 'PHDNet from the run with stale BatchNorm statistics (runs_stale_batchnorm)'}
NEVER_FROM = {'runs_stale_batchnorm', 'runs_other_splits', 'runs_original_landmark_order', 'runs_second_softmax', 'runs_smoke', 'retraining', 'zoom_range',
              'seed1', 'seed2'}
SKIP_DIRS = {'Library', '.Trash', 'node_modules', '.git', '__MACOSX', 'descentnet_work', 'descentnet-env', 'Applications'}
LMK = ('PS1', 'PS2', 'FH1', 'FH2')


# ------------------------------------------------------------------------------------------------ small helpers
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


def rel_work(p):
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


def median_of(values):
    v = sorted(x for x in (num(y) for y in values) if x is not None)
    return v[len(v) // 2] if v else None


def fmt(x, d=4):
    return '' if x is None else f'{x:.{d}f}'


def md5_of(path):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def sample_id(s, i):
    """the id the stored results use (same rule as scripts/evaluate.py)"""
    return str(s.get('id', s.get('image_path', i)))


def pick_subset(te, per_dataset):
    seen, out = collections.Counter(), []
    for i, s in enumerate(te):
        ds = s.get('dataset', '?')
        if seen[ds] < per_dataset:
            seen[ds] += 1
            out.append((i, s))
    return out


# ----------------------------------------------------------------------------------- earlier code: setup, ctx
def find_data():
    found, missing = {}, []
    entries = sorted(os.listdir(DATA)) if os.path.isdir(DATA) else []
    for key, words in DATA_KEYS.items():
        hits = [e for e in entries if any(w in e.lower() for w in words) and not e.startswith('.')]
        zips = [e for e in hits if e.lower().endswith('.zip')]
        pick = zips[0] if zips else (hits[0] if hits else None)
        if pick:
            found[key] = os.path.join(DATA, pick)
        else:
            missing.append(key)
    return found, missing


def find_cpu_mamba():
    """folder of audit/cpu_mamba, the plain PyTorch stand-in for the mamba_ssm package"""
    cands = [os.path.join(KIT, 'cpu_mamba')]
    cands += [os.path.dirname(os.path.dirname(p))
              for p in sorted(glob.glob(os.path.join(KIT, '**', 'mamba_ssm', '__init__.py'), recursive=True))]
    for c in cands:
        if os.path.isfile(os.path.join(c, 'mamba_ssm', '__init__.py')):
            return c
    return None


def bootstrap(state):
    """set up the earlier code once (must happen before it is imported)"""
    if 'torch' in state:
        return state['torch']
    if not os.path.isdir(os.path.join(RES, 'src', 'descentnet')):
        raise SystemExit(f'{RES} is missing')
    found, missing = find_data()
    if missing:
        raise SystemExit('not in $DESCENTNET_WORK/data: ' + ', '.join(missing) + ' (run step2.py first: its data part)')
    os.environ['DN_CONFIG'] = os.path.join(RES, 'configs', 'config.yaml')
    os.environ['SAVE_ROOT'] = os.path.join(RES, 'runs')
    os.environ['DN_CACHE'] = os.path.join(RES, 'cache')
    os.environ['DN_WORKERS'] = '0'
    for key, path in found.items():
        os.environ[key + '_PATH'] = path
        say(f'  {key:8s} {path}')
    cm = find_cpu_mamba()
    if cm is None:
        raise SystemExit(f'the plain PyTorch stand-in for mamba_ssm (cpu_mamba) was not found under {KIT}')
    sys.path[:0] = [cm, os.path.join(RES, 'src'), os.path.join(RES, 'scripts')]
    warnings.filterwarnings('ignore')
    import mamba_ssm
    say(f'  mamba_ssm from {mamba_ssm.__file__}')
    import torch
    state['torch'] = torch
    return torch


def get_ctx(state):
    if 'ctx' in state:
        return state['ctx']
    if 'ctx_error' in state:
        raise SystemExit(state['ctx_error'])
    try:
        bootstrap(state)
        from descentnet.data import setup
        say('loading the four datasets with the earlier code (5 to 15 minutes)')
        t = time.time()
        state['ctx'] = setup(seed=42, smoke=False)
        say(f'loaded in {time.time() - t:.0f} s')
    except SystemExit as e:
        state['ctx_error'] = f'the earlier code could not load the datasets: {e}'
        raise SystemExit(state['ctx_error'])
    except Exception as e:
        traceback.print_exc()
        state['ctx_error'] = f'the earlier code could not load the datasets: {type(e).__name__}: {e}'
        raise SystemExit(state['ctx_error'])
    return state['ctx']


# ------------------------------------------------------------------------------------------------------ models
def find_candidates(roots, max_depth=6):
    """{model: [paths]}: *_best.pth files inside a folder named like the model, never from the wrong runs"""
    found = {k: [] for k in WANT}
    for root in roots:
        root = os.path.abspath(os.path.expanduser(root))
        if not os.path.isdir(root):
            continue
        base_depth = root.rstrip(os.sep).count(os.sep)
        for dp, dns, fns in os.walk(root):
            if dp.rstrip(os.sep).count(os.sep) - base_depth >= max_depth:
                dns[:] = []
            dns[:] = [d for d in dns if d not in SKIP_DIRS and d not in NEVER_FROM and not d.startswith('.')]
            parts = set(os.path.relpath(dp, root).split(os.sep))
            if parts & NEVER_FROM:
                continue
            name = os.path.basename(dp)
            if name in WANT:
                for f in fns:
                    if f.endswith('_best.pth') and not f.startswith('._'):
                        found[name].append(os.path.join(dp, f))
    return found


def choose(name, paths, md5s, known_wrong):
    """(path or None, message): one file per model; known wrong files are refused; ties go to four_checkpoint"""
    ok = [p for p in paths if md5s[p] not in known_wrong]
    refused = [p for p in paths if md5s[p] in known_wrong]
    note = ''.join(f'\n      refused (known wrong: {known_wrong[md5s[p]]}): {p}' for p in refused)
    if not ok:
        return None, f'no usable file found{note}'
    distinct = {md5s[p] for p in ok}
    if len(distinct) == 1:
        return sorted(ok, key=lambda p: ('four_checkpoint' not in p, len(p)))[0], note
    pref = [p for p in ok if 'four_checkpoint' in p]
    if len({md5s[p] for p in pref}) == 1:
        return pref[0], note + ''.join(f'\n      not used (a different file): {p}' for p in ok if p not in pref)
    return None, 'several different files, cannot tell which is right:' + ''.join(
        f'\n      {p} (md5 {md5s[p]})' for p in ok) + note + '\n   run again with --from and the folder that holds the right one'


def check_checkpoint(torch, E, name, path, md5):
    info = {'model': name, 'file': os.path.basename(path), 'source': path, 'size_bytes': os.path.getsize(path),
            'md5': md5}
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(ck, dict):
        raise ValueError('not a checkpoint dictionary')
    info['epoch'] = ck.get('epoch')
    info['best_val'] = ck.get('best_val')
    m, tag, key, kw = E.build(name)
    if not isinstance(ck.get(key), dict):
        key = 'model'
    info['weights_used'] = key
    for copy in ('model', 'ema'):
        sd = ck.get(copy)
        if not isinstance(sd, dict):
            info[f'{copy}_copy'] = 'missing'
            continue
        res = m.load_state_dict(sd, strict=False)
        missing = [k for k in res.missing_keys if not k.endswith('num_batches_tracked')]
        info[f'{copy}_copy'] = f'{len(sd)} tensors, {len(missing)} missing, {len(res.unexpected_keys)} unexpected'
        if copy == key and missing:
            raise ValueError(f'the {copy} weights do not fit {name}: {len(missing)} tensors missing')
    if not isinstance(ck.get(key), dict):
        raise ValueError('the file holds no weight copy')
    info['parameters_millions'] = round(sum(p.numel() for p in m.parameters()) / 1e6, 2)
    return info


def part_models(state, args):
    torch = bootstrap(state)
    import evaluate as E
    roots = [args.src] if args.src else [os.path.join(RES, 'runs', 'seed42')]
    say('looking for the 4 model folders in: ' + ', '.join(rel_work(r) for r in roots))
    found = find_candidates(roots)
    problems, infos = [], []
    for name in WANT:
        paths = found[name]
        md5s = {p: md5_of(p) for p in paths}
        path, note = choose(name, paths, md5s, KNOWN_WRONG)
        if path is None:
            say(f'   {name}: {note}')
            problems.append(f'{name}: no usable file')
            continue
        say(f'   {name}: {path}{note}')
        try:
            info = check_checkpoint(torch, E, name, path, md5s[path])
        except Exception as e:
            say(f'   {name}: NOT USABLE: {type(e).__name__}: {e}')
            problems.append(f'{name}: not usable')
            continue
        dst_dir = os.path.join(RES, 'runs', 'seed42', name)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, WANT[name])
        for f in os.listdir(dst_dir):
            if f.endswith('_best.pth') and f != WANT[name]:
                os.replace(os.path.join(dst_dir, f), os.path.join(dst_dir, f + '.old'))
        current = md5_of(dst) if os.path.exists(dst) else None
        if current == info['md5']:
            say(f'   {name}: already in place')
        else:
            if current in KNOWN_WRONG:
                say(f'   {name}: replacing a file from another run ({KNOWN_WRONG[current]})')
            tmp = dst + '.part'
            shutil.copyfile(path, tmp)
            if md5_of(tmp) != info['md5']:
                os.remove(tmp)
                problems.append(f'{name}: copy failed')
                continue
            os.replace(tmp, dst)
            say(f'   {name}: placed at {rel_work(dst)}')
        say(f'   {name}: {info["size_bytes"] / 1e6:.1f} MB, md5 {info["md5"]}, epoch {info["epoch"]}, '
            f'{info["parameters_millions"]} M parameters; trained copy {info["model_copy"]}; EMA copy {info["ema_copy"]}')
        infos.append(info)
    with open(os.path.join(S3, 'checkpoints.json'), 'w') as fh:
        json.dump(infos, fh, indent=1, default=str)
    state['ckpt_table'] = md_table(
        ['model', 'file', 'MB', 'md5', 'epoch', 'M parameters'],
        [[i['model'], i['file'], f'{i["size_bytes"] / 1e6:.1f}', i['md5'], i['epoch'], i['parameters_millions']]
         for i in infos])
    if problems:
        raise SystemExit('; '.join(problems))
    return f'{len(infos)} of 4 in place'


# ------------------------------------------------------------------------------------------------------- check
def landmark_xy(v):
    if isinstance(v, (list, tuple)) and len(v) >= 2:
        x, y = num(v[0]), num(v[1])
        if x is not None and y is not None:
            return round(x, 3), round(y, 3)
    return '', ''


def sample_row(s, split, pos, D):
    meta = s.get('metadata') or {}
    task = s.get('task') or {}
    bio = s.get('biometry') or {}
    lm = s.get('landmarks') or {}
    shape = meta.get('original_shape') or ('', '')
    try:
        group = str(D._video_id(s))
    except Exception:
        group = ''
    if group.startswith('__single__'):
        group = '__single__' + rel_work(group[len('__single__'):])
    try:
        ps_used = D.get_pixel_size(s)
    except Exception:
        ps_used = ''
    r = {'split': split, 'pos': pos, 'id': sample_id(s, pos), 'dataset': s.get('dataset', ''),
         'domain': s.get('domain', ''), 'group': group,
         'image': rel_work(s.get('image_path')), 'mask': rel_work(s.get('segmentation_path')),
         'has_seg': int(bool(task.get('has_segmentation'))), 'has_lmk': int(bool(task.get('has_landmarks'))),
         'pixel_size_in_file': '' if meta.get('pixel_size') is None else meta.get('pixel_size'),
         'pixel_size_used': ps_used, 'orig_h': shape[0] if len(shape) > 0 else '',
         'orig_w': shape[1] if len(shape) > 1 else '', 'patient_id': s.get('patient_id', ''),
         'class': s.get('class_label') or s.get('std_class') or ''}
    for k in LMK:
        r[k + '_x'], r[k + '_y'] = landmark_xy(lm.get(k))
    r['AoP'] = '' if num(bio.get('AoP')) is None else bio.get('AoP')
    r['HSD'] = '' if num(bio.get('HSD')) is None else bio.get('HSD')
    return r


def part_check(state, args):
    ctx = get_ctx(state)
    from descentnet import data as D
    te = ctx['te']
    stored = [r for r in read_csv(os.path.join(RES, 'runs', 'eval', 'per_image.csv')) if r['model'] == 'main']
    st_by_idx = {int(r['idx']): r for r in stored}
    mine = [(i, sample_id(s, i), s.get('dataset', '?')) for i, s in enumerate(te)]
    same_pos = sum(1 for i, sid, ds in mine if i in st_by_idx and st_by_idx[i]['id'] == sid)
    ids_st, ids_me = {r['id'] for r in stored}, {sid for _, sid, _ in mine}
    with open(os.path.join(OUT, 'test_ids_mac.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['idx', 'id', 'dataset'])
        w.writerows(mine)
    c_me = collections.Counter(ds for _, _, ds in mine)
    c_st = collections.Counter(r['dataset'] for r in stored)
    L = ['# DescentNet data check', '', f'{dt.datetime.now():%Y-%m-%d %H:%M}', '',
         f'{len(ctx["all_samples"])} images loaded; train {len(ctx["tr"])}, val {len(ctx["va"])}, test {len(te)}', '',
         '| dataset | test images now | test images in the stored results |', '|---|---|---|']
    for ds in sorted(set(c_me) | set(c_st)):
        L.append(f'| {ds} | {c_me.get(ds, 0)} | {c_st.get(ds, 0)} |')
    L += ['', f'- same image at the same position: {same_pos} of {len(stored)}',
          f'- in both (any position): {len(ids_st & ids_me)}; only now: {len(ids_me - ids_st)}; '
          f'only stored: {len(ids_st - ids_me)}']
    exact = same_pos == len(stored) == len(mine)
    try:
        import evaluate_iugc_test as EI
        it = EI.iugc_testing_samples()
        st_it = [r for r in read_csv(os.path.join(RES, 'runs', 'eval_iugc_test', 'per_image.csv')) if r['model'] == 'main']
        same_it = sum(1 for i, s in enumerate(it) if i < len(st_it) and st_it[i]['id'] == sample_id(s, i))
        L.append(f'- IUGC Testing images now: {len(it)}; stored: {len(st_it)}; same at the same position: {same_it}')
        exact = exact and same_it == len(st_it) == len(it)
        state['iugc_testing'] = it
    except SystemExit as e:
        L.append(f'- IUGC Testing: {e}')
        exact = False
    L += ['', '**SAME TEST IMAGES AS BEFORE.**' if exact else '**THE TEST IMAGES DIFFER from the stored results.**', '']
    with open(os.path.join(OUT, 'CHECK.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    say('\n'.join(L))
    rows, seen = [], set()
    for key, split in (('tr', 'train'), ('va', 'val'), ('te', 'test')):
        for pos, s in enumerate(ctx.get(key) or []):
            seen.add(id(s))
            rows.append(sample_row(s, split, pos, D))
    for pos, s in enumerate(ctx.get('all_samples') or []):
        if id(s) not in seen:
            rows.append(sample_row(s, 'none', pos, D))
    write_csv(os.path.join(S3, 'samples_split.csv'), rows)
    say(f'written: {S3}/samples_split.csv ({len(rows):,} images)')
    if not exact:
        raise SystemExit('the test images differ from the stored ones (see CHECK.md); the other parts still run')
    return f'same test images as the stored results; split of {len(rows):,} images written'


# --------------------------------------------------------------------------------------------------------- aop
def aop_deg(ps1, ps2, fh):
    """angle of progression in degrees as metrics._aop3 of the earlier code: at PS2, between PS2->PS1 and PS2->FH"""
    import numpy as np
    v1 = np.asarray(ps1, float) - np.asarray(ps2, float)
    v2 = np.asarray(fh, float) - np.asarray(ps2, float)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    return math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))


def lmk_rows(torch, m, kw, samples, label, set_name, stored):
    """landmarks, landmark error and AoP for every image with landmarks, as scripts/evaluate.py computes them"""
    import numpy as np
    from torch.utils.data import DataLoader
    from descentnet.data import DNDataset
    from descentnet.losses import soft_argmax
    loader = DataLoader(DNDataset(samples, augment=False), batch_size=8, shuffle=False, num_workers=0)
    rows, i = [], 0
    with torch.no_grad():
        for batch in loader:
            o1 = m(batch['image'], batch['domain'], batch['pixel_size'], **kw)
            hm = o1['heatmaps_tp']
            pred = (soft_argmax(hm) * (256.0 / hm.shape[-1])).cpu().numpy()
            for b in range(batch['image'].shape[0]):
                s = samples[i]
                sid = sample_id(s, i)
                i += 1
                if not bool(batch['has_lmk_tp'][b]):
                    continue
                gt = batch['lmk_tp'][b].cpu().numpy()
                gv = batch['lmk_tp_valid'][b].cpu().numpy().astype(bool)
                px = float(batch['pixel_size'][b].item())
                errs_px = [float(np.linalg.norm(pred[b, k] - gt[k])) for k in range(gt.shape[0]) if gv[k]]
                r = {'model': label, 'set': set_name, 'id': sid, 'dataset': s.get('dataset', '?'), 'pixel_size_mm': px,
                     'n_landmarks': len(errs_px), 'mre_px': float(np.mean(errs_px)) if errs_px else '',
                     'mre_mm': float(np.mean(errs_px)) * px if errs_px else ''}
                st = stored.get((label, sid))
                r['mre_mm_stored'] = st.get('mre_mm', '') if st else ''
                if gv[0] and gv[1] and gv[3]:
                    ag, ap = aop_deg(gt[0], gt[1], gt[3]), aop_deg(pred[b, 0], pred[b, 1], pred[b, 3])
                    if ag is not None and ap is not None:
                        r.update(aop_true_deg=round(ag, 4), aop_pred_deg=round(ap, 4), aop_error_deg=round(ap - ag, 4))
                for k, key in enumerate(LMK[:gt.shape[0]]):
                    r[f'{key}_valid'] = int(gv[k])
                    r[f'{key}_true_x'], r[f'{key}_true_y'] = round(float(gt[k, 0]), 3), round(float(gt[k, 1]), 3)
                    r[f'{key}_pred_x'], r[f'{key}_pred_y'] = round(float(pred[b, k, 0]), 3), round(float(pred[b, k, 1]), 3)
                rows.append(r)
    return rows


def stored_index(path):
    return {(r['model'], r['id']): r for r in read_csv(path)} if os.path.exists(path) else {}


def aop_summary(rows):
    lines = []
    for st, mod in sorted({(r['set'], r['model']) for r in rows}):
        rr = [r for r in rows if r['set'] == st and r['model'] == mod]
        err = [abs(num(r['aop_error_deg'])) for r in rr if num(r.get('aop_error_deg')) is not None]
        sig = [num(r['aop_error_deg']) for r in rr if num(r.get('aop_error_deg')) is not None]
        dif = [abs(num(r['mre_mm']) - num(r['mre_mm_stored'])) for r in rr
               if num(r.get('mre_mm')) is not None and num(r.get('mre_mm_stored')) is not None]
        same = ('yes' if dif and median_of(dif) < 0.01 and max(dif) < 0.1 else
                ('NO' if dif else 'no stored values'))
        lines.append([st, mod, len(rr), len(err), fmt(mean_of(err)[0], 2), fmt(median_of(err), 2),
                      fmt(mean_of(sig)[0], 2), fmt(mean_of(r.get('mre_px') for r in rr)[0], 2),
                      fmt(mean_of(r.get('mre_mm') for r in rr)[0], 3),
                      fmt(mean_of(r.get('mre_mm_stored') for r in rr)[0], 3),
                      fmt(max(dif) if dif else None, 4), same])
    return md_table(['set', 'model', 'images', 'with AoP', 'AoP error, mean abs (deg)', 'median abs (deg)',
                     'mean signed (deg)', 'landmark error (px)', 'landmark error (mm*)', 'stored (mm*)',
                     'max diff vs stored (mm*)', 'same model as stored?'], lines)


def part_aop(state, args):
    ctx = get_ctx(state)
    torch = state['torch']
    import evaluate as E
    st_split = stored_index(os.path.join(RES, 'runs', 'eval', 'per_image.csv'))
    st_iugc = stored_index(os.path.join(RES, 'runs', 'eval_iugc_test', 'per_image.csv'))
    lmk_ids = {sid for (lab, sid), r in st_split.items() if lab == 'main' and r.get('has_lmk') == '1'}
    split_samples = [s for i, s in enumerate(ctx['te']) if sample_id(s, i) in lmk_ids]
    if 'iugc_testing' not in state:
        import evaluate_iugc_test as EI
        state['iugc_testing'] = EI.iugc_testing_samples()
    iugc = state['iugc_testing']
    say(f'{len(split_samples)} in-split test images with landmarks, {len(iugc)} IUGC Testing images')
    path = os.path.join(S3, 'aop_per_image.csv')
    rows = read_csv(path) if os.path.exists(path) else []
    done = {r['model'] for r in rows}
    problems = []
    for k, label in enumerate(WANT, 1):
        if label in done:
            say(f'[{k}/4] {label}: already done')
            continue
        ck = os.path.join(RES, 'runs', 'seed42', label, WANT[label])
        if not os.path.exists(ck):
            say(f'[{k}/4] {label}: checkpoint not in place')
            problems.append(f'{label}: no checkpoint')
            continue
        h = md5_of(ck)
        if h in KNOWN_WRONG:
            say(f'[{k}/4] {label}: the file in place is the wrong one ({KNOWN_WRONG[h]}); run the models part')
            problems.append(f'{label}: wrong checkpoint in place')
            continue
        t = time.time()
        m, tag, key, kw = E.build(label)
        E.load_weights(m, ck, key, torch.device('cpu'))
        m.eval()
        new = lmk_rows(torch, m, kw, split_samples, label, 'in-split test', st_split)
        new += lmk_rows(torch, m, kw, iugc, label, 'IUGC Testing (held out)', st_iugc)
        for r in new:
            r['checkpoint_md5'] = h
        rows += new
        write_csv(path, rows)
        say(f'[{k}/4] {label}: {len(new)} images in {time.time() - t:.0f} s')
        m = None
    table = aop_summary(rows)
    L = ['# AoP and landmark error of the 4 trained models', '',
         f'{dt.datetime.now():%Y-%m-%d %H:%M}. AoP at PS2 between PS2->PS1 and PS2->FH2 (as the earlier code). Error = '
         'AoP from the predicted landmarks minus AoP from the true landmarks of the same image. Landmark error in pixels '
         'of the 256-pixel grid, and in mm* (pixels times the pixel size the earlier code assumes). "Same model as '
         'stored?" compares every image\'s landmark error with the stored result (yes = median difference under 0.01 '
         'mm* and largest under 0.1 mm*).', '', table, '']
    with open(os.path.join(S3, 'AOP.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    state['aop_table'] = table
    say('\n'.join(L))
    if problems:
        raise SystemExit('; '.join(problems))
    return f'{len({r["model"] for r in rows})} models scored'


# ------------------------------------------------------------------------------------------------------- masks
def read_mask(path, np, Image, sitk):
    if path.lower().endswith(('.mha', '.mhd', '.nii', '.nii.gz', '.nrrd')):
        if sitk is None:
            raise RuntimeError('SimpleITK is not installed')
        return sitk.GetArrayFromImage(sitk.ReadImage(path))
    with Image.open(path) as im:
        im.load()
        return np.asarray(im)


def value_counts(arr, np):
    a = np.squeeze(arr)
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        flat = a[..., :3].reshape(-1, 3)
        vals, cnt = np.unique(flat, axis=0, return_counts=True)
        txt = ' '.join(f'{int(v[0])}/{int(v[1])}/{int(v[2])}:{int(c)}' for v, c in zip(vals, cnt))
        fg = float((flat.max(axis=1) > 0).mean())
    else:
        vals, cnt = np.unique(a, return_counts=True)
        txt = ' '.join(f'{v:g}:{int(c)}' for v, c in zip(vals.tolist(), cnt.tolist()))
        fg = float((a > 0).mean())
    return txt, fg, 'x'.join(str(x) for x in a.shape), str(a.dtype)


def counterpart(path):
    p = str(path).replace('\\', '/')
    for a, b in (('/enhance_mask/', '/mask/'), ('/mask/', '/mask_enhance/')):
        if a in p:
            q = p.replace(a, b)
            if os.path.exists(q):
                return q, b.strip('/')
    return None, ''


def masks_summary(rows):
    groups = {}
    for r in rows:
        if r.get('error') or not r.get('values'):
            continue
        g = groups.setdefault((r['dataset'], r['which']), {'n': 0, 'vals': {}})
        g['n'] += 1
        pairs = [x.rsplit(':', 1) for x in r['values'].split()]
        fg_total = sum(int(c) for v, c in pairs if v not in ('0', '0/0/0'))
        for v, c in pairs:
            if v in ('0', '0/0/0'):
                continue
            g['vals'].setdefault(v, []).append(int(c) / fg_total if fg_total else 0.0)
    lines = []
    for (ds, which), g in sorted(groups.items()):
        for v, shares in sorted(g['vals'].items(), key=lambda kv: -len(kv[1]))[:8]:
            shares.sort()
            lines.append([ds, which, g['n'], v, len(shares), f'{shares[len(shares) // 2]:.3f}'])
    return md_table(['dataset', 'mask folder', 'masks read', 'non-zero value', 'masks with it',
                     'median share of the non-zero pixels'], lines)


def part_masks(state, args):
    out = os.path.join(S3, 'mask_values.csv')
    if os.path.exists(out):
        state['masks_table'] = masks_summary(read_csv(out))
        return 'already done'
    ctx = get_ctx(state)
    import numpy as np
    from PIL import Image
    try:
        import SimpleITK as sitk
    except ImportError:
        sitk = None
    todo = [(split, pos, s) for key, split in (('tr', 'train'), ('va', 'val'), ('te', 'test'))
            for pos, s in enumerate(ctx.get(key) or [])
            if (s.get('task') or {}).get('has_segmentation') and s.get('segmentation_path')]
    say(f'masks to read: {len(todo):,}')
    rows, t0, errors = [], time.time(), 0
    for k, (split, pos, s) in enumerate(todo, 1):
        p = s['segmentation_path']
        base = {'split': split, 'id': sample_id(s, pos), 'dataset': s.get('dataset', '')}
        other, other_name = counterpart(p)
        for which, path in (('used', p), (other_name, other)):
            if not path:
                continue
            r = dict(base, which=which, mask=rel_work(path))
            try:
                txt, fg, shape, dtype = value_counts(read_mask(path, np, Image, sitk), np)
                r.update(shape=shape, dtype=dtype, fg_fraction=round(fg, 6), values=txt)
            except Exception as e:
                errors += 1
                r['error'] = f'{type(e).__name__}: {e}'
            rows.append(r)
        if k % 2000 == 0 or k == len(todo):
            say(f'   {k:,} of {len(todo):,} masks ({time.time() - t0:.0f} s)')
    write_csv(out, rows)
    state['masks_table'] = masks_summary(rows)
    say(state['masks_table'])
    return f'{len(todo):,} masks read ({errors} unreadable)'


# ---------------------------------------------------------------------------------------------------------- bn
def bn_layers(sd, torch):
    total = start = 0
    for k, v in sd.items():
        if not k.endswith('running_mean') or not torch.is_tensor(v):
            continue
        var = sd.get(k[:-len('running_mean')] + 'running_var')
        if var is None:
            continue
        total += 1
        start += int(not bool(v.any()) and bool((var == 1).all()))
    return total, start


def part_bn(state, args):
    models = []
    stale = os.path.join(RES, 'runs_stale_batchnorm')          # <name>/ or seed42/<name>/
    for d in sorted(glob.glob(os.path.join(stale, '*')) + glob.glob(os.path.join(stale, 'seed42', '*')), key=os.path.basename):
        files = sorted(glob.glob(os.path.join(d, '*_best.pth')))
        if files:
            models.append((os.path.basename(d), files[0]))
    if not models:
        raise SystemExit('no checkpoints in runs_stale_batchnorm')
    ctx = get_ctx(state)
    torch = state['torch']
    import evaluate as E
    from torch.utils.data import DataLoader
    from descentnet.data import DNDataset
    from descentnet.metrics import seg_metrics_full
    from descentnet.losses import soft_argmax
    chosen = pick_subset(ctx['te'], 24)
    samples = [s for _, s in chosen]
    ids = [sample_id(s, i) for i, s in chosen]
    loader = DataLoader(DNDataset(samples, augment=False), batch_size=1, shuffle=False, num_workers=0)
    path = os.path.join(S3, 'bn_same_weights_per_image.csv')
    mpath = os.path.join(S3, 'bn_same_weights_checkpoints.json')
    rows = read_csv(path) if os.path.exists(path) else []
    meta = json.load(open(mpath)) if os.path.exists(mpath) else {}
    done = {(r['model'], r['copy']) for r in rows}
    say(f'{len(models)} checkpoints, {len(samples)} test images, both copies of each')
    for k, (name, ck_path) in enumerate(models, 1):
        if all((name, c) in done for c in ('ema', 'model')):
            say(f'[{k}/{len(models)}] {name}: already done')
            continue
        try:
            ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        except Exception as e:
            meta[f'{name}|load'] = {'error': f'{type(e).__name__}: {e}'}
            say(f'[{k}/{len(models)}] {name}: could not load: {type(e).__name__}: {e}')
            continue
        meta.pop(f'{name}|load', None)
        for copy in ('ema', 'model'):
            if (name, copy) in done:
                continue
            sd = ck.get(copy) if isinstance(ck, dict) else None
            if not isinstance(sd, dict):
                meta[f'{name}|{copy}'] = {'error': 'copy not in the checkpoint'}
                continue
            t = time.time()
            try:
                m, tag, key, kw = E.build(name)
                res = m.load_state_dict(sd, strict=False)
                out, _ = E.evaluate_model(m, loader, samples, torch.device('cpu'), True, kw, seg_metrics_full,
                                          soft_argmax, do_seg=not name.startswith('lmk_'),
                                          do_lmk=not name.startswith('seg_'))
            except Exception as e:
                meta[f'{name}|{copy}'] = {'error': f'{type(e).__name__}: {str(e)[:200]}'}
                say(f'[{k}/{len(models)}] {name} {copy}: FAILED {type(e).__name__}: {str(e)[:200]}')
                continue
            tot, start = bn_layers(sd, torch)
            meta[f'{name}|{copy}'] = {'epoch': ck.get('epoch'), 'best_val': ck.get('best_val'), 'bn_layers': tot,
                                      'bn_at_start': start, 'missing': len(res.missing_keys),
                                      'unexpected': len(res.unexpected_keys), 'seconds': round(time.time() - t)}
            for r, sid in zip(out, ids):
                rows.append({'model': name, 'copy': copy, 'id': sid, 'dataset': r.get('dataset', ''),
                             'has_seg': r.get('has_seg', ''), 'has_lmk': r.get('has_lmk', ''),
                             'dice': r.get('dice', ''), 'hd95_px': r.get('hd95_px', ''), 'mre_mm': r.get('mre_mm', '')})
            write_csv(path, rows)
            with open(mpath, 'w') as fh:
                json.dump(meta, fh, indent=1, default=str)
            d, nd = mean_of(r.get('dice', '') for r in out)
            e, ne = mean_of(r.get('mre_mm', '') for r in out)
            say(f'[{k}/{len(models)}] {name} {copy}: Dice {fmt(d)} ({nd} images), MRE {fmt(e, 2)} mm* ({ne} images), '
                f'BN at start {start} of {tot}, epoch {ck.get("epoch")} ({time.time() - t:.0f} s)')
            m = None
        ck = None
    with open(mpath, 'w') as fh:
        json.dump(meta, fh, indent=1, default=str)
    stored = {}
    pi = os.path.join(RES, 'runs', 'eval', 'per_image.csv')
    if os.path.exists(pi):
        idset = set(ids)
        for r in read_csv(pi):
            if r.get('id') in idset and r.get('seed', '42') in ('42', ''):
                stored.setdefault(r['model'], []).append(r)
    lines = []
    for name, _ in models:
        mj = os.path.join(RES, 'runs_stale_batchnorm', name, 'metrics.json')
        if not os.path.exists(mj):
            mj = os.path.join(RES, 'runs_stale_batchnorm', 'seed42', name, 'metrics.json')
        old = json.load(open(mj)) if os.path.exists(mj) else {}
        cells = [name, (meta.get(f'{name}|ema') or {}).get('epoch', '')]
        for c in ('ema', 'model'):
            mm = meta.get(f'{name}|{c}') or {}
            cells.append(f'{mm.get("bn_at_start", "")} of {mm.get("bn_layers", "")}' if 'bn_layers' in mm else
                         mm.get('error', ''))
        rr = {c: [r for r in rows if r['model'] == name and r['copy'] == c] for c in ('ema', 'model')}
        for col in ('dice', 'mre_mm'):
            d = 4 if col == 'dice' else 2
            cells.append(fmt(num(old.get(col + '_mean')), d))
            cells += [fmt(mean_of(r.get(col, '') for r in rr[c])[0], d) for c in ('ema', 'model')]
            cells.append(fmt(mean_of(r.get(col, '') for r in stored.get(name, []))[0], d))
        lines.append(cells)
    head = ['model', 'epoch saved', 'BN at start, EMA copy', 'BN at start, raw copy',
            'Dice stored (bug, whole test)', 'Dice EMA copy', 'Dice raw copy', 'Dice retrained after fix',
            'MRE stored (bug, whole test)', 'MRE EMA copy', 'MRE raw copy', 'MRE retrained after fix']
    table = md_table(head, lines)
    with open(os.path.join(S3, 'BN_SAME_WEIGHTS.md'), 'w') as fh:
        fh.write('# EMA BatchNorm bug: two copies of the same training run\n\n'
                 f'Both copies of each runs_stale_batchnorm checkpoint scored with the earlier evaluate.py (flip TTA for masks) on '
                 f'the same {len(samples)} test images. "Retrained after fix" = stored result of the retrained baseline '
                 'on the same images. MRE in mm* as the earlier code reports it.\n\n' + table + '\n')
    state['bn_table'] = table
    say(table)
    failed = [k for k, v in meta.items() if isinstance(v, dict) and v.get('error')]
    if failed:
        raise SystemExit(f'{len(failed)} copies could not be scored: {failed[:4]}')
    return f'{len(models)} checkpoints, both copies on {len(samples)} test images'


# ------------------------------------------------------------------------------------------------- report, pack
def finish(state, t_all):
    st = state['status']
    L = ['# DescentNet step 3', '',
         f'{dt.datetime.now():%Y-%m-%d %H:%M}, step3.py {VERSION}, Python {platform.python_version()}, '
         f'{platform.machine()}', '',
         md_table(['part', 'result', 'minutes', 'note'], [[p, v[0], f'{v[1] / 60:.1f}', v[2]] for p, v in st.items()]),
         '']
    for key, title in (('ckpt_table', 'Checkpoints in place'), ('aop_table', 'AoP and landmark error'),
                       ('masks_table', 'Mask values'), ('bn_table', 'BatchNorm bug, same weights')):
        if state.get(key):
            L += [f'## {title}', '', state[key], '']
    if os.path.exists(os.path.join(OUT, 'CHECK.md')):
        L += ['## Check', ''] + [x.rstrip('\n') for x in open(os.path.join(OUT, 'CHECK.md'))][2:]
    with open(os.path.join(S3, 'STEP3_REPORT.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    say('\n'.join(L))
    say(f'total time {(time.time() - t_all) / 60:.0f} min')
    items = []
    for dp, dns, fns in os.walk(S3):
        for f in sorted(fns):
            if not f.endswith(('.part', '.tmp')):
                full = os.path.join(dp, f)
                items.append((full, os.path.join('step3', os.path.relpath(full, S3))))
    for f in ('CHECK.md', 'test_ids_mac.csv'):
        if os.path.exists(os.path.join(OUT, f)):
            items.append((os.path.join(OUT, f), f))
    os.makedirs(os.path.dirname(PACK), exist_ok=True)
    tmp = PACK + '.tmp'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for full, arc in items:
            z.write(full, arc)
    os.replace(tmp, PACK)
    say(f'\nPACKED: {PACK} ({os.path.getsize(PACK) / 1e6:.1f} MB).')
    failed = [p for p, v in st.items() if v[0] != 'done']
    say('ALL PARTS DONE' if not failed else f'NOT DONE: {", ".join(failed)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--only', default='')
    ap.add_argument('--skip', default='')
    ap.add_argument('--from', dest='src', default=None)
    a = ap.parse_args()
    only = [p for p in a.only.split(',') if p]
    skip = [p for p in a.skip.split(',') if p]
    bad = [p for p in only + skip if p not in PARTS]
    if bad:
        ap.error(f'unknown part(s): {", ".join(bad)}; parts are {", ".join(PARTS)}')
    parts = [p for p in PARTS if (not only or p in only) and p not in skip]
    os.makedirs(S3, exist_ok=True)
    log = open(os.path.join(S3, 'step3.log'), 'a', encoding='utf-8')
    sys.stdout, sys.stderr = Tee(sys.__stdout__, log), Tee(sys.__stderr__, log)
    say(f'\n===== step3.py {VERSION}, started {dt.datetime.now():%Y-%m-%d %H:%M} =====')
    say(f'Python {platform.python_version()} at {sys.executable}')
    state, t_all = {'status': {}}, time.time()
    for part in parts:
        say(f'\n===== {part} =====')
        t = time.time()
        try:
            note = {'models': part_models, 'check': part_check, 'aop': part_aop, 'masks': part_masks,
                    'bn': part_bn}[part](state, a) or ''
            result = 'done'
        except SystemExit as e:
            result, note = 'FAILED', str(e)
        except Exception as e:
            result, note = 'FAILED', f'{type(e).__name__}: {e}'
            traceback.print_exc()
        state['status'][part] = (result, time.time() - t, note)
        say(f'----- {part}: {result} ({(time.time() - t) / 60:.1f} min) {note}')
    finish(state, t_all)
    sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    log.close()
    if any(v[0] != 'done' for v in state['status'].values()):
        sys.exit(1)


if __name__ == '__main__':
    main()
