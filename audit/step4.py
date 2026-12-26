#!/usr/bin/env python3
"""
step4.py: twins, scores without the dataset label, structure coverage and the models of other splits. CPU only, no
training, about 2 to 2.5 hours. Every part saves as it goes; after any stop, run the same line again and finished work is
skipped.

    python audit/step4.py

Parts (most important first):
  twins     for every test image (857 in-split + 501 IUGC Testing): its closest image in the TRAINING split over all
            four datasets, same thumbnails as the overlap check. Exact numbers replace the lower bounds. (~5 min)
  blind     DescentNet without being told the dataset: routing gates averaged (the code path the model has for an
            image without a dataset label) on the 501 IUGC Testing images and on 263 segmentation test images;
            and on PSFHS with the same spacing (0.5) as every other dataset, with and without the label. (~45 min)
  coverage  DescentNet and its plain-CNN version A4 on all 763 segmentation test images: how much of the symphysis and
            how much of the head each predicted mask covers, plus HD95 measured on the mask outlines (the fixed
            HD95), per image. (~50 min)
  seeds     the 2 DescentNet models of runs_other_splits/seed1 and seed2, trained on other splits and on the landmark
            files as shipped: AoP on the same 501 IUGC Testing images. (~30 min)
  pack      $DESCENTNET_WORK/out/step4.zip

options:  --only PART[,PART]   --skip PART[,PART]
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
import math  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
import zipfile  # noqa: E402

VERSION = '2026-12-02'
HOME = os.path.expanduser('~')
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root: src/, configs/, runs/, cache/
WORK = os.environ.get('DESCENTNET_WORK', os.path.join(HOME, 'descentnet_work'))  # data/ and out/
KIT = os.path.join(REPO, 'audit')  # dataset_overlap_audit.py, cpu_mamba/
RES = REPO  # the code and, after training, runs/ (checkpoints and stored results)
DATA = os.path.join(WORK, 'data')
OUT = os.path.join(WORK, 'out')
S4 = os.path.join(OUT, 'step4')
PACK = os.path.join(WORK, 'out', 'step4.zip')

PARTS = ('twins', 'blind', 'coverage', 'seeds')
DATA_KEYS = {'PSFHS': ('psfhs',), 'JNU': ('jnu',), 'IUGC': ('iugc',), 'MFVIDEO': ('mf_video', 'mfvideo', 'mf-video')}
LMK = ('PS1', 'PS2', 'FH1', 'FH2')
# md5 of the released weights. Weights trained again with this code differ, and are scored with a note
TRAINED_MD5 = {'main': '338e35b8e2bc2ca6e1455a82e5ec29f5', 'abl_A4': '7ce891fc361fb3d2c001e22fedace388'}
CKPT = {'main': os.path.join(RES, 'runs', 'seed42', 'main', 'main_best.pth'),
        'abl_A4': os.path.join(RES, 'runs', 'seed42', 'abl_A4', 'abl_A4_best.pth')}
PS_VALUES, FH_VALUES = (7, 76, 127), (8, 150, 255)   # symphysis / head grey values after the code's mask loading


# ------------------------------------------------------------------------------------------- common (step 3)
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


# ------------------------------------------------------------------------------------- landmarks, AoP (step 3)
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


# ---------------------------------------------------------------------------------------------- shared helpers
def get_iugc(state):
    """the 501 IUGC Testing images with their landmarks, loaded as scripts/evaluate_iugc_test.py loads them"""
    if 'iugc' not in state:
        get_ctx(state)
        import evaluate_iugc_test as EI
        state['iugc'] = EI.iugc_testing_samples()
    return state['iugc']


def load_checked(state, name, path, want_md5=None):
    """the model with the weights scripts/evaluate.py uses; with a note if it is not the released file"""
    torch = state['torch']
    import evaluate as E
    if not os.path.exists(path):
        raise SystemExit(f'{name}: no checkpoint at {rel_work(path)} (run step3.py --only models first)')
    h = md5_of(path)
    if want_md5 and h != want_md5:
        say(f'   note: {name} is not the released checkpoint (md5 {h}), so its scores will differ from the stored ones')
    m, tag, key, kw = E.build(name)
    E.load_weights(m, path, key, torch.device('cpu'))
    m.eval()
    return m, kw, h


def wilcoxon_p(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 6 or all(abs(x - y) < 1e-12 for x, y in pairs):
        return None
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon([x for x, _ in pairs], [y for _, y in pairs]).pvalue)
    except Exception:
        return None


def fmt_p(p):
    return '' if p is None else (f'{p:.2g}' if p >= 0.001 else '<0.001')


def has_labels(s):
    task = s.get('task') or {}
    return bool(task.get('has_segmentation') or task.get('has_landmarks'))


def make_wrapper(torch, inner, drop_label, spacing):
    """DescentNet as scripts/evaluate.py calls it, but without the dataset label and/or with one spacing for every image"""
    class Wrapped(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = inner

        def forward(self, img, dom, ps, **kw):
            if spacing is not None:
                ps = torch.full_like(ps, float(spacing))
            return self.inner(img, None if drop_label else dom, ps, **kw)
    return Wrapped()


# ------------------------------------------------------------------------------------------------------- twins
def closest(np, Q, self_pos, TR):
    """for every row of Q: best correlation and its row in TR (never the image itself), and how many rows of TR
    reach 0.95 and 0.99"""
    best = np.full(len(Q), -1.0, np.float32)
    arg = np.full(len(Q), -1, np.int64)
    n95 = np.zeros(len(Q), np.int64)
    n99 = np.zeros(len(Q), np.int64)
    for k in range(0, len(Q), 256):
        s = Q[k:k + 256] @ TR.T
        for r in range(s.shape[0]):
            j = self_pos[k + r]
            if j is not None:
                s[r, j] = -2.0
        j = s.argmax(1)
        b = s[np.arange(len(j)), j]
        best[k:k + 256], arg[k:k + 256] = b, j
        n95[k:k + 256], n99[k:k + 256] = (s >= 0.95).sum(1), (s >= 0.99).sum(1)
    return best, arg, n95, n99


def part_twins(state, args):
    out = os.path.join(S4, 'twins_exact.csv')
    if not os.path.exists(out):
        ctx = get_ctx(state)
        iugc = get_iugc(state)
        import numpy as np
        if KIT not in sys.path:
            sys.path.insert(0, KIT)
        import dataset_overlap_audit as OA                 # the same thumbnails as the overlap check
        train, test = list(ctx['tr']), list(ctx['te'])
        paths = []
        seen = set()
        for s in train + test + list(iugc):
            p = s.get('image_path')
            if p and p not in seen:
                seen.add(p)
                paths.append(p)
        say(f'thumbnails of {len(paths):,} images (training split, test split, IUGC Testing)')
        th, t0, bad = {}, time.time(), 0
        for k, p in enumerate(paths, 1):
            try:
                th[p] = OA.thumb(OA.read_gray(('file', p)))
            except Exception:
                th[p] = None
            bad += th[p] is None
            if k % 2000 == 0 or k == len(paths):
                say(f'   {k:,} of {len(paths):,} ({time.time() - t0:.0f} s)')
        if bad:
            say(f'   {bad} images could not be read and are left out')
        pools = {}
        for pool_name, keep in (('any', lambda s: True), ('labelled', has_labels)):
            tr = [s for s in train if th.get(s.get('image_path')) is not None and keep(s)]
            pools[pool_name] = (tr, np.stack([th[s['image_path']] for s in tr]),
                                {s['image_path']: j for j, s in enumerate(tr)})
            say(f'   training images in the "{pool_name}" pool: {len(tr):,}')
        in_train = set(pools['any'][2])
        rows = []
        for set_name, samples in (('in-split test', test), ('IUGC Testing (held out)', list(iugc))):
            q = [(i, s) for i, s in enumerate(samples) if th.get(s.get('image_path')) is not None]
            Q = np.stack([th[s['image_path']] for _, s in q])
            res = {}
            for pool_name, (tr, TR, pos) in pools.items():
                res[pool_name] = (tr,) + closest(np, Q, [pos.get(s['image_path']) for _, s in q], TR)
            for n, (i, s) in enumerate(q):
                task = s.get('task') or {}
                r = {'set': set_name, 'id': sample_id(s, i), 'dataset': s.get('dataset', ''),
                     'image': rel_work(s.get('image_path')), 'has_seg': int(bool(task.get('has_segmentation'))),
                     'has_lmk': int(bool(task.get('has_landmarks'))),
                     'self_in_training': int(s['image_path'] in in_train)}
                for pool_name, (tr, best, arg, n95, n99) in res.items():
                    t = tr[int(arg[n])] if arg[n] >= 0 else {}
                    pre = '' if pool_name == 'any' else 'labelled_'
                    r[pre + 'best_corr'] = round(float(best[n]), 4)
                    r[pre + 'train_image'] = rel_work(t.get('image_path'))
                    r[pre + 'train_dataset'] = t.get('dataset', '')
                    r[pre + 'n_train_095'] = int(n95[n])
                    r[pre + 'n_train_099'] = int(n99[n])
                rows.append(r)
        write_csv(out, rows)
    rows = read_csv(out)
    lines = []
    for set_name in ('in-split test', 'IUGC Testing (held out)'):
        rr = [r for r in rows if r['set'] == set_name]
        for ds in sorted({r['dataset'] for r in rr}) + ['all']:
            g = [r for r in rr if ds == 'all' or r['dataset'] == ds]
            if not g:
                continue
            c95 = sum(float(r['best_corr']) >= 0.95 for r in g)
            t99 = [r for r in g if float(r['best_corr']) >= 0.99]
            l99 = sum(float(r['labelled_best_corr']) >= 0.99 for r in g)
            pc = lambda c: f'{c} ({100 * c / len(g):.1f}%)'  # noqa: E731
            lines.append([set_name, ds, len(g), pc(c95), pc(len(t99)), pc(l99),
                          sum(r['train_dataset'] == r['dataset'] for r in t99),
                          sum(r['train_dataset'] != r['dataset'] for r in t99),
                          sum(int(r['self_in_training']) for r in g)])
    table = md_table(['set', 'dataset', 'images', 'closest training image 0.95 or more', 'twin (0.99 or more)',
                      'twin that has labels', 'twins from the same dataset', 'twins from another dataset',
                      'the image itself is in training without labels'], lines)
    with open(os.path.join(S4, 'TWINS.md'), 'w') as fh:
        fh.write('# Closest training image of every test image (exact, whole training split)\n\n'
                 'Correlation of 64 x 64 grey thumbnails (1 = the same picture), as in the overlap check. '
                 '"Has labels" = the training twin has a mask or landmarks.\n\n' + table + '\n')
    state['twins_table'] = table
    say(table)
    return f'{len(rows):,} test images matched against the whole training split'


# ------------------------------------------------------------------------------------------------------- blind
def part_blind(state, args):
    ctx = get_ctx(state)
    torch = state['torch']
    iugc = get_iugc(state)
    import evaluate as E
    from torch.utils.data import DataLoader
    from descentnet.data import DNDataset
    from descentnet.metrics import seg_metrics_full
    from descentnet.losses import soft_argmax
    m, kw, h = load_checked(state, 'main', CKPT['main'], TRAINED_MD5['main'])
    te = ctx['te']
    seg = [(i, s) for i, s in enumerate(te) if (s.get('task') or {}).get('has_segmentation')]
    jnu = [x for x in seg if x[1].get('dataset') == 'JNU-IFM'][:96]
    subset = [x for x in seg if x[1].get('dataset') in ('PSFHS', 'MF-Video')] + jnu
    psfhs = [x for x in seg if x[1].get('dataset') == 'PSFHS']
    path = os.path.join(S4, 'blind_per_image.csv')
    rows = read_csv(path) if os.path.exists(path) else []
    done = {r['setting'] for r in rows}
    stored = {r['id']: r for r in read_csv(os.path.join(RES, 'runs', 'eval', 'per_image.csv')) if r['model'] == 'main'}
    plan = [('no label: IUGC Testing landmarks', True, None, None),
            ('no label: segmentation', True, None, subset),
            ('spacing 0.5, label kept: PSFHS', False, 0.5, psfhs),
            ('spacing 0.5, no label: PSFHS', True, 0.5, psfhs)]
    for k, (setting, drop, spacing, chosen) in enumerate(plan, 1):
        if setting in done:
            say(f'[{k}/{len(plan)}] {setting}: already done')
            continue
        t = time.time()
        n = len(iugc) if chosen is None else len(chosen)
        say(f'[{k}/{len(plan)}] {setting}: {n} images (about {n * (1 if chosen is None else 2) * 1.9 / 60:.0f} min)')
        w = make_wrapper(torch, m, drop, spacing)
        new = []
        if chosen is None:
            for r in lmk_rows(torch, w, kw, iugc, 'main', 'IUGC Testing (held out)', {}):
                new.append({'setting': setting, 'id': r['id'], 'dataset': r['dataset'],
                            'aop_error_deg': r.get('aop_error_deg', ''), 'mre_px': r.get('mre_px', ''),
                            'mre_mm': r.get('mre_mm', '')})
        else:
            samples = [s for _, s in chosen]
            ids = [sample_id(s, i) for i, s in chosen]
            loader = DataLoader(DNDataset(samples, augment=False), batch_size=8, shuffle=False, num_workers=0)
            out, _ = E.evaluate_model(w, loader, samples, torch.device('cpu'), True, kw, seg_metrics_full, soft_argmax,
                                      do_seg=True, do_lmk=False)
            for r, sid in zip(out, ids):
                new.append({'setting': setting, 'id': sid, 'dataset': r.get('dataset', ''), 'dice': r.get('dice', ''),
                            'dice_stored': stored.get(sid, {}).get('dice', '')})
        for r in new:
            r['checkpoint_md5'] = h
        rows += new
        write_csv(path, rows)
        say(f'[{k}/{len(plan)}] {setting}: {len(new)} images in {time.time() - t:.0f} s')
    ref = {}
    a3 = os.path.join(OUT, 'step3', 'aop_per_image.csv')
    if os.path.exists(a3):
        for r in read_csv(a3):
            if r['model'] == 'main' and r['set'].startswith('IUGC Testing'):
                ref[r['id']] = r
    lines = []
    for setting, *_ in plan:
        rr = [r for r in rows if r['setting'] == setting]
        if not rr:
            continue
        if setting.startswith('no label: IUGC'):
            for col, lab, absval in (('aop_error_deg', 'AoP error, mean abs (deg)', True),
                                     ('mre_px', 'landmark error (px)', False)):
                def val(x):
                    v = num(x)
                    return abs(v) if (absval and v is not None) else v
                a = [val(r.get(col)) for r in rr]
                b = [val(ref.get(r['id'], {}).get(col)) for r in rr]
                lines.append([setting, 'IUGC Testing', len(rr), lab, fmt(mean_of(b)[0], 3), fmt(mean_of(a)[0], 3),
                              fmt_p(wilcoxon_p(a, b))])
        else:
            for ds in sorted({r['dataset'] for r in rr}):
                g = [r for r in rr if r['dataset'] == ds]
                a, b = [num(r.get('dice')) for r in g], [num(r.get('dice_stored')) for r in g]
                lines.append([setting, ds, len(g), 'Dice', fmt(mean_of(b)[0]), fmt(mean_of(a)[0]),
                              fmt_p(wilcoxon_p(a, b))])
    table = md_table(['setting', 'test set', 'images', 'measure', 'normal (true label, dataset spacing)',
                      'this setting', 'Wilcoxon p'], lines)
    with open(os.path.join(S4, 'BLIND.md'), 'w') as fh:
        fh.write('# DescentNet without the dataset label, and with one spacing for all datasets\n\n'
                 '"No label" = the routing gates are averaged instead of picked by the dataset label (the code path '
                 'the model has for this). "Spacing 0.5" = PSFHS images get the same spacing input as every other '
                 'dataset instead of 1.0. Normal = step 3 (AoP) or the stored results (Dice).\n\n'
                 + table + '\n')
    state['blind_table'] = table
    say(table)
    return f'{len({r["setting"] for r in rows})} of {len(plan)} settings done'


# ---------------------------------------------------------------------------------------------------- coverage
def hd95_outline(pred_b, gt_b):
    """HD95 on mask outlines, exactly as the fixed metrics.py of the GitHub repo (MedPy style)"""
    import numpy as np
    from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
    p_sum, g_sum = int(pred_b.sum()), int(gt_b.sum())
    if p_sum == 0 and g_sum == 0:
        return 0.0
    if p_sum == 0 or g_sum == 0:
        return float(max(pred_b.shape))
    st4 = generate_binary_structure(2, 1)
    sp = pred_b & ~binary_erosion(pred_b, structure=st4, border_value=0)
    sg = gt_b & ~binary_erosion(gt_b, structure=st4, border_value=0)
    d = np.concatenate([distance_transform_edt(~sg)[sp], distance_transform_edt(~sp)[sg]])
    return float(np.percentile(d, 95))


def structure_masks(s):
    """symphysis and head masks on the 256 grid, read exactly as DNDataset reads the merged mask"""
    import numpy as np
    from PIL import Image
    from descentnet import data as D
    path = s.get('segmentation_path') or s.get('mask_path')
    ext = os.path.splitext(str(path))[1].lower()
    if ext in ('.mha', '.mhd', '.nii', '.nii.gz', '.nrrd'):
        arr = D._read_mha_as_array(path)
        img = Image.fromarray((arr * 255).astype(np.uint8), mode='L')
    else:
        img = Image.open(path).convert('L')
    a = np.array(img.resize((256, 256), Image.NEAREST))
    ps, fh = np.isin(a, PS_VALUES), np.isin(a, FH_VALUES)
    unknown = sorted(int(v) for v in np.unique(a[(a > 0) & ~ps & ~fh]))
    return ps, fh, unknown


def part_coverage(state, args):
    ctx = get_ctx(state)
    torch = state['torch']
    from torch.utils.data import DataLoader
    from descentnet.data import DNDataset
    te = ctx['te']
    seg = [(i, s) for i, s in enumerate(te) if (s.get('task') or {}).get('has_segmentation')]
    samples = [s for _, s in seg]
    ids = [sample_id(s, i) for i, s in seg]
    path = os.path.join(S4, 'coverage_per_image.csv')
    rows = read_csv(path) if os.path.exists(path) else []
    done = {r['model'] for r in rows}
    stored = {(r['model'], r['id']): r for r in read_csv(os.path.join(RES, 'runs', 'eval', 'per_image.csv'))
              if r['model'] in ('main', 'abl_A4')}
    for k, name in enumerate(('main', 'abl_A4'), 1):
        if name in done:
            say(f'[{k}/2] {name}: already done')
            continue
        t = time.time()
        m, kw, h = load_checked(state, name, CKPT[name], TRAINED_MD5[name])
        say(f'[{k}/2] {name}: {len(samples)} images' + (' (about 45 min)' if name == 'main' else ''))
        loader = DataLoader(DNDataset(samples, augment=False), batch_size=8, shuffle=False, num_workers=0)
        new, j, nb = [], 0, 0
        with torch.no_grad():
            for batch in loader:
                img, dom, ps = batch['image'], batch['domain'], batch['pixel_size']
                mask = m(img, dom, ps, **kw)['mask']                         # flip TTA as scripts/evaluate.py
                mask = (mask + torch.flip(m(torch.flip(img, dims=[-1]), dom, ps, **kw)['mask'], dims=[-1])) / 2.0
                for b in range(img.shape[0]):
                    s, sid = samples[j], ids[j]
                    j += 1
                    pm = mask[b, 0].cpu().numpy() > 0.5
                    gm = batch['mask'][b, 0].cpu().numpy() > 0.5
                    psm, fhm, unknown = structure_masks(s)
                    psm, fhm = psm & gm, fhm & gm
                    inter, p_sum, g_sum = int((pm & gm).sum()), int(pm.sum()), int(gm.sum())
                    st = stored.get((name, sid), {})
                    new.append({'model': name, 'id': sid, 'dataset': s.get('dataset', ''),
                                'dice': (2 * inter + 1e-5) / (p_sum + g_sum + 1e-5), 'dice_stored': st.get('dice', ''),
                                'hd95_outline_px': hd95_outline(pm, gm), 'hd95_old_px_stored': st.get('hd95_px', ''),
                                'true_pixels': g_sum, 'predicted_pixels': p_sum,
                                'ps_pixels': int(psm.sum()), 'fh_pixels': int(fhm.sum()),
                                'ps_covered': round(float((pm & psm).sum() / psm.sum()), 5) if psm.sum() else '',
                                'fh_covered': round(float((pm & fhm).sum() / fhm.sum()), 5) if fhm.sum() else '',
                                'outside_share': round(float((pm & ~gm).sum() / p_sum), 5) if p_sum else '',
                                'unknown_values': ' '.join(map(str, unknown)), 'checkpoint_md5': h})
                nb += 1
                if nb % 10 == 0:
                    say(f'   {j} of {len(samples)} ({time.time() - t:.0f} s)')
        rows += new
        write_csv(path, rows)
        say(f'[{k}/2] {name}: {len(new)} images in {time.time() - t:.0f} s')
        m = None
    lines = []
    for name in ('main', 'abl_A4'):
        rr = [r for r in rows if r['model'] == name]
        for ds in sorted({r['dataset'] for r in rr}) + ['all']:
            g = [r for r in rr if ds == 'all' or r['dataset'] == ds]
            if not g:
                continue
            dif = [abs(num(r['dice']) - num(r['dice_stored'])) for r in g if num(r['dice_stored']) is not None]
            psc = [num(r['ps_covered']) for r in g if num(r['ps_covered']) is not None]
            lines.append([name, ds, len(g), fmt(mean_of(r['dice'] for r in g)[0]), fmt(max(dif) if dif else None, 5),
                          fmt(mean_of(psc)[0], 3), fmt(median_of(psc), 3), f'{sum(x < 0.5 for x in psc)} of {len(psc)}',
                          fmt(mean_of(r['fh_covered'] for r in g)[0], 3), fmt(mean_of(r['outside_share'] for r in g)[0], 3),
                          fmt(mean_of(r['hd95_outline_px'] for r in g)[0], 2),
                          fmt(mean_of(r['hd95_old_px_stored'] for r in g)[0], 2)])
    pairs = {}
    for r in rows:
        pairs.setdefault(r['id'], {})[r['model']] = r
    both = [v for v in pairs.values() if 'main' in v and 'abl_A4' in v]
    tests = []
    for col in ('dice', 'ps_covered', 'fh_covered', 'hd95_outline_px'):
        ok = [(num(v['main'][col]), num(v['abl_A4'][col])) for v in both]
        ok = [(x, y) for x, y in ok if x is not None and y is not None]
        tests.append([col, len(ok), fmt(mean_of(x for x, _ in ok)[0], 4), fmt(mean_of(y for _, y in ok)[0], 4),
                      fmt_p(wilcoxon_p([x for x, _ in ok], [y for _, y in ok]))])
    table = md_table(['model', 'dataset', 'images', 'Dice (recomputed)', 'largest diff vs stored Dice',
                      'symphysis covered, mean', 'median', 'images with under half the symphysis covered',
                      'head covered, mean', 'share of the predicted mask outside the true mask',
                      'HD95 on outlines (px)', 'HD95 old way, stored (px)'], lines)
    table2 = md_table(['measure', 'paired images', 'DescentNet', 'A4 (CNN only)', 'Wilcoxon p'], tests)
    with open(os.path.join(S4, 'COVERAGE.md'), 'w') as fh:
        fh.write('# What the predicted masks cover\n\nThe true mask is split back into symphysis and head; '
                 '"covered" = share of that structure\'s true pixels inside the predicted mask.\n\n' + table +
                 '\n\n## DescentNet vs A4, same images\n\n' + table2 + '\n')
    state['coverage_table'] = table + '\n\n' + table2
    say(table + '\n\n' + table2)
    unknown = sorted({r['unknown_values'] for r in rows if r.get('unknown_values')})
    if unknown:
        say(f'note: unexpected mask values seen: {unknown[:5]}')
    return f'{len({r["model"] for r in rows})} of 2 models done'


# ------------------------------------------------------------------------------------------------------- seeds
def find_other_splits():
    """DescentNet checkpoints trained on other splits (runs_other_splits/seed*/main), in the repository folder"""
    roots = [RES]
    paths = []
    for root in roots:
        for depth in range(4):
            pat = os.path.join(root, *(['*'] * depth), 'runs_other_splits', 'seed*', 'main', 'main_best.pth')
            for p in sorted(glob.glob(pat)):
                if os.path.realpath(p) not in {os.path.realpath(x) for x in paths}:
                    paths.append(p)
    by_md5 = {}
    for p in paths:
        h = md5_of(p)
        if h != TRAINED_MD5['main']:
            by_md5.setdefault(h, (os.path.basename(os.path.dirname(os.path.dirname(p))), p))
    return sorted((split, p, h) for h, (split, p) in by_md5.items()), roots


def part_seeds(state, args):
    found, roots = find_other_splits()
    if not found:
        raise SystemExit('no runs_other_splits/seed*/main/main_best.pth found in ' + ', '.join(roots))
    get_ctx(state)
    torch = state['torch']
    iugc = get_iugc(state)
    path = os.path.join(S4, 'seeds_aop_per_image.csv')
    rows = read_csv(path) if os.path.exists(path) else []
    done = {r['model'] for r in rows}
    for k, (split, ck, h) in enumerate(found, 1):
        label = f'DescentNet split {split}'
        if label in done:
            say(f'[{k}/{len(found)}] {label}: already done')
            continue
        t = time.time()
        say(f'[{k}/{len(found)}] {label}: {ck} (md5 {h}), {len(iugc)} images (about 15 min)')
        m, kw, _ = load_checked(state, 'main', ck)
        new = lmk_rows(torch, m, kw, iugc, label, 'IUGC Testing (held out)', {})
        for r in new:
            r['checkpoint_md5'] = h
        rows += new
        write_csv(path, rows)
        say(f'[{k}/{len(found)}] {label}: {len(new)} images in {time.time() - t:.0f} s')
        m = None
    allr = list(rows)
    a3 = os.path.join(OUT, 'step3', 'aop_per_image.csv')
    if os.path.exists(a3):
        allr += [dict(r, model='DescentNet split seed42 (the main model)') for r in read_csv(a3)
                 if r['model'] == 'main' and r['set'].startswith('IUGC Testing')]
    ref = {r['id']: r for r in allr if r['model'].startswith('DescentNet split seed42')}
    lines = []
    for label in sorted({r['model'] for r in allr}):
        g = [r for r in allr if r['model'] == label]
        err = [abs(num(r['aop_error_deg'])) for r in g if num(r.get('aop_error_deg')) is not None]
        a = [abs(num(r['aop_error_deg'])) if num(r.get('aop_error_deg')) is not None else None for r in g]
        b = [abs(num(ref.get(r['id'], {}).get('aop_error_deg'))) if num(ref.get(r['id'], {}).get('aop_error_deg'))
             is not None else None for r in g]
        lines.append([label, len(g), fmt(mean_of(err)[0], 2), fmt(median_of(err), 2),
                      fmt(mean_of(r.get('aop_error_deg') for r in g)[0], 2), fmt(mean_of(r.get('mre_px') for r in g)[0], 2),
                      '' if label.startswith('DescentNet split seed42') or not ref else fmt_p(wilcoxon_p(a, b))])
    table = md_table(['model', 'images', 'AoP error, mean abs (deg)', 'median abs (deg)', 'mean signed (deg)',
                      'landmark error (px)', 'Wilcoxon p vs seed42'], lines)
    with open(os.path.join(S4, 'SEEDS.md'), 'w') as fh:
        fh.write('# DescentNet trained on three different splits: AoP on the same 501 IUGC Testing images\n\n' + table + '\n')
    state['seeds_table'] = table
    say(table)
    return f'{len(found)} other-split models scored'


# ------------------------------------------------------------------------------------------------ report, pack
def finish(state, t_all):
    st = state['status']
    L = ['# DescentNet step 4', '',
         f'{dt.datetime.now():%Y-%m-%d %H:%M}, step4.py {VERSION}, Python {platform.python_version()}, '
         f'{platform.machine()}', '',
         md_table(['part', 'result', 'minutes', 'note'], [[p, v[0], f'{v[1] / 60:.1f}', v[2]] for p, v in st.items()]),
         '']
    for key, title in (('twins_table', 'Closest training image of every test image'),
                       ('blind_table', 'DescentNet without the dataset label / with one spacing'),
                       ('coverage_table', 'What the predicted masks cover'),
                       ('seeds_table', 'AoP across three training splits')):
        if state.get(key):
            L += [f'## {title}', '', state[key], '']
    with open(os.path.join(S4, 'STEP4_REPORT.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    say('\n'.join(L))
    say(f'total time {(time.time() - t_all) / 60:.0f} min')
    items = []
    for dp, dns, fns in os.walk(S4):
        for f in sorted(fns):
            if not f.endswith(('.part', '.tmp')):
                full = os.path.join(dp, f)
                items.append((full, os.path.join('step4', os.path.relpath(full, S4))))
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
    a = ap.parse_args()
    only = [p for p in a.only.split(',') if p]
    skip = [p for p in a.skip.split(',') if p]
    bad = [p for p in only + skip if p not in PARTS]
    if bad:
        ap.error(f'unknown part(s): {", ".join(bad)}; parts are {", ".join(PARTS)}')
    parts = [p for p in PARTS if (not only or p in only) and p not in skip]
    os.makedirs(S4, exist_ok=True)
    log = open(os.path.join(S4, 'step4.log'), 'a', encoding='utf-8')
    sys.stdout, sys.stderr = Tee(sys.__stdout__, log), Tee(sys.__stderr__, log)
    say(f'\n===== step4.py {VERSION}, started {dt.datetime.now():%Y-%m-%d %H:%M} =====')
    say(f'Python {platform.python_version()} at {sys.executable}')
    state, t_all = {'status': {}}, time.time()
    for part in parts:
        say(f'\n===== {part} =====')
        t = time.time()
        try:
            note = {'twins': part_twins, 'blind': part_blind, 'coverage': part_coverage,
                    'seeds': part_seeds}[part](state, a) or ''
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
