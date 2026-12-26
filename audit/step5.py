#!/usr/bin/env python3
"""
step5.py: AoP for every landmark model, IUGC image sizes, and test-time probes of DescentNet's parts.
CPU only, no training. Every part saves as it goes; after any stop, run the same line again and finished work is skipped.

    python audit/step5.py

Parts (in this order):
  inventory  finds the trained checkpoint of every landmark model (34 models, the extra seeds of DescentNet and A1, and the
             leave-one-dataset-out runs without IUGC and without MF-Video) in the repository folder
             (and in --from FOLDER). Each file is checked against the stored results on 24 held-out images, so only the
             checkpoints that produced the paper's numbers are used. Files from runs_stale_batchnorm, runs_original_landmark_order,
             runs_other_splits and runs_smoke are never used. Writes CHECKPOINTS.md with what is missing. (~10-20 min)
  size       size of every IUGC 2025 image, and the AoP from the ground-truth points on the 256 grid against the
             AoP in the IUGC files: shows whether resizing to 256 x 256 changes the angle. (~1 min after loading)
  aop        for every checkpoint that passed the check: predicted points, landmark error and AoP error on the 501
             held-out IUGC 2025 images and on the 77 in-split images with landmarks (IUGC 37, MF-Video 40).
             About 17 min per Mamba model, 2 to 5 min per CNN model. Models without a checkpoint are listed and skipped.
  probes     DescentNet with one part switched off at test time (no retraining), on the 501 held-out images and 263
             segmentation images: no dataset label, CDFR gate removed, D-RAS off / gates off / scale-shift off /
             content code off, a pixel size of 0.5 for every image, encoder Mamba off in stages 1-2 or 3-4, decoder
             Mamba off, DPAF attention off. About 21 min per setting, 12 settings with the unchanged network.
             (--probes NAME,NAME runs a subset)
  pack       $DESCENTNET_WORK/out/step5.zip

options:  --only PART[,PART]   --skip PART[,PART]   --from FOLDER   --probes NAME[,NAME]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE]

import argparse  # noqa: E402
import collections  # noqa: E402
import contextlib  # noqa: E402
import csv  # noqa: E402
import datetime as dt  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
import zipfile  # noqa: E402

VERSION = '2026-12-05'
HOME = os.path.expanduser('~')
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root: src/, configs/, runs/, cache/
WORK = os.environ.get('DESCENTNET_WORK', os.path.join(HOME, 'descentnet_work'))  # data/ and out/
KIT = os.path.join(REPO, 'audit')  # dataset_overlap_audit.py, cpu_mamba/
RES = REPO  # the code and, after training, runs/ (checkpoints and stored results)
DATA = os.path.join(WORK, 'data')
OUT = os.path.join(WORK, 'out')
S5 = os.path.join(OUT, 'step5')
PACK = os.path.join(WORK, 'out', 'step5.zip')

PARTS = ('inventory', 'size', 'aop', 'probes')
DATA_KEYS = {'PSFHS': ('psfhs',), 'JNU': ('jnu',), 'IUGC': ('iugc',), 'MFVIDEO': ('mf_video', 'mfvideo', 'mf-video')}
LMK = ('PS1', 'PS2', 'FH1', 'FH2')
NEVER_FROM = {'runs_stale_batchnorm', 'runs_original_landmark_order', 'runs_other_splits', 'runs_smoke',
              'runs_second_softmax', 'retraining', 'zoom_range'}
SKIP_DIRS = {'Library', '.Trash', 'node_modules', '.git', '__MACOSX', 'descentnet-env', 'Applications', 'cache', 'out'}
CHECK_N = 24            # held-out images used to check that a checkpoint is the one behind the stored results
CHECK_TOL_MM = 0.02     # largest allowed median difference in landmark error (mm, as stored) for that check

# every model that predicts landmarks: (label, registry name, seed, checkpoint file name)
ABL_TAGS = ['A1', 'A2', 'A3', 'A3b', 'A4', 'A5', 'A6', 'A7', 'A8', 'A8b', 'B1', 'B2', 'B3', 'B4',
            'C1', 'C2', 'C3', 'C4', 'D1', 'D2', 'D3']
LMK_TAGS = ['unet_hm', 'phdnet', 'hrnet_w32', 'lunet_lmk', 'simcc', 'vitpose', 'tokenpose']
JOINT_TAGS = ['dtnet', 'skullengine', 'dann', 'hardshare', 'swinmt']
WANTED = ([('main', 'main', 42, 'main_best.pth')]
          + [(f'abl_{t}', f'abl_{t}', 42, f'abl_{t}_best.pth') for t in ABL_TAGS]
          + [(f'joint_{t}', f'joint_{t}', 42, f'{t}_best.pth') for t in JOINT_TAGS]
          + [(f'lmk_{t}', f'lmk_{t}', 42, f'{t}_best.pth') for t in LMK_TAGS]
          + [('main@1', 'main', 1, 'main_best.pth'), ('main@2', 'main', 2, 'main_best.pth'),
             ('abl_A1@1', 'abl_A1', 1, 'abl_A1_best.pth'), ('abl_A1@2', 'abl_A1', 2, 'abl_A1_best.pth')]
          + [('lodo_IUGC2024', 'lodo_IUGC2024', 42, 'lodo_iugc2024_best.pth'),
             ('lodo_MF-Video', 'lodo_MF-Video', 42, 'lodo_mf_video_best.pth')])
PRIORITY = ['main', 'abl_A4', 'joint_dtnet', 'lmk_phdnet']   # the four analysed in detail go first

PROBES = [
    ('reference', 'DescentNet as tested (true dataset label), single pass'),
    ('no_label', 'no dataset label: CDFR gates averaged'),
    ('cdfr_gate_off', 'CDFR gate removed: bottleneck output = refined features'),
    ('dras_off', 'D-RAS off in all four encoder stages (no spacing input)'),
    ('dras_gates_off', 'D-RAS direction gates fixed at 1 (scale and shift kept)'),
    ('dras_affine_off', 'D-RAS scale and shift off (direction gates kept)'),
    ('dras_content_off', 'D-RAS content part of the code set to zero'),
    ('spacing_05_all', 'spacing 0.5 for every image (PSFHS normally gets 1.0)'),
    ('enc_mamba_off_12', 'encoder Mamba branch off in stages 1 and 2'),
    ('enc_mamba_off_34', 'encoder Mamba branch off in stages 3 and 4'),
    ('dec_mamba_off', 'Mamba residuals off in both decoders and in DPAF'),
    ('dpaf_attention_off', 'DPAF channel and spatial attention off (weights = 1)'),
]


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
        r = os.path.relpath(p, HOME)
    except ValueError:
        return p
    return p if r.startswith('..') else '~/' + r.replace(os.sep, '/')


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


def fmt(x, d=3):
    return '' if x is None else f'{x:.{d}f}'


def fmt_p(p):
    return '' if p is None else (f'{p:.2g}' if p >= 0.001 else '<0.001')


def md5_of(path):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def sample_id(s, i):
    """the id the stored results use (same rule as scripts/evaluate.py)"""
    return str(s.get('id', s.get('image_path', i)))


def wilcoxon_p(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 6 or all(abs(x - y) < 1e-12 for x, y in pairs):
        return None
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon([x for x, _ in pairs], [y for _, y in pairs]).pvalue)
    except Exception:
        return None


def holm(ps):
    idx = [i for i, p in enumerate(ps) if p is not None]
    order = sorted(idx, key=lambda i: ps[i])
    out, run = [None] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(order) - r) * ps[i]))
        out[i] = run
    return out


def boot_ci(values, n_boot=5000, seed=0):
    import numpy as np
    v = np.asarray([x for x in values if x is not None], float)
    if len(v) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def aop_deg(ps1, ps2, fh):
    """angle of progression in degrees as metrics._aop3 of the earlier code: at PS2, between PS2->PS1 and PS2->FH"""
    import numpy as np
    v1 = np.asarray(ps1, float) - np.asarray(ps2, float)
    v2 = np.asarray(fh, float) - np.asarray(ps2, float)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    return math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))))


def hd95_outline(pred_b, gt_b):
    """HD95 between the two mask outlines in pixels (MedPy definition, 4-connected erosion)"""
    import numpy as np
    from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
    if not pred_b.any() or not gt_b.any():
        return None
    st = generate_binary_structure(2, 1)
    sp = pred_b & ~binary_erosion(pred_b, structure=st, border_value=0)
    sg = gt_b & ~binary_erosion(gt_b, structure=st, border_value=0)
    d1 = distance_transform_edt(~sg)[sp]
    d2 = distance_transform_edt(~sp)[sg]
    return float(np.percentile(np.concatenate([d1, d2]), 95))


# ------------------------------------------------------------------------------- earlier code: setup and data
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
        raise SystemExit('not in $DESCENTNET_WORK/data: ' + ', '.join(missing))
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
    torch.set_num_threads(max(1, os.cpu_count() or 1))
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


def get_iugc(state):
    """the 501 IUGC Testing images with their landmarks, loaded as scripts/evaluate_iugc_test.py loads them"""
    if 'iugc' not in state:
        get_ctx(state)
        import evaluate_iugc_test as EI
        state['iugc'] = EI.iugc_testing_samples()
    return state['iugc']


def insplit_lmk(state):
    """in-split test images that carry landmarks (IUGC 37, MF-Video 40), in test-split order"""
    te = get_ctx(state)['te']
    return [s for s in te if (s.get('task') or {}).get('has_landmarks')]


# ---------------------------------------------------------------------------------------------- models
def build_model(state, name):
    """(model, weight key, extra forward kwargs, use the dataset label) as scripts/evaluate.py builds it"""
    import evaluate as E
    if name.startswith('lodo_'):
        from descentnet.models import DescentNet
        # trained without the held-out dataset: its gate was never trained, so the gates are averaged (no label)
        return DescentNet(num_domains=3, use_ras=True, dynamic_ras=True), 'ema', {}, False
    m, tag, key, kw = E.build(name)
    return m, key, kw, True


def load_model(state, name, path):
    torch = state['torch']
    import evaluate as E
    m, key, kw, use_label = build_model(state, name)
    miss, unexp = E.load_weights(m, path, key, torch.device('cpu'))
    m.eval()
    return m, kw, use_label, miss, unexp


def predict_lmk(state, m, kw, use_label, samples, batch=8):
    """predicted points (256 grid) for every sample, one forward pass, as scripts/evaluate.py"""
    torch = state['torch']
    from torch.utils.data import DataLoader
    from descentnet.data import DNDataset
    from descentnet.losses import soft_argmax
    loader = DataLoader(DNDataset(samples, augment=False), batch_size=batch, shuffle=False, num_workers=0)
    out = []
    with torch.no_grad():
        for b in loader:
            o = m(b['image'], b['domain'] if use_label else None, b['pixel_size'], **kw)
            hm = o['heatmaps_tp']
            pred = (soft_argmax(hm) * (256.0 / hm.shape[-1])).cpu().numpy()
            for k in range(b['image'].shape[0]):
                out.append(dict(pred=pred[k], gt=b['lmk_tp'][k].cpu().numpy(),
                                gv=b['lmk_tp_valid'][k].cpu().numpy().astype(bool),
                                has=bool(b['has_lmk_tp'][k]), px=float(b['pixel_size'][k].item())))
    return out


def lmk_row(label, set_name, s, i, p, stored):
    import numpy as np
    sid = sample_id(s, i)
    errs = [float(np.linalg.norm(p['pred'][k] - p['gt'][k])) for k in range(p['gt'].shape[0]) if p['gv'][k]]
    r = {'model': label, 'set': set_name, 'id': sid, 'dataset': s.get('dataset', '?'),
         'n_landmarks': len(errs), 'mre_px': float(np.mean(errs)) if errs else '',
         'mre_mm_as_stored': float(np.mean(errs)) * p['px'] if errs else '',
         'mre_mm_stored': (stored.get((label, sid)) or {}).get('mre_mm', '')}
    if p['gv'][0] and p['gv'][1] and p['gv'][3]:
        ag, ap = aop_deg(p['gt'][0], p['gt'][1], p['gt'][3]), aop_deg(p['pred'][0], p['pred'][1], p['pred'][3])
        if ag is not None and ap is not None:
            r.update(aop_true_deg=round(ag, 4), aop_pred_deg=round(ap, 4), aop_error_deg=round(ap - ag, 4))
    for k, key in enumerate(LMK[:p['gt'].shape[0]]):
        r[f'{key}_valid'] = int(p['gv'][k])
        r[f'{key}_true_x'], r[f'{key}_true_y'] = round(float(p['gt'][k, 0]), 3), round(float(p['gt'][k, 1]), 3)
        r[f'{key}_pred_x'], r[f'{key}_pred_y'] = round(float(p['pred'][k, 0]), 3), round(float(p['pred'][k, 1]), 3)
    return r


def stored_index(path):
    return {(r['model'], r['id']): r for r in read_csv(path)} if os.path.exists(path) else {}


# -------------------------------------------------------------------------------------------- inventory
def seed_of(path, root):
    parts = os.path.relpath(path, root).split(os.sep)
    for p in reversed(parts[:-2]):
        mm = re.fullmatch(r'seed(\d+)', p)
        if mm:
            return int(mm.group(1))
    return None


def find_candidates(roots):
    """every *_best.pth that one of the wanted models could use, outside the folders that are never used"""
    files = {w[3] for w in WANTED}
    folders = {w[1] for w in WANTED}
    hits = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d not in SKIP_DIRS and not d.startswith('.') and d not in NEVER_FROM]
            for f in fns:
                if f in files and os.path.basename(dp) in folders:
                    full = os.path.join(dp, f)
                    if any(part in NEVER_FROM for part in full.split(os.sep)):
                        continue
                    hits.append((os.path.basename(dp), f, full, seed_of(full, root)))
    return hits


def part_inventory(state, args):
    torch = bootstrap(state)
    roots = [os.path.join(RES, 'runs')] + ([args.src] if args.src else [])      # not the runs on other splits or label orders
    say('looking for checkpoints in: ' + ', '.join(rel_work(r) for r in roots))
    hits = find_candidates(roots)
    say(f'  {len(hits)} candidate files')
    stored = stored_index(os.path.join(RES, 'runs', 'eval_iugc_test', 'per_image.csv'))
    iugc = get_iugc(state)
    check = iugc[:CHECK_N]
    path_json = os.path.join(S5, 'checkpoints.json')
    inv = json.load(open(path_json)) if os.path.exists(path_json) else {}
    md5_seen = {}
    for label, name, seed, fname in WANTED:
        if inv.get(label, {}).get('status') == 'matches stored results' and os.path.exists(inv[label]['path']):
            say(f'  {label:16s} already checked: {rel_work(inv[label]["path"])}')
            continue
        cands = [h for h in hits if h[0] == name and h[1] == fname and (h[3] in (seed, None))]
        if not cands:
            inv[label] = {'status': 'missing', 'path': '', 'file': f'runs/seed{seed}/{name}/{fname}'}
            say(f'  {label:16s} MISSING (runs/seed{seed}/{name}/{fname})')
            continue
        best = None
        for _, _, path, s in sorted(cands, key=lambda h: (h[3] is None, h[2])):
            try:
                h = md5_seen.get(path) or md5_of(path)
                md5_seen[path] = h
                m, kw, use_label, miss, unexp = load_model(state, name, path)
            except Exception as e:
                say(f'  {label:16s} cannot load {rel_work(path)}: {type(e).__name__}: {e}')
                continue
            if miss or unexp:
                say(f'  {label:16s} {rel_work(path)}: {miss} missing / {unexp} unexpected weights, not used')
                continue
            if name.startswith('lodo_'):
                best = {'status': 'loads (no stored per-image result to compare)', 'path': path, 'md5': h}
                break
            t = time.time()
            preds = predict_lmk(state, m, kw, use_label, check)
            diffs = []
            for i, (s, p) in enumerate(zip(check, preds)):
                r = lmk_row(label, 'check', s, i, p, stored)
                a, b = num(r['mre_mm_as_stored']), num(r['mre_mm_stored'])
                if a is not None and b is not None:
                    diffs.append(abs(a - b))
            diffs.sort()
            med = diffs[len(diffs) // 2] if diffs else None
            ok = med is not None and med <= CHECK_TOL_MM
            say(f'  {label:16s} {rel_work(path)}: median difference from stored {fmt(med, 4)} mm on {len(diffs)} images '
                f'({time.time() - t:.0f} s) -> {"USED" if ok else "not the stored model"}')
            if ok:
                best = {'status': 'matches stored results', 'path': path, 'md5': h, 'median_diff_mm': med,
                        'seconds_per_image': (time.time() - t) / max(1, len(check))}
                break
        inv[label] = best or {'status': 'no candidate matches the stored results', 'path': '',
                              'file': f'runs/seed{seed}/{name}/{fname}'}
        with open(path_json, 'w') as fh:
            json.dump(inv, fh, indent=1)
    ok = [k for k, v in inv.items() if v.get('path')]
    miss = [k for k, v in inv.items() if not v.get('path')]
    lines = [[k, v['status'], rel_work(v.get('path', '')) or v.get('file', ''), v.get('md5', '')] for k, v in inv.items()]
    table = md_table(['model', 'status', 'file', 'md5'], lines)
    with open(os.path.join(S5, 'CHECKPOINTS.md'), 'w') as fh:
        fh.write('# Checkpoints for step 5\n\n' + table + '\n\n'
                 + ('## Missing\n\nPut these files in the repository folder, '
                    'keeping the `runs/seedNN/<model>/<file>` folders, then run `--only inventory,aop` again:\n\n'
                    + '\n'.join(f'- `{inv[k].get("file", k)}`' for k in miss) + '\n' if miss else ''))
    state['inv'] = inv
    state['inventory_table'] = table
    return f'{len(ok)} of {len(WANTED)} usable; {len(miss)} missing'


# ---------------------------------------------------------------------------------------------------- size
def part_size(state, args):
    import numpy as np
    iugc = get_iugc(state)
    from descentnet.data import iugc_release_aop
    rows, given = [], {}                      # given: folder -> the AoP values that the release states for its images
    for i, s in enumerate(iugc):
        meta = s.get('metadata') or {}
        h, w = (meta.get('original_shape') or (None, None))[:2]
        lm = s.get('landmarks') or {}
        a256 = None
        if lm.get('PS1') is not None and lm.get('PS2') is not None and lm.get('FH2') is not None:
            a256 = aop_deg(lm['PS1'], lm['PS2'], lm['FH2'])
        official = num((s.get('biometry') or {}).get('AoP'))
        if official is None and s.get('image_path'):
            folder, name = os.path.split(str(s['image_path']))
            if folder not in given:
                given[folder] = iugc_release_aop(folder)
            official = given[folder].get(os.path.splitext(name)[0])
        rows.append({'id': sample_id(s, i), 'height': h, 'width': w, 'square': int(h == w) if h and w else '',
                     'aop_from_points_256': fmt(a256, 4), 'aop_in_file': fmt(official, 4),
                     'difference_deg': fmt(round(a256 - official, 4) + 0.0, 4) if (a256 is not None and official is not None) else ''})
    write_csv(os.path.join(S5, 'iugc_test_sizes.csv'), rows)
    shapes = collections.Counter(f'{r["width"]} x {r["height"]}' for r in rows)
    diffs = [abs(num(r['difference_deg'])) for r in rows if num(r['difference_deg']) is not None]
    lines = [[k, v] for k, v in shapes.most_common()]
    note = (f'AoP from the ground-truth points on the 256 grid vs the AoP in the IUGC file: '
            f'{len(diffs)} images, mean absolute difference {fmt(float(np.mean(diffs)) if diffs else None)} deg, '
            f'largest {fmt(max(diffs) if diffs else None)} deg.')
    table = md_table(['width x height', 'images'], lines) + '\n\n' + note
    with open(os.path.join(S5, 'SIZES.md'), 'w') as fh:
        fh.write('# IUGC 2025 test images: size and AoP check\n\n' + table + '\n')
    state['size_table'] = table
    say(table)
    return f'{len(rows)} images; {len(shapes)} size(s)'


# ------------------------------------------------------------------------------------------------------ aop
def part_aop(state, args):
    inv = state.get('inv')
    path_json = os.path.join(S5, 'checkpoints.json')
    if inv is None:
        if not os.path.exists(path_json):
            raise SystemExit('run the inventory part first')
        inv = json.load(open(path_json))
    bootstrap(state)
    iugc = get_iugc(state)
    ins = insplit_lmk(state)
    stored = {**stored_index(os.path.join(RES, 'runs', 'eval_iugc_test', 'per_image.csv'))}
    stored_in = stored_index(os.path.join(RES, 'runs', 'eval', 'per_image.csv'))
    adir = os.path.join(S5, 'aop')
    os.makedirs(adir, exist_ok=True)
    todo = sorted([w for w in WANTED if inv.get(w[0], {}).get('path')],
                  key=lambda w: (w[0] not in PRIORITY, PRIORITY.index(w[0]) if w[0] in PRIORITY else 0))
    skipped = [w[0] for w in WANTED if not inv.get(w[0], {}).get('path')]
    if skipped:
        say(f'no usable checkpoint (skipped): {", ".join(skipped)}')
    for k, (label, name, seed, fname) in enumerate(todo, 1):
        out = os.path.join(adir, f'{label.replace("@", "_seed")}.csv')
        if os.path.exists(out):
            say(f'[{k}/{len(todo)}] {label}: already done')
            continue
        t = time.time()
        sp = inv[label].get('seconds_per_image') or 1.7
        say(f'[{k}/{len(todo)}] {label}: {len(iugc) + len(ins)} images (about {sp * (len(iugc) + len(ins)) / 60:.0f} min)')
        m, kw, use_label, miss, unexp = load_model(state, name, inv[label]['path'])
        rows = []
        for set_name, samples, st in (('held-out IUGC 2025 test', iugc, stored), ('in-split test', ins, stored_in)):
            for i, (s, p) in enumerate(zip(samples, predict_lmk(state, m, kw, use_label, samples))):
                if p['has']:
                    r = lmk_row(label, set_name, s, i, p, st)
                    r['dataset_label_given'] = int(use_label)
                    r['checkpoint_md5'] = inv[label].get('md5', '')
                    rows.append(r)
        write_csv(out, rows)
        del m
        say(f'[{k}/{len(todo)}] {label}: {len(rows)} images in {time.time() - t:.0f} s')
    table = summarise_aop(adir)
    state['aop_table'] = table
    return f'{len(todo)} models scored; {len(skipped)} without checkpoint'


def summarise_aop(adir):
    """one row per model: held-out AoP error (mean abs, CI, median, signed), landmark error, in-split by dataset"""
    files = sorted(glob.glob(os.path.join(adir, '*.csv')))
    per = {}
    for f in files:
        rows = read_csv(f)
        if rows:
            per[rows[0]['model']] = rows
    if not per:
        return ''
    ref = {r['id']: r for r in per.get('main', []) if r['set'].startswith('held-out')}
    out, ps_a, ps_l = [], [], []
    for label, rows in per.items():
        held = [r for r in rows if r['set'].startswith('held-out')]
        ae = [abs(num(r['aop_error_deg'])) if num(r.get('aop_error_deg')) is not None else None for r in held]
        se = [num(r.get('aop_error_deg')) for r in held]
        le = [num(r.get('mre_px')) for r in held]
        lo, hi = boot_ci(ae)
        v = [x for x in ae if x is not None]
        row = {'model': label, 'held_out_n': len(v),
               'held_out_aop_mae_deg': sum(v) / len(v) if v else None, 'ci_lo': lo, 'ci_hi': hi,
               'held_out_aop_median_deg': sorted(v)[len(v) // 2] if v else None,
               'held_out_aop_signed_deg': (lambda w: sum(w) / len(w) if w else None)([x for x in se if x is not None]),
               'held_out_lmk_px': (lambda w: sum(w) / len(w) if w else None)([x for x in le if x is not None])}
        for ds, key in (('IUGC2024', 'insplit_iugc'), ('MF-Video', 'insplit_mfv')):
            g = [r for r in rows if r['set'] == 'in-split test' and r['dataset'] == ds]
            a = [abs(num(r['aop_error_deg'])) for r in g if num(r.get('aop_error_deg')) is not None]
            lmk = [num(r['mre_px']) for r in g if num(r.get('mre_px')) is not None]
            row[f'{key}_n'] = len(a)
            row[f'{key}_aop_mae_deg'] = sum(a) / len(a) if a else None
            row[f'{key}_lmk_px'] = sum(lmk) / len(lmk) if lmk else None
        if label != 'main' and ref:
            pa = [abs(num(ref.get(r['id'], {}).get('aop_error_deg'))) if num(ref.get(r['id'], {}).get('aop_error_deg')) is not None
                  else None for r in held]
            pl = [num(ref.get(r['id'], {}).get('mre_px')) for r in held]
            ps_a.append(wilcoxon_p(ae, pa))
            ps_l.append(wilcoxon_p(le, pl))
        else:
            ps_a.append(None)
            ps_l.append(None)
        out.append(row)
    for row, pa, pl in zip(out, holm(ps_a), holm(ps_l)):
        row['p_aop_vs_dn_holm'] = pa
        row['p_lmk_vs_dn_holm'] = pl
    write_csv(os.path.join(S5, 'aop_summary.csv'), out)
    lines = [[r['model'], r['held_out_n'], f'{fmt(r["held_out_aop_mae_deg"], 2)} [{fmt(r["ci_lo"], 2)}, {fmt(r["ci_hi"], 2)}]',
              fmt(r['held_out_aop_median_deg'], 2), fmt(r['held_out_aop_signed_deg'], 2), fmt(r['held_out_lmk_px'], 2),
              fmt_p(r['p_aop_vs_dn_holm']), fmt(r['insplit_iugc_aop_mae_deg'], 2), fmt(r['insplit_mfv_aop_mae_deg'], 2)]
             for r in sorted(out, key=lambda r: (r['held_out_aop_mae_deg'] is None, r['held_out_aop_mae_deg'] or 0))]
    table = md_table(['model', 'held-out images', 'AoP error, mean abs [95% CI] (deg)', 'median', 'signed', 'landmark px',
                      'p vs DescentNet (Holm)', 'in-split IUGC AoP', 'in-split MF-Video AoP'], lines)
    with open(os.path.join(S5, 'AOP_ALL.md'), 'w') as fh:
        fh.write('# AoP of every landmark model\n\nHeld out: 501 IUGC 2025 test images. In-split: IUGC 37, MF-Video 40. '
                 'AoP at PS2 between PS1 and FH2 on the 256 grid; CI: percentile bootstrap, 5,000 resamples; '
                 'p: paired Wilcoxon on absolute AoP error against DescentNet, Holm-corrected. LODO models are run without the '
                 'dataset label.\n\n' + table + '\n')
    say(table)
    return table


# ---------------------------------------------------------------------------------------------------- probes
@contextlib.contextmanager
def probe(torch, m, name):
    """switch one part of DescentNet off at test time; everything is restored on exit"""
    import torch.nn.functional as F
    patched = []

    def patch(mod, attr, fn):
        patched.append((mod, attr, attr in mod.__dict__, mod.__dict__.get(attr)))
        setattr(mod, attr, fn)

    enc = [m.enc1, m.enc2, m.enc3, m.enc4]
    if name == 'cdfr_gate_off':
        cd = m.cdfr

        def fwd(x, domain_label=None, pixel_sizes=None):
            c = cd.refine(x)
            return c, cd.domain_cls(cd.shared_mlp(c))
        patch(cd, 'forward', fwd)
    elif name in ('dras_gates_off', 'dras_affine_off', 'dras_content_off'):
        for blk in enc:
            ras = blk.ras
            if ras is None or not getattr(blk, 'dynamic_ras', False):
                continue
            if name == 'dras_content_off':
                cp = ras.content_proj
                patch(cp, 'forward', lambda t, cp=cp: torch.zeros(t.shape[0], cp.out_features, dtype=t.dtype, device=t.device))
                continue
            orig = type(ras).forward

            def fwd(seq, pixel_sizes, hw, ras=ras, orig=orig, name=name):
                mod, gates = orig(ras, seq, pixel_sizes, hw)
                return (mod, torch.ones_like(gates)) if name == 'dras_gates_off' else (seq, gates)
            patch(ras, 'forward', fwd)
    elif name in ('enc_mamba_off_12', 'enc_mamba_off_34'):
        for blk in (enc[:2] if name.endswith('12') else enc[2:]):
            patch(blk, '_mamba_forward', lambda x, pixel_sizes=None: torch.zeros_like(x))
    elif name == 'dec_mamba_off':
        for blk in (m.sd4, m.sd3, m.sd2, m.sd1):
            patch(blk.ssm, 'forward', lambda s: torch.zeros_like(s))
            patch(blk.mmaf.mamba, 'forward', lambda s: torch.zeros_like(s))
        for blk in (m.ld4, m.ld3):
            patch(blk.ssm, 'forward', lambda s: torch.zeros_like(s))
    elif name == 'dpaf_attention_off':
        for blk in (m.sd4, m.sd3, m.sd2, m.sd1):
            mm = blk.mmaf

            def fwd(enc_f, dec_f, mm=mm):
                feat = mm.proj_pre(torch.cat([enc_f, dec_f], dim=1))
                B, C, H, W = feat.shape
                seq = mm.mamba(mm.norm(feat.flatten(2).transpose(1, 2)))
                return feat + seq.transpose(1, 2).reshape(B, C, H, W)
            patch(mm, 'forward', fwd)
    try:
        yield
    finally:
        for mod, attr, had, old in reversed(patched):
            if had:
                setattr(mod, attr, old)
            else:
                delattr(mod, attr)


def probe_inputs(name, dom, ps, torch):
    if name == 'no_label':
        return None, ps
    if name == 'dras_off':
        return dom, None
    if name == 'spacing_05_all':
        return dom, torch.full_like(ps, 0.5)
    return dom, ps


def part_probes(state, args):
    torch = bootstrap(state)
    inv = state.get('inv')
    path_json = os.path.join(S5, 'checkpoints.json')
    if inv is None and os.path.exists(path_json):
        inv = json.load(open(path_json))
    path = (inv or {}).get('main', {}).get('path') or os.path.join(RES, 'runs', 'seed42', 'main', 'main_best.pth')
    if not os.path.exists(path):
        raise SystemExit('no DescentNet checkpoint (run the inventory part first)')
    ctx = get_ctx(state)
    iugc = get_iugc(state)
    from torch.utils.data import DataLoader
    from descentnet.data import DNDataset
    from descentnet.losses import soft_argmax
    m, kw, use_label, miss, unexp = load_model(state, 'main', path)
    if miss or unexp:
        raise SystemExit(f'DescentNet checkpoint {path}: {miss} missing / {unexp} unexpected weights')
    te = ctx['te']
    seg = [(i, s) for i, s in enumerate(te) if (s.get('task') or {}).get('has_segmentation')]
    jnu = [x for x in seg if x[1].get('dataset') == 'JNU-IFM'][:96]
    seg_sub = [x for x in seg if x[1].get('dataset') in ('PSFHS', 'MF-Video')] + jnu
    names = [p for p, _ in PROBES]
    if args.probes:
        want = [p for p in args.probes.split(',') if p]
        bad = [p for p in want if p not in names]
        if bad:
            raise SystemExit(f'unknown probe(s): {", ".join(bad)}; probes are {", ".join(names)}')
        names = ['reference'] + [p for p in want if p != 'reference']
    out = os.path.join(S5, 'probes_per_image.csv')
    rows = read_csv(out) if os.path.exists(out) else []
    done = {r['probe'] for r in rows}
    for k, name in enumerate(names, 1):
        if name in done:
            say(f'[{k}/{len(names)}] {name}: already done')
            continue
        t = time.time()
        say(f'[{k}/{len(names)}] {name}: {dict(PROBES)[name]} ({len(iugc)} + {len(seg_sub)} images, about 21 min)')
        new = []
        with probe(torch, m, name), torch.no_grad():
            loader = DataLoader(DNDataset(iugc, augment=False), batch_size=8, shuffle=False, num_workers=0)
            i = 0
            for b in loader:
                dom, ps = probe_inputs(name, b['domain'], b['pixel_size'], torch)
                o = m(b['image'], dom, ps, **kw)
                hm = o['heatmaps_tp']
                pred = (soft_argmax(hm) * (256.0 / hm.shape[-1])).cpu().numpy()
                for j in range(b['image'].shape[0]):
                    s = iugc[i]
                    p = dict(pred=pred[j], gt=b['lmk_tp'][j].numpy(), gv=b['lmk_tp_valid'][j].numpy().astype(bool),
                             has=bool(b['has_lmk_tp'][j]), px=float(b['pixel_size'][j]))
                    r = lmk_row('main', 'held-out IUGC 2025 test', s, i, p, {})
                    new.append({'probe': name, 'set': 'held-out', 'id': r['id'], 'dataset': r['dataset'],
                                'mre_px': r['mre_px'], 'aop_error_deg': r.get('aop_error_deg', '')})
                    i += 1
            samples = [s for _, s in seg_sub]
            loader = DataLoader(DNDataset(samples, augment=False), batch_size=8, shuffle=False, num_workers=0)
            i = 0
            for b in loader:
                dom, ps = probe_inputs(name, b['domain'], b['pixel_size'], torch)
                o = m(b['image'], dom, ps, **kw)
                for j in range(b['image'].shape[0]):
                    idx, s = seg_sub[i]
                    pm = o['mask'][j, 0].numpy() > 0.5
                    gm = b['mask'][j, 0].numpy() > 0.5
                    inter = float((pm & gm).sum())
                    den = float(pm.sum() + gm.sum())
                    new.append({'probe': name, 'set': 'in-split masks', 'id': sample_id(s, idx), 'dataset': s.get('dataset', '?'),
                                'dice': 2 * inter / den if den else '', 'hd95_outline_px': fmt(hd95_outline(pm, gm), 4)})
                    i += 1
        rows += new
        write_csv(out, rows)
        say(f'[{k}/{len(names)}] {name}: {len(new)} rows in {time.time() - t:.0f} s')
    table = summarise_probes(rows)
    state['probes_table'] = table
    return f'{len({r["probe"] for r in rows})} of {len(PROBES)} settings done'


def summarise_probes(rows):
    by = collections.defaultdict(list)
    for r in rows:
        by[r['probe']].append(r)
    ref = {(r['set'], r['id']): r for r in by.get('reference', [])}
    lines = []
    for name, desc in PROBES:
        if name not in by:
            continue
        rr = by[name]
        held = [r for r in rr if r['set'] == 'held-out']
        a = [abs(num(r['aop_error_deg'])) if num(r.get('aop_error_deg')) is not None else None for r in held]
        b = [abs(num(ref.get(('held-out', r['id']), {}).get('aop_error_deg')))
             if num(ref.get(('held-out', r['id']), {}).get('aop_error_deg')) is not None else None for r in held]
        la = [num(r.get('mre_px')) for r in held]
        lb = [num(ref.get(('held-out', r['id']), {}).get('mre_px')) for r in held]

        def mean(v):
            v = [x for x in v if x is not None]
            return sum(v) / len(v) if v else None
        cells = [name, desc, fmt(mean(a), 2), fmt_p(wilcoxon_p(a, b)) if name != 'reference' else '',
                 fmt(mean(la), 2), fmt_p(wilcoxon_p(la, lb)) if name != 'reference' else '']
        for ds in ('JNU-IFM', 'PSFHS', 'MF-Video'):
            g = [r for r in rr if r['set'] == 'in-split masks' and r['dataset'] == ds]
            d = [num(r.get('dice')) for r in g]
            dr = [num(ref.get(('in-split masks', r['id']), {}).get('dice')) for r in g]
            cells += [fmt(mean(d), 4), fmt_p(wilcoxon_p(d, dr)) if name != 'reference' else '']
        h = [num(r.get('hd95_outline_px')) for r in rr if r['set'] == 'in-split masks']
        cells.append(fmt(mean(h), 2))
        lines.append(cells)
    table = md_table(['setting', 'what is switched off', 'held-out AoP error (deg)', 'p', 'held-out landmark px', 'p',
                      'Dice JNU-IFM (96)', 'p', 'Dice PSFHS (127)', 'p', 'Dice MF-Video (40)', 'p', 'HD95 outline px'], lines)
    with open(os.path.join(S5, 'PROBES.md'), 'w') as fh:
        fh.write('# DescentNet with one part switched off at test time\n\nNo retraining: these settings show how much the trained '
                 'model relies on each part, not whether the part helps training. Single forward pass (no flip TTA), '
                 'true dataset label unless the setting says otherwise. p: paired Wilcoxon against the reference row '
                 '(absolute AoP error, landmark error, Dice).\n\n' + table + '\n')
    say(table)
    return table


# ------------------------------------------------------------------------------------------------- finish
def finish(state, t_all):
    st = state['status']
    L = ['# DescentNet step 5', '',
         f'{dt.datetime.now():%Y-%m-%d %H:%M}, step5.py {VERSION}, Python {platform.python_version()}, '
         f'{platform.machine()}', '',
         md_table(['part', 'result', 'minutes', 'note'], [[p, v[0], f'{v[1] / 60:.1f}', v[2]] for p, v in st.items()]), '']
    for key, title in (('inventory_table', 'Checkpoints'), ('size_table', 'IUGC 2025 image sizes'),
                       ('aop_table', 'AoP of every landmark model'), ('probes_table', 'DescentNet parts switched off')):
        if state.get(key):
            L += [f'## {title}', '', state[key], '']
    with open(os.path.join(S5, 'STEP5_REPORT.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    say(f'total time {(time.time() - t_all) / 60:.0f} min')
    items = []
    for dp, dns, fns in os.walk(S5):
        for f in sorted(fns):
            if not f.endswith(('.part', '.tmp')):
                full = os.path.join(dp, f)
                items.append((full, os.path.join('step5', os.path.relpath(full, S5))))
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
    ap.add_argument('--from', dest='src', default='', help='extra folder to search for checkpoints')
    ap.add_argument('--probes', default='', help='comma-separated probe names (default: all)')
    a = ap.parse_args()
    only = [p for p in a.only.split(',') if p]
    skip = [p for p in a.skip.split(',') if p]
    bad = [p for p in only + skip if p not in PARTS]
    if bad:
        ap.error(f'unknown part(s): {", ".join(bad)}; parts are {", ".join(PARTS)}')
    if a.src and not os.path.isdir(a.src):
        ap.error(f'--from {a.src}: no such folder')
    parts = [p for p in PARTS if (not only or p in only) and p not in skip]
    os.makedirs(S5, exist_ok=True)
    log = open(os.path.join(S5, 'step5.log'), 'a', encoding='utf-8')
    sys.stdout, sys.stderr = Tee(sys.__stdout__, log), Tee(sys.__stderr__, log)
    say(f'\n===== step5.py {VERSION}, started {dt.datetime.now():%Y-%m-%d %H:%M} =====')
    say(f'Python {platform.python_version()} at {sys.executable}')
    state, t_all = {'status': {}}, time.time()
    for part in parts:
        say(f'\n===== {part} =====')
        t = time.time()
        try:
            note = {'inventory': part_inventory, 'size': part_size, 'aop': part_aop, 'probes': part_probes}[part](state, a) or ''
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
