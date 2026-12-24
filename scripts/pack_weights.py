#!/usr/bin/env python
"""Pack trained weights for a GitHub release, or check weights after downloading them.

    python scripts/pack_weights.py --from /path/to/runs              the four models analysed in detail in the paper
    python scripts/pack_weights.py --from /path/to/runs --all        every finished run in that folder
    python scripts/pack_weights.py --check                           after unzipping a release in this folder

Packing keeps only the weights the evaluation loads (the averaged EMA copy, or the raw weights of the ablation
trained without EMA) and drops the optimizer state. It writes them in the layout of runs/
(runs/seed<N>/<name>/<tag>_best.pth, with the DONE marker the evaluation looks for), loads every packed file back
into its model, lists the md5 of every file in runs/WEIGHTS_MD5.txt, and zips everything as descentnet_weights.zip.
For the four models of the paper it also checks that the source files are the checkpoints behind the paper's
numbers. Unzip the release in the repository folder and the evaluation, the audit and scripts/predict.py find them.
"""
import argparse
import glob
import hashlib
import os
import sys
import zipfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')]

# the four models analysed in detail (DescentNet, A4 and the two strongest landmark baselines), seed 42:
# md5 of the checkpoint files behind the paper's numbers
PAPER = {'main': '338e35b8e2bc2ca6e1455a82e5ec29f5', 'abl_A4': '7ce891fc361fb3d2c001e22fedace388',
         'joint_dtnet': 'd70fad62c31d76327d06b33ac540ce74', 'lmk_phdnet': '7c6b55f9824c47b56a3b306c09297e5b'}
LIST = 'WEIGHTS_MD5.txt'


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def runs_folder(path):
    path = os.path.abspath(os.path.expanduser(path))
    for p in (path, os.path.join(path, 'runs')):
        if glob.glob(os.path.join(p, 'seed*')):
            return p
    raise SystemExit(f'no seed* folders in {path} or {path}/runs')


def build(name):
    import evaluate as E
    return E.build('main' if name.startswith('lodo_') else name)   # leave-one-release-out runs are DescentNet


def smoke(m, kw):
    """one forward pass on a random image: the weights fit the model"""
    import torch
    with torch.no_grad():
        o = m.eval()(torch.rand(1, 1, 256, 256), torch.tensor([0]), torch.tensor([0.5]), **kw)
    return bool(torch.isfinite(o['mask']).all() and torch.isfinite(o['heatmaps_tp']).all())


def pack(src_root, out_root, everything):
    import torch
    if everything:
        jobs = [(os.path.basename(d), int(os.path.basename(os.path.dirname(d))[4:]), d)
                for d in sorted(glob.glob(os.path.join(src_root, 'seed*', '*')))
                if os.path.exists(os.path.join(d, 'DONE')) and glob.glob(os.path.join(d, '*_best.pth'))]
    else:
        jobs = [(n, 42, os.path.join(src_root, 'seed42', n)) for n in PAPER]
    lines, failed = [], []
    for name, seed, d in jobs:
        try:
            m, tag, key, kw = build(name)
        except (KeyError, StopIteration):
            print(f'{name:18s} skipped: not one of the trained models')
            continue
        src = os.path.join(d, f'{tag}_best.pth')
        if not os.path.exists(src):
            cand = sorted(glob.glob(os.path.join(d, '*_best.pth')))
            if not cand:
                print(f'{name:18s} MISSING: {src}')
                failed.append(name)
                continue
            src = cand[0]
        h = md5(src)
        note = ''
        if seed == 42 and name in PAPER:
            note = 'the checkpoint of the paper' if h == PAPER[name] else f'NOT the checkpoint of the paper ({PAPER[name]})'
        ck = torch.load(src, map_location='cpu', weights_only=False)
        state = ck.get(key) if ck.get(key) is not None else ck['model']
        res = m.load_state_dict(state, strict=False)
        ok = not res.missing_keys and not res.unexpected_keys and smoke(m, kw)
        rel = os.path.join('runs', f'seed{seed}', name, os.path.basename(src))
        dst = os.path.join(out_root, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        torch.save({key: state, 'name': name, 'seed': seed, 'source_md5': h}, dst)
        open(os.path.join(os.path.dirname(dst), 'DONE'), 'w').write('packed\n')
        lines.append(f'{md5(dst)}  {rel}')
        mb = os.path.getsize(dst) / 2 ** 20
        print(f'{name:18s} {"ok" if ok else "LOAD FAILED"}  {mb:6.1f} MB  weights {key:5s} {note}')
        if not ok:
            failed.append(name)
    open(os.path.join(out_root, 'runs', LIST), 'w').write('\n'.join(lines) + '\n')
    zpath = os.path.join(out_root, 'descentnet_weights.zip')
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_STORED) as z:
        for dp, _, fns in os.walk(os.path.join(out_root, 'runs')):
            for fn in sorted(fns):
                p = os.path.join(dp, fn)
                z.write(p, os.path.relpath(p, out_root))
    print(f'\n{zpath}  ({os.path.getsize(zpath) / 2 ** 20:.1f} MB, md5 {md5(zpath)})')
    print('Attach this zip to a GitHub release (Releases > Draft a new release). Users unzip it in the repository.')
    return failed


def check(root):
    import torch
    lst = os.path.join(root, 'runs', LIST)
    if not os.path.exists(lst):
        raise SystemExit(f'{lst} not found: unzip descentnet_weights.zip in {root} first')
    failed = []
    for line in open(lst).read().split('\n'):
        if not line.strip():
            continue
        want, rel = line.split(None, 1)
        p = os.path.join(root, rel)
        name = rel.replace('\\', '/').split('/')[2]
        if not os.path.exists(p) or md5(p) != want:
            print(f'{name:18s} {"MISSING" if not os.path.exists(p) else "MD5 DIFFERS"}  {rel}')
            failed.append(name)
            continue
        m, tag, key, kw = build(name)
        ck = torch.load(p, map_location='cpu', weights_only=True)
        res = m.load_state_dict(ck[key], strict=False)
        ok = not res.missing_keys and not res.unexpected_keys and smoke(m, kw)
        print(f'{name:18s} {"ok" if ok else "LOAD FAILED"}  {rel}')
        if not ok:
            failed.append(name)
    return failed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--from', dest='src', help='folder holding seed42/ (a runs/ folder, or its parent)')
    ap.add_argument('--all', action='store_true', help='every finished run, not only the four of the paper')
    ap.add_argument('--out', default='weights_release', help='output folder for packing (default weights_release/)')
    ap.add_argument('--check', action='store_true', help='check the unzipped weights in this repository')
    a = ap.parse_args(argv)
    if a.check:
        failed = check(ROOT)
    elif a.src:
        failed = pack(runs_folder(a.src), os.path.abspath(a.out), a.all)
    else:
        ap.error('give --from FOLDER to pack, or --check')
    print('ALL OK' if not failed else 'FAILED: ' + ', '.join(failed))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
