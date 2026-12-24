"""scripts/pack_weights.py and scripts/predict.py on randomly initialised models (no data, no trained weights).

    python tests/test_pack_and_predict.py

Writes training checkpoints of the four models of the paper in the layout of runs/, packs them, unzips the release
into a copy of the code, checks it with --check, and runs predict.py on a made-up image with the packed DescentNet
and with an unpacked training checkpoint. Takes about a minute on a laptop CPU.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
from PIL import Image

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')]


def run(args, cwd):
    p = subprocess.run([sys.executable] + args, cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        raise AssertionError(f'{args[0]} failed:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}')
    return p.stdout


def fake_runs(folder):
    import torch
    import evaluate as E
    for name in ('main', 'abl_A4', 'joint_dtnet', 'lmk_phdnet'):
        torch.manual_seed(0)
        m, tag, key, kw = E.build(name)
        d = os.path.join(folder, 'runs', 'seed42', name)
        os.makedirs(d)
        sd = m.state_dict()
        torch.save({'model': sd, 'ema': sd, 'epoch': 1, 'best_val': 1.0}, os.path.join(d, f'{tag}_best.pth'))
        open(os.path.join(d, 'DONE'), 'w').write('done\n')


def test_pack_check_predict():
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, 'trained')
        fake_runs(src)
        out = run([os.path.join(ROOT, 'scripts', 'pack_weights.py'), '--from', src, '--out', os.path.join(tmp, 'rel')], tmp)
        assert out.count(' ok ') == 4 and 'NOT the checkpoint of the paper' in out and 'ALL OK' in out, out

        repo = os.path.join(tmp, 'repo')                         # a fresh copy of the code, as after cloning
        for sub in ('src', 'scripts', 'configs'):
            shutil.copytree(os.path.join(ROOT, sub), os.path.join(repo, sub))
        with zipfile.ZipFile(os.path.join(tmp, 'rel', 'descentnet_weights.zip')) as z:
            names = z.namelist()
            z.extractall(repo)
        assert 'runs/WEIGHTS_MD5.txt' in names and 'runs/seed42/main/main_best.pth' in names, names
        out = run([os.path.join(repo, 'scripts', 'pack_weights.py'), '--check'], repo)
        assert out.count(' ok ') == 4 and 'ALL OK' in out, out

        img = os.path.join(tmp, 'frame.png')
        Image.fromarray((np.random.default_rng(0).random((300, 400)) * 255).astype(np.uint8)).save(img)
        for weights, extra in ((os.path.join(repo, 'runs', 'seed42', 'main', 'main_best.pth'), ['--dataset', 'IUGC']),
                               (os.path.join(src, 'runs', 'seed42', 'main', 'main_best.pth'), [])):
            out = run([os.path.join(repo, 'scripts', 'predict.py'), '--weights', weights, '--out', os.path.join(tmp, 'pred'),
                       img] + extra, repo)
            r = json.loads(out.strip().split('\n')[-1])
            assert r['size'] == [400, 300] and set(r['landmarks_px']) == {'PS1', 'PS2', 'FH1', 'FH2'}, r
            assert all(0 <= x <= 400 and 0 <= y <= 300 for x, y in r['landmarks_px'].values()), r
            assert 0 <= r['aop_deg'] <= 180, r
            mask = np.array(Image.open(os.path.join(tmp, 'pred', 'frame_mask.png')))
            overlay = np.array(Image.open(os.path.join(tmp, 'pred', 'frame_overlay.png')))
            assert mask.shape == (300, 400) and overlay.shape == (300, 400, 3)


if __name__ == '__main__':
    test_pack_check_predict()
    print('passed test_pack_check_predict')
