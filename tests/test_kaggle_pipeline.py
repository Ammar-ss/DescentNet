"""Check the Kaggle retraining pipeline without data, weights or a GPU.

    python tests/test_kaggle_pipeline.py

1. scripts/protocol_eval.py on synthetic images: with a stand-in model that finds four marked points, the landmark
   error, the AoP and the zoom test come out right (the zoomed points mapped back to the original frame), and the
   files it writes have the expected columns. It also runs on four real networks with random weights.
2. kaggle/run_jobs.py with a stand-in for training: a session stopped by its time limit, then a second session with
   the first one's output attached, which resumes the stopped run, scores the released weights, skips what is done and
   packs the results without weights.
3. kaggle/check_data.py: a split that matches and one that does not. The Zenodo download code against a local
   web server, and the search for the releases among the inputs.
4. kaggle/make_notebooks.py: the plan covers the 41 runs once each, and every notebook holds its jobs; the zoom
   notebooks cover the nine benchmark runs of DescentNet, A4 and A4 + scale augmentation once each.
5. scripts/compare_protocols.py on made-up scores with known differences.
6. the out-of-range zoom test: run_jobs.py takes only finished benchmark runs from the attached outputs and scores them
   at the zoom levels of ZOOM_LEVELS without training, and scripts/zoom_range.py gets made-up differences right.

Takes about two minutes on a laptop.
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts'), os.path.join(ROOT, 'kaggle')]
os.environ['DN_WORKERS'] = '0'

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402


# ------------------------------------------------------------------------------------------------ synthetic images
def dot_samples(folder, n=6):
    """frames with an ellipse (the mask) and four bright 5x5 dots, one at each landmark"""
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:256, 0:256]
    out = []
    for i in range(n):
        cx, cy = 128 + int(rng.integers(-8, 9)), 136 + int(rng.integers(-8, 9))
        a, b = 60, 45
        m = (((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2) <= 1
        img = np.where(m, 0.3, 0.05)
        pts = {'PS1': (cx - a, cy), 'PS2': (cx, cy + b), 'FH1': (cx + a, cy), 'FH2': (cx, cy - b)}
        for x, y in pts.values():
            img[y - 2:y + 3, x - 2:x + 3] = 1.0
        ip, mp = os.path.join(folder, f'dot{i}.png'), os.path.join(folder, f'dotmask{i}.png')
        Image.fromarray((img * 255).round().astype(np.uint8)).save(ip)
        Image.fromarray((m * 255).astype(np.uint8)).save(mp)
        out.append(dict(id=f'd{i}', dataset='IUGC2024' if i % 2 else 'PSFHS', image_path=ip, segmentation_path=mp,
                        landmarks={k: (float(x), float(y)) for k, (x, y) in pts.items()},
                        task={'has_segmentation': True, 'has_landmarks': True}, domain=1,
                        metadata={'pixel_size': 0.5}))
    return out


class Oracle:
    """stand-in network: the mask is every pixel brighter than the background, and heatmap k is the bright dots in the
    k-th direction from the image centre (PS1 left, PS2 below, FH1 right, FH2 above), which survives a zoom about the
    centre"""

    def __init__(self, torch):
        self.t = torch
        self.p = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return iter([self.p])

    def eval(self):
        return self

    def to(self, device):
        return self

    def __call__(self, x, dom, ps, **kw):
        t = self.t
        h, w = x.shape[-2:]
        ys, xs = t.meshgrid(t.arange(h, dtype=t.float32) - 127.5, t.arange(w, dtype=t.float32) - 127.5, indexing='ij')
        ang = t.atan2(ys, xs)                                  # 0 right, pi/2 down (image rows grow downwards)
        sectors = [(ang.abs() > 3 * np.pi / 4), (ang > np.pi / 4) & (ang < 3 * np.pi / 4), (ang.abs() < np.pi / 4),
                   (ang < -np.pi / 4) & (ang > -3 * np.pi / 4)]
        bright = (x[:, 0] > 0.9).float()
        hm = t.stack([bright * s.float() for s in sectors], 1) * 30.0
        return {'mask': (x > 0.2).float(), 'heatmaps_tp': hm}


def test_protocol_eval_geometry(tmp):
    import torch
    import pandas as pd
    import protocol_eval as P
    import evaluate as E
    samples = dot_samples(os.path.join(tmp, 'dots'))
    run_dir = os.path.join(tmp, 'oracle_run')
    os.makedirs(run_dir)
    open(os.path.join(run_dir, 'oracle_best.pth'), 'w').write('x')
    keep = E.build, E.load_weights
    E.build = lambda name: (Oracle(torch), 'oracle', 'ema', {})
    E.load_weights = lambda m, path, key, device: (0, 0)
    try:
        out = os.path.join(tmp, 'ev_oracle')
        with contextlib.redirect_stdout(io.StringIO()):
            P.main(['--run-dir', run_dir, '--name', 'abl_oracle', '--seed', '1', '--protocol', 'paper', '--out', out,
                    '--device', 'cpu', '--batch', '4'], samples=samples, paper_samples=samples[:3])
    finally:
        E.build, E.load_weights = keep
    for f in ('per_image.csv', 'zoom.csv', 'masks.npz', 'summary.json', 'DONE', 'per_image_paper_test.csv'):
        assert os.path.exists(os.path.join(out, f)), f
    d = pd.read_csv(os.path.join(out, 'per_image.csv'))
    assert len(d) == len(samples) and set(d.release) == {'PSFHS', 'IUGC 2025'}
    assert d.landmark_error_px.max() < 1.0, d.landmark_error_px.max()
    assert d.aop_error.abs().max() < 1.0, d.aop_error.abs().max()
    assert (d.dice > 0.95).all(), d.dice.min()
    assert np.allclose(d.aop_true, P.aop(d[['PS1_true_x', 'PS1_true_y']].to_numpy(), d[['PS2_true_x', 'PS2_true_y']].to_numpy(),
                                         d[['FH2_true_x', 'FH2_true_y']].to_numpy()))
    z = pd.read_csv(os.path.join(out, 'zoom.csv'))
    assert sorted(z.zoom.unique()) == [0.8, 1.25]
    for level, g in z.groupby('zoom'):
        assert len(g) == len(samples), (level, len(g))
        assert g.landmark_error_px.max() < 1.5, (level, g.landmark_error_px.max())   # mapped back correctly
        assert g.aop_error.abs().max() < 1.5, (level, g.aop_error.abs().max())
        assert (g.dice > 0.93).all(), (level, g.dice.min())
    assert len(pd.read_csv(os.path.join(out, 'per_image_paper_test.csv'))) == 3
    mk = np.load(os.path.join(out, 'masks.npz'))
    assert mk['bits'].shape == (len(samples), 256 * 256 // 8)
    print('passed test_protocol_eval_geometry')


def test_protocol_eval_zoom_levels(tmp):
    """--zooms: the out-of-range levels map the points back to the original frame as 0.8 and 1.25 do"""
    import torch
    import pandas as pd
    import protocol_eval as P
    import evaluate as E
    samples = dot_samples(os.path.join(tmp, 'dots_z'))
    run_dir = os.path.join(tmp, 'oracle_run_z')
    os.makedirs(run_dir)
    open(os.path.join(run_dir, 'oracle_best.pth'), 'w').write('x')
    keep = E.build, E.load_weights
    E.build = lambda name: (Oracle(torch), 'oracle', 'ema', {})
    E.load_weights = lambda m, path, key, device: (0, 0)
    try:
        out = os.path.join(tmp, 'ev_oracle_z')
        with contextlib.redirect_stdout(io.StringIO()):
            P.main(['--run-dir', run_dir, '--name', 'abl_oracle', '--seed', '1', '--protocol', 'benchmark', '--out', out,
                    '--device', 'cpu', '--batch', '4', '--zooms', '0.6,0.7,1.35,1.5'], samples=samples)
    finally:
        E.build, E.load_weights = keep
    z = pd.read_csv(os.path.join(out, 'zoom.csv'))
    assert sorted(z.zoom.unique()) == [0.6, 0.7, 1.35, 1.5], z.zoom.unique()
    assert json.load(open(os.path.join(out, 'summary.json')))['zooms'] == [0.6, 0.7, 1.35, 1.5]
    for level, g in z.groupby('zoom'):
        lm = g.dropna(subset=['aop_error'])
        assert len(lm) > 0, level
        assert lm.landmark_error_px.max() < 2.0, (level, lm.landmark_error_px.max())    # mapped back correctly
        assert lm.aop_error.abs().max() < 2.0, (level, lm.aop_error.abs().max())
        assert (g.dropna(subset=['dice']).dice > 0.9).all(), (level, g.dice.min())
    print('passed test_protocol_eval_zoom_levels')


def test_protocol_eval_real_networks(tmp):
    import torch
    import pandas as pd
    import protocol_eval as P
    import evaluate as E
    from descentnet import engine
    samples = dot_samples(os.path.join(tmp, 'dots2'), n=4)
    for name in ('abl_A4', 'abl_A4_scale', 'seg_unet', 'lmk_phdnet'):
        m, tag, key, kw = E.build(name)
        run_dir = os.path.join(tmp, 'real', name)
        os.makedirs(run_dir)
        torch.save({'ema': m.state_dict(), 'model': m.state_dict()}, os.path.join(run_dir, f'{tag}_best.pth'))
        out = os.path.join(tmp, 'real_ev', name)
        with contextlib.redirect_stdout(io.StringIO()):
            summ = P.main(['--run-dir', run_dir, '--name', name, '--seed', '42', '--protocol', 'benchmark', '--out', out,
                           '--device', 'cpu', '--batch', '2'] + (['--no-zoom'] if name == 'seg_unet' else []),
                          samples=samples)
        assert summ['missing_keys'] == 0 and summ['unexpected_keys'] == 0, (name, summ)
        d = pd.read_csv(os.path.join(out, 'per_image.csv'))
        has_dice, has_lmk = 'dice' in d, 'landmark_error_px' in d
        assert has_dice == (not name.startswith('lmk_')) and has_lmk == (not name.startswith('seg_')), (name, d.columns)
        assert not os.path.exists(os.path.join(out, 'per_image_paper_test.csv'))
        assert os.path.exists(os.path.join(out, 'zoom.csv')) == (name != 'seg_unet')
    del engine
    print('passed test_protocol_eval_real_networks')


# ------------------------------------------------------------------------------------------------ run_jobs
FAKE = r'''
import json, os, sys, time
EPOCHS = {'long': 14, 'short': 3, 'paper_short': 3, 'small': 3, 'cut': 3}
mode = sys.argv[1]
if mode == 'train':
    name, seed, root = sys.argv[2], sys.argv[3], sys.argv[4]
    d = os.path.join(root, 'seed' + seed, name)
    os.makedirs(d, exist_ok=True)
    json.dump({k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'DN_SPLIT', 'DN_CACHE', 'DN_TRAIN_MATCH', 'DN_LEAVE_OUT')},
              open(os.path.join(d, 'env.json'), 'w'))
    last = os.path.join(d, name + '_last.pth')
    ep = int(open(last).read()) if os.path.exists(last) else 0
    if ep:
        print('[resume] %s: from epoch %d' % (name, ep + 1), flush=True)
    n = EPOCHS[name]
    for e in range(ep + 1, n + 1):
        time.sleep(0.25)
        open(last + '.tmp', 'w').write(str(e))
        os.replace(last + '.tmp', last)
        print('Ep %3d/%d' % (e, n), flush=True)
    open(os.path.join(d, name + '_best.pth'), 'w').write('weights')
    open(os.path.join(d, 'metrics.json'), 'w').write('{}')
    open(os.path.join(d, 'DONE'), 'w').write('ok')
else:
    run_dir, ev = sys.argv[2], sys.argv[3]
    assert os.environ.get('DN_SPLIT') == 'benchmark'
    assert not os.environ.get('DN_TRAIN_MATCH'), 'scoring must not cut the split'
    assert not os.environ.get('DN_LEAVE_OUT'), 'scoring must not leave a release out'
    os.makedirs(ev, exist_ok=True)
    json.dump(sys.argv[4:], open(os.path.join(ev, 'argv.json'), 'w'))
    open(os.path.join(ev, 'per_image.csv'), 'w').write('release,image,dice\nPSFHS,1,0.9\n')
    open(os.path.join(ev, 'summary.json'), 'w').write('{}')
    open(os.path.join(ev, 'DONE'), 'w').write('ok')
'''


def run_session(work, inp, jobs, hours, fake, notebook='T1'):
    env = dict(os.environ, DN_POLL_S='0.05')
    cmd = [sys.executable, os.path.join(ROOT, 'kaggle', 'run_jobs.py'), '--notebook', notebook, '--jobs', json.dumps(jobs),
           '--hours', str(hours), '--min-start-hours', '0', '--min-eval-hours', '0', '--input-root', inp,
           '--work', work, '--tmp', os.path.join(work, '..', 'tmp_' + os.path.basename(work)), '--fake', fake]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return json.load(open(os.path.join(work, 'status.json'))), p.stdout


def test_run_jobs_sessions(tmp):
    fake = os.path.join(tmp, 'fake_train.py')
    open(fake, 'w').write(FAKE)
    jobs = [['benchmark', 'long', 42], ['benchmark', 'short', 42], ['paper', 'paper_short', 1],
            ['paper-score', 'released', 42], ['paper-score', 'not_attached', 42], ['paper-small', 'small', 1],
            ['paper-without-mfvideo', 'cut', 1]]
    in1, w1 = os.path.join(tmp, 'in1'), os.path.join(tmp, 'w1')
    os.makedirs(in1)
    st, out = run_session(w1, in1, jobs, 2.2 / 3600, fake)
    states = {j['id']: j['state'] for j in st['jobs']}
    assert st['session'] == 1 and not st['all_done'], states
    assert states['benchmark__long__s42'] == 'stopped', states
    assert states['benchmark__short__s42'] == 'done', states
    last = os.path.join(w1, 'runs_benchmark', 'seed42', 'long', 'long_last.pth')
    ep1 = int(open(last).read())
    assert 0 < ep1 < 14, ep1
    assert 'NEXT STEP' in open(os.path.join(w1, 'STATUS.md')).read()
    envs = json.load(open(os.path.join(w1, 'runs_benchmark', 'seed42', 'short', 'env.json')))
    assert envs['DN_SPLIT'] == 'benchmark' and envs['CUDA_VISIBLE_DEVICES'] in ('0', '1'), envs
    assert not envs['DN_TRAIN_MATCH'], envs
    envp = json.load(open(os.path.join(w1, 'runs_paper', 'seed1', 'paper_short', 'env.json')))
    assert envp['DN_SPLIT'] == 'paper' and not envp['DN_TRAIN_MATCH'], envp

    # session 2: the output of session 1 and the released weights attached, plus another notebook's output to ignore
    in2, w2 = os.path.join(tmp, 'in2'), os.path.join(tmp, 'w2')
    os.makedirs(os.path.join(w1, 'dn_cache', 'mfv_frames_train'))            # the frame cache of session 1
    open(os.path.join(w1, 'dn_cache', 'mfv_frames_train', 'v_000001.png'), 'w').write('png')
    shutil.copytree(w1, os.path.join(in2, 'notebooks', 'me', 't1-output'))
    os.makedirs(os.path.join(in2, 'other'))
    json.dump({'notebook': 'Z9', 'session': 4}, open(os.path.join(in2, 'other', 'status.json'), 'w'))
    os.makedirs(os.path.join(in2, 'other', 'runs_benchmark', 'seed42', 'intruder'))
    wz = os.path.join(in2, 'weights', 'descentnet_weights.zip')
    os.makedirs(os.path.dirname(wz))
    with zipfile.ZipFile(wz, 'w') as z:
        z.writestr('runs/seed42/released/released_best.pth', 'weights')
        z.writestr('runs/seed42/released/DONE', 'packed')
    st, out = run_session(w2, in2, jobs, 60 / 3600, fake)
    states = {j['id']: j['state'] for j in st['jobs']}
    assert st['session'] == 2, st['session']
    assert all(states[j] == 'done' for j in states if 'not_attached' not in j), states
    assert states['paperscore__not_attached__s42'] == 'skipped', states
    assert st['all_done'], states
    log = open(os.path.join(w2, 'logs', 'benchmark__long__s42.log')).read()
    assert f'[resume] long: from epoch {ep1 + 1}' in log, log[-800:]
    assert not os.path.exists(os.path.join(w2, 'runs_benchmark', 'seed42', 'long', 'long_last.pth'))
    assert not os.path.exists(os.path.join(w2, 'runs_benchmark', 'seed42', 'intruder'))
    assert os.path.exists(os.path.join(w2, 'dn_cache', 'mfv_frames_train', 'v_000001.png'))
    assert os.path.exists(os.path.join(w2, 'runs_paperscore', 'seed42', 'released', 'DONE'))
    envs = json.load(open(os.path.join(w2, 'runs_papersmall', 'seed1', 'small', 'env.json')))
    assert envs['DN_SPLIT'] == 'paper' and envs['DN_TRAIN_MATCH'] == 'benchmark', envs
    assert not os.path.exists(os.path.join(w2, 'runs_paper', 'seed1', 'small'))
    assert not envs['DN_LEAVE_OUT'], envs
    envs = json.load(open(os.path.join(w2, 'runs_paperwithoutmfvideo', 'seed1', 'cut', 'env.json')))
    assert envs['DN_SPLIT'] == 'paper' and envs['DN_LEAVE_OUT'] == 'MF-Video' and not envs['DN_TRAIN_MATCH'], envs
    with zipfile.ZipFile(os.path.join(w2, 'results_T1.zip')) as z:
        names = z.namelist()
    assert not [n for n in names if n.endswith('.pth') or n.startswith('dn_cache')], names
    for j in ('benchmark__long__s42', 'benchmark__short__s42', 'paper__paper_short__s1', 'paperscore__released__s42',
              'papersmall__small__s1'):
        assert f'eval/{j}/per_image.csv' in names and f'eval/{j}/DONE' in names, (j, names)
    assert 'STATUS.md' in names and 'ALL JOBS OF NOTEBOOK T1 ARE DONE' in open(os.path.join(w2, 'STATUS.md')).read()
    print('passed test_run_jobs_sessions')


def test_find_releases(tmp):
    import run_jobs as R
    root = os.path.join(tmp, 'kin')
    for p in ('datasets/u/psfhs/PSFHS/image_mha', 'datasets/u/psfhs/PSFHS/label_mha',
              'datasets/u/jnu/JNU_IFM_dataset/image', 'datasets/u/jnu/JNU_IFM_dataset/enhance_mask',
              'datasets/u/iugc/Dataset/Training/Labeled cases', 'datasets/u/iugc/Dataset/Testing',
              'datasets/u/mfv/DatasetV3/train-20251119T060603Z-1-001/train/videos',
              'datasets/u/mfv/DatasetV3/val-20251119T060603Z-1-001/val/videos'):
        os.makedirs(os.path.join(root, p))
    open(os.path.join(root, 'datasets/u/jnu/JNU_IFM_dataset/frame_label.csv'), 'w').write('x')
    found, zips = R.find_releases(root)
    assert found['PSFHS'].endswith('psfhs/PSFHS') and found['JNU'].endswith('JNU_IFM_dataset'), found
    assert found['IUGC'].endswith('iugc/Dataset') and found['MFVIDEO'].endswith('mfv/DatasetV3'), found
    env, where = R.link_data(root, os.path.join(tmp, 'ktmp'))
    assert set(env) == {'PSFHS_PATH', 'JNU_PATH', 'IUGC_PATH', 'MFVIDEO_PATH'}
    assert os.path.isdir(os.path.join(env['IUGC_PATH'], 'Training', 'Labeled cases'))
    os.makedirs(os.path.join(tmp, 'kin3', 'iugc-ultrasound-dataset-miccai-2025', 'Dataset', 'Train'))
    os.makedirs(os.path.join(tmp, 'kin3', 'iugc-ultrasound-dataset-miccai-2025', 'Dataset', 'Testing'))
    f3, _ = R.find_releases(os.path.join(tmp, 'kin3'))
    assert list(f3) == ['IUGC'] and f3['IUGC'].endswith('Dataset'), f3       # not taken for MF-Video either
    z = os.path.join(tmp, 'kin2', 'ds', 'MF_Video.zip')
    os.makedirs(os.path.dirname(z))
    zipfile.ZipFile(z, 'w').close()
    assert R.find_releases(os.path.join(tmp, 'kin2'))[1] == {'MFVIDEO': z}
    print('passed test_find_releases')


def test_download(tmp):
    """the Zenodo download code against a local web server: a dead address first, then the right file; a wrong md5
    is refused"""
    import functools
    import hashlib
    import http.server
    import socket
    import threading
    import run_jobs as R
    srv_dir = os.path.join(tmp, 'srv')
    os.makedirs(srv_dir)
    blob = os.urandom(3 << 20)
    open(os.path.join(srv_dir, 'DatasetV3.zip'), 'wb').write(blob)
    md5 = hashlib.md5(blob).hexdigest()
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass
    handler = functools.partial(Quiet, directory=srv_dir)
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with socket.socket() as so:                         # a port nothing listens on
        so.bind(('127.0.0.1', 0))
        dead = so.getsockname()[1]
    good = f'http://127.0.0.1:{srv.server_address[1]}/DatasetV3.zip'
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            dest = os.path.join(tmp, 'dl', 'MF_Video.zip')
            os.makedirs(os.path.dirname(dest))
            open(dest + '.part', 'wb').write(blob[:1000])          # a cut-off earlier try
            assert R.download([f'http://127.0.0.1:{dead}/x.zip', good], dest, md5, tries=3, wait=0.01)
            assert open(dest, 'rb').read() == blob and not os.path.exists(dest + '.part')
            assert R.download([good], dest, md5, tries=1, wait=0.01)                  # already there: kept
            bad = os.path.join(tmp, 'dl', 'bad.zip')
            assert not R.download([good], bad, '0' * 32, tries=2, wait=0.01)
            assert not os.path.exists(bad)
    finally:
        srv.shutdown()
    print('passed test_download')


def test_setup_env_plan(tmp):
    """the install steps for Kaggle's Python 3.13 image, with the shell replaced by a script of answers"""
    import run_jobs as R

    def scenario(start_torch, transformers_too_new):
        state = dict(torch=start_torch, mamba=False, transformers_ok=not transformers_too_new)
        cmds = []

        def sh(cmd, timeout=None):
            cmds.append(cmd)
            if 'print(\'INFO\'' in cmd:
                v, abi = state['torch']
                return 0, f'INFO {v} 12.1 {abi} cp313'
            if 'from mamba_ssm import Mamba' in cmd:
                if not state['mamba']:
                    return 1, "ModuleNotFoundError: No module named 'mamba_ssm'"
                if not state['transformers_ok']:
                    return 1, "ImportError: cannot import name 'GreedySearchDecoderOnlyOutput' from 'transformers.generation'"
                return 0, f"OK torch {state['torch'][0]}+cu121 mamba-ssm 2.2.4"
            if 'install -q torch==' in cmd:
                state['torch'] = (R.TORCH, 0)
            if 'mamba_ssm-2.2.4+' in cmd:
                state['mamba'] = state['torch'][0] == R.TORCH and 'cu12torch2.5cxx11abiFALSE-cp313-cp313' in cmd
            if 'transformers>=' in cmd:
                state['transformers_ok'] = True
            return 0, ''
        keep = R.sh
        R.sh = sh
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                ok, line = R.setup_env('PY')
        finally:
            R.sh = keep
        return ok, line, cmds

    ok, line, cmds = scenario(('2.8.0', 1), transformers_too_new=True)       # a newer torch and transformers
    assert ok and 'torch 2.5.1' in line, (line, cmds)
    assert any('torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121' in c for c in cmds), cmds
    assert any('uninstall -y -q torchvision torchaudio' in c for c in cmds), cmds
    assert any('causal_conv1d-1.5.0.post8+cu12torch2.5cxx11abiFALSE-cp313-cp313' in c and '--no-deps' in c for c in cmds)
    assert any('transformers>=4.46,<4.54' in c for c in cmds), cmds
    assert not any('--no-build-isolation' in c for c in cmds), cmds                 # no compiling
    ok, line, cmds = scenario(('2.5.1', 0), transformers_too_new=False)      # torch already right
    assert ok and not any('install -q torch==' in c for c in cmds), cmds
    print('passed test_setup_env_plan')


def test_threaded_frames(tmp):
    """MF-Video frames cut with 4 threads are byte for byte the files cut one by one, and _vt_source gives what the
    inline code it replaced gave"""
    import cv2
    from descentnet.data import MFVideoDataset
    vids = os.path.join(tmp, 'vids')
    os.makedirs(vids)
    rng = np.random.default_rng(3)
    paths = []
    for k in range(3):
        p = os.path.join(vids, f'v{k}.mp4')
        w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*'mp4v'), 25, (96, 64))
        assert w.isOpened(), 'no mp4v writer in this OpenCV'
        for i in range(40):
            fr = np.zeros((64, 96, 3), np.uint8)
            fr[:, :, :] = (i * 6) % 255
            cv2.putText(fr, str(i), (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
            fr = cv2.add(fr, rng.integers(0, 20, fr.shape, dtype=np.uint8))
            w.write(fr)
        w.release()
        paths.append(p)
    ds = MFVideoDataset.__new__(MFVideoDataset)
    tasks = {}
    for mode in ('one', 'four'):
        out = os.path.join(tmp, f'frames_{mode}')
        os.makedirs(out)
        tasks[mode] = [(paths[k], fi, os.path.join(out, f'v{k}_{fi:06d}.png')) for k in range(3) for fi in (0, 7, 23, 39)]
        os.environ['DN_EXTRACT_THREADS'] = '1' if mode == 'one' else '4'
        if mode == 'one':
            for t in tasks[mode]:
                assert ds._extract_frame_by_index(*t)
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                ds._prefetch(tasks[mode] + tasks[mode][:3])          # repeated tasks are cut once
    os.environ['DN_EXTRACT_THREADS'] = '1'
    for a1, a4 in zip(tasks['one'], tasks['four']):
        assert open(a1[2], 'rb').read() == open(a4[2], 'rb').read(), a1
    # the lookup of a validation or test frame, against the inline code of the original loader
    def old(frame_stem, ann, vid_by_stem):
        vstem = ann.get('video_stem') or frame_stem
        fi = ann.get('frame_idx')
        vid_path = vid_by_stem.get(vstem)
        if vid_path is None:
            vid_path, fi = ds._parse_frame_stem(frame_stem, vid_by_stem)
        if vid_path is None and frame_stem in vid_by_stem:
            vid_path = vid_by_stem[frame_stem]
        if vid_path is None:
            return None, None
        if fi is None:
            cap = cv2.VideoCapture(vid_path)
            fi = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
            cap.release()
        return vid_path, fi
    vbs = {'v0': paths[0], 'v1': paths[1], 'v_2': paths[2]}
    cases = [('v0_000007', {'video_stem': 'v0', 'frame_idx': 7}), ('v1_000012', {}), ('v_2_000005', {}),
             ('v0', {}), ('zz_000001', {}), ('v1_x', {'frame_idx': 3}), ('v_2', {'video_stem': 'nope'})]
    for stem, ann in cases:
        assert ds._vt_source(stem, ann, vbs) == old(stem, ann, vbs), (stem, ann)
    print('passed test_threaded_frames')


# ------------------------------------------------------------------------------------------------ check_data
def test_check_data_compare(tmp):
    import check_data as K
    f = os.path.join(tmp, 'paper_split.csv')
    open(f, 'w').write('split,id,dataset,image\ntrain,a,PSFHS,x/a.mha\nval,b,JNU-IFM,y/b.png\ntest,c,IUGC2024,z/c.jpg\n')
    s = lambda d, p: dict(dataset=d, image_path=p)
    good = dict(train=[s('PSFHS', '/k/a.mha')], val=[s('JNU-IFM', '/k/b.png')], test=[s('IUGC2024', '/k/c.jpg')])
    assert K.compare_paper(good, f) == []
    bad = dict(train=[s('PSFHS', '/k/a.mha'), s('IUGC2024', '/k/c.jpg')], val=[s('JNU-IFM', '/k/b.png')], test=[])
    pr = K.compare_paper(bad, f)
    assert len(pr) == 2 and 'train' in pr[0] and 'test' in pr[1], pr
    # the real benchmark split file: samples named as the loaders name them are all found, and a missing release is caught
    import csv
    from descentnet.data import JNUIFMDataset
    name = {'PSFHS': 'PSFHS', 'JNU-IFM': 'JNU-IFM', 'MF-Video': 'MF-Video', 'IUGC 2025': 'IUGC2024'}
    split = os.path.join(ROOT, 'release', 'split', 'benchmark_split.csv')
    samples = []
    for r in csv.DictReader(open(split, newline='', encoding='utf-8')):
        lab = r.get('jnu_frame_label') or ''
        if r['release'] == 'JNU-IFM' and lab and int(float(lab)) not in JNUIFMDataset.VALID_LABELS:
            continue
        samples.append(s(name[r['release']], '/kaggle/x/' + os.path.basename(r['image'])))
    sizes, skipped, pr = K.compare_benchmark(samples, split)
    assert pr == [] and skipped > 0 and sum(sizes.values()) == len(samples), (sizes, skipped, pr)
    sizes, _, pr = K.compare_benchmark([x for x in samples if x['dataset'] != 'MF-Video'], split)
    assert len(pr) == 1 and 'MF-Video' in pr[0], pr
    print('passed test_check_data_compare')


# ------------------------------------------------------------------------------------------------ notebooks
def test_make_notebooks(tmp):
    out = os.path.join(tmp, 'repo_copy')
    shutil.copytree(os.path.join(ROOT, 'kaggle'), os.path.join(out, 'kaggle'), ignore=shutil.ignore_patterns('notebooks'))
    p = subprocess.run([sys.executable, '-I', os.path.join(out, 'kaggle', 'make_notebooks.py')], capture_output=True,
                       text=True)
    assert p.returncode == 0, p.stderr
    sys.path.insert(0, os.path.join(out, 'kaggle'))
    import make_notebooks as M
    assert M.check_plan() == 41
    seen = []
    for nb, jobs in M.PLAN.items():
        d = json.load(open(os.path.join(out, 'kaggle', 'notebooks', f'{nb}.ipynb')))
        code = ''.join(d['cells'][1]['source'])
        compile(code, nb, 'exec')
        ns = {}
        exec(code.split('hits = ')[0], ns)                  # NOTEBOOK and JOBS only
        assert ns['NOTEBOOK'] == nb and ns['JOBS'] == jobs, nb
        seen += [tuple(j) for j in jobs if j[0] != 'paper-score']
    assert sorted(seen) == M.expected_jobs()
    sheet = open(os.path.join(out, 'docs', 'KAGGLE.md')).read()
    assert all(f'`{nb}.ipynb`' in sheet for nb in M.PLAN)
    for nb, jobs in M.CONTROL.items():                       # the same-size control
        d = json.load(open(os.path.join(out, 'kaggle', 'notebooks', f'{nb}.ipynb')))
        code = ''.join(d['cells'][1]['source'])
        compile(code, nb, 'exec')
        ns = {}
        exec(code.split('hits = ')[0], ns)
        assert ns['NOTEBOOK'] == nb and ns['JOBS'] == jobs and all(j[0] == 'paper-small' for j in jobs), nb
        assert f'`{nb}.ipynb`' in sheet and 'Same-size control' in sheet
    assert M.CONTROL['F1'] == [['paper-small', 'seg_unet', 1], ['paper-small', 'seg_unet', 2],
                               ['paper-small', 'lmk_phdnet', 1], ['paper-small', 'lmk_phdnet', 2]]
    for nb, jobs in M.SHAPE.items():                         # frames in their true shape
        d = json.load(open(os.path.join(out, 'kaggle', 'notebooks', f'{nb}.ipynb')))
        code = ''.join(d['cells'][1]['source'])
        compile(code, nb, 'exec')
        ns = {}
        exec(code.split('hits = ')[0], ns)
        assert ns['NOTEBOOK'] == nb and ns['JOBS'] == jobs and len(jobs) == 6 and f'`{nb}.ipynb`' in sheet, nb
        assert {j[0] for j in jobs} == {'benchmark-crop' if nb == 'R1' else 'benchmark-pad'}, nb
    assert M.check_zoom_plan() == 9
    for nb, jobs in M.ZOOM.items():                          # the out-of-range zoom test
        d = json.load(open(os.path.join(out, 'kaggle', 'notebooks', f'{nb}.ipynb')))
        code = ''.join(d['cells'][1]['source'])
        compile(code, nb, 'exec')
        ns = {}
        exec(code.split('hits = ')[0], ns)
        assert ns['NOTEBOOK'] == nb and ns['JOBS'] == jobs and all(j[0] == 'zoom' for j in jobs), nb
        md = ''.join(d['cells'][0]['source'])
        assert all(src in md for src in M.ZOOM_FROM[nb]) and f'`{nb}.ipynb`' in sheet, nb
    assert 'Out-of-range zoom test' in sheet and 'zoom_range.py' in sheet
    print('passed test_make_notebooks')


def test_match_benchmark_size(tmp):
    """the same-size control keeps the benchmark's number of training images per release, the same images for any
    training seed, in their original order, and only when DN_TRAIN_MATCH=benchmark"""
    import random
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    from descentnet import data as D

    def smp(ds, i, lmk=False):
        return {'dataset': ds, 'image_path': f'/x/{ds}/{i:05d}.png', 'task': {'has_landmarks': lmk}}
    # the training part of the paper's split (release/split/paper_split.csv): PSFHS 1,099, JNU-IFM 3,089,
    # MF-Video 2,869, IUGC 2025 labelled 244 + 79 and unlabelled test images 388
    tr = ([smp('PSFHS', i) for i in range(1099)] + [smp('JNU-IFM', i) for i in range(3089)]
          + [smp('MF-Video', i, True) for i in range(2869)] + [smp('IUGC2024', i, True) for i in range(323)]
          + [smp('IUGC2024', 1000 + i, False) for i in range(388)])
    random.Random(5).shuffle(tr)
    random.seed(123)
    a = D.match_benchmark_size(list(tr))
    random.seed(999)
    b = D.match_benchmark_size(list(tr))
    assert [x['image_path'] for x in a] == [x['image_path'] for x in b], 'selection depends on the global seed'
    cnt = {}
    for x in a:
        cnt[D._release_of(x)] = cnt.get(D._release_of(x), 0) + 1
    assert cnt == {'PSFHS': 958, 'JNU-IFM': 3089, 'MF-Video': 2270, 'IUGC2024 labelled': 323}, cnt
    assert len(a) == 6640
    pos = {x['image_path']: i for i, x in enumerate(tr)}
    assert [pos[x['image_path']] for x in a] == sorted(pos[x['image_path']] for x in a), 'order not kept'
    assert sum(D.BENCHMARK_TRAIN_PER_RELEASE[k] for k in ('PSFHS', 'MF-Video', 'IUGC2024 labelled', 'JNU-IFM')) == 6735
    src = open(os.path.join(ROOT, 'src', 'descentnet', 'data.py')).read()
    i = src.index('def setup(')
    j = src.find('\ndef ', i + 10)
    body = src[i:] if j < 0 else src[i:j]                  # setup() may be the last function of the file
    assert "if os.environ.get('DN_TRAIN_MATCH', '').lower() == 'benchmark':" in body
    assert body.index('match_benchmark_size(tr)') > body.index('make_split(all_samples')
    assert body.index("C.CFG.get('SPLIT') == 'benchmark'") < body.index('match_benchmark_size(tr)')
    print('passed test_match_benchmark_size')


def test_run_jobs_zoom(tmp):
    """protocol zoom: a finished benchmark run is taken from the attached output, a run of the paper's split or an
    unfinished one never is, nothing is trained, and the scoring gets the zoom levels"""
    import run_jobs as RJ
    fake = os.path.join(tmp, 'fake_zoom.py')
    open(fake, 'w').write(FAKE)
    inp, w = os.path.join(tmp, 'zin'), os.path.join(tmp, 'zw')
    a1 = os.path.join(inp, 'a1-output')
    for sub, files in (('runs_benchmark/seed42/zmain', ('zmain_best.pth', 'zmain_last.pth', 'DONE', 'metrics.json')),
                       ('runs_paper/seed2/zmain', ('zmain_best.pth', 'DONE')),            # the paper's split: never
                       ('runs_benchmark/seed1/zmain', ('zmain_best.pth', 'zmain_last.pth'))):   # unfinished: never
        os.makedirs(os.path.join(a1, sub))
        for f in files:
            open(os.path.join(a1, sub, f), 'w').write('benchmark' if 'benchmark' in sub else 'paper')
    json.dump({'notebook': 'A1', 'session': 2}, open(os.path.join(a1, 'status.json'), 'w'))
    jobs = [['zoom', 'zmain', 42], ['zoom', 'zmain', 1], ['zoom', 'zmain', 2]]
    st, out = run_session(w, inp, jobs, 60 / 3600, fake, notebook='ZT')
    states = {j['id']: j['state'] for j in st['jobs']}
    assert states == {'zoom__zmain__s42': 'done', 'zoom__zmain__s1': 'skipped', 'zoom__zmain__s2': 'skipped'}, states
    rd = os.path.join(w, 'runs_zoom', 'seed42', 'zmain')
    assert open(os.path.join(rd, 'zmain_best.pth')).read() == 'benchmark'
    assert not os.path.exists(os.path.join(rd, 'zmain_last.pth')) and not os.path.exists(os.path.join(rd, 'env.json'))
    assert not os.path.exists(os.path.join(w, 'runs_benchmark'))         # the attached runs are not copied in
    argv = json.load(open(os.path.join(w, 'eval', 'zoom__zmain__s42', 'argv.json')))
    assert argv == ['--zooms', RJ.ZOOM_LEVELS], argv
    assert RJ.ZOOM_LEVELS == '0.6,0.7,0.8,1.25,1.35,1.5'
    with zipfile.ZipFile(os.path.join(w, 'results_ZT.zip')) as z:
        names = z.namelist()
    assert 'eval/zoom__zmain__s42/per_image.csv' in names and not [n for n in names if n.endswith('.pth')], names
    print('passed test_run_jobs_zoom')


def test_protocol_eval_zooms_option(tmp):
    """--zooms reaches the scoring: parse the levels the way score() does"""
    import protocol_eval as PE
    src = open(PE.__file__).read()
    assert "ap.add_argument('--zooms'" in src and 'a.zooms.split' in src
    line = [x for x in src.splitlines() if 'zooms = () if a.no_zoom' in x][0].strip()
    for zooms, want in (('0.6, 0.7,1.5', (0.6, 0.7, 1.5)), (None, (0.8, 1.25))):
        ns = {'a': type('A', (), {'no_zoom': False, 'zooms': zooms})(), 'ZOOMS': PE.ZOOMS}
        exec(line, ns)                                       # the very line score() runs
        assert ns['zooms'] == want, (zooms, ns['zooms'])
    print('passed test_protocol_eval_zooms_option')


# ------------------------------------------------------------------------------------------------ compare_protocols
def fake_release(folder):
    """a small release folder: 30 in-split test images (20 with masks), 12 held-out IUGC images"""
    import pandas as pd
    rows, split = [], []
    for i in range(30):
        ds = ['PSFHS', 'JNU-IFM', 'MF-Video'][i % 3]
        clean = i < 16
        rows.append(dict(set='in-split test', id=f'm{i}', dataset=ds, image=f'x/m{i}.png', has_seg=int(i < 20),
                         has_lmk=0, self_in_training=0, best_corr=0.9 if clean else 0.995))
        split.append(dict(release=ds, image=f'{ds}/m{i}.png', split='test' if i % 4 else 'train',
                          recording_group=f'{ds}:g{i // 6}'))
    for i in range(12):
        rows.append(dict(set='IUGC Testing (held out)', id=f'h{i}', dataset='IUGC2024', image=f'y/h{i}.jpg', has_seg=0,
                         has_lmk=1, self_in_training=int(i >= 4), best_corr=0.9))
        split.append(dict(release='IUGC 2025', image=f'Testing/h{i}.jpg', split='test', recording_group='IUGC:1'))
    dup = dict(set='in-split test', id='h0', dataset='IUGC2024', image='y/h0.jpg', has_seg=0, has_lmk=1,
               self_in_training=0, best_corr=0.9)                     # one image in both sets, as in the real files
    for d in ('overlap', 'split', 'runs/eval', 'runs/eval_iugc_test', 'audit_out/step3'):
        os.makedirs(os.path.join(folder, d), exist_ok=True)
    pd.DataFrame(rows + [dup]).to_csv(os.path.join(folder, 'overlap', 'twins_exact.csv'), index=False)
    pd.DataFrame(split).to_csv(os.path.join(folder, 'split', 'benchmark_split.csv'), index=False)
    ins, held, aop = [], [], []
    for seed, label in ((42, 'abl_A4'), (42, 'main'), (1, 'main@1')):
        for r in rows[:30]:
            ins.append(dict(idx=0, id=r['id'], dataset=r['dataset'], pixel_size=0.5, has_seg=r['has_seg'], has_lmk=0,
                            dice=(0.80 if r['best_corr'] < 0.99 else 0.90) if r['has_seg'] else np.nan,
                            hd95_px=6.0 if r['has_seg'] else np.nan,
                            model=label, seed=seed, mre_mm=np.nan))
        ins.append(dict(idx=0, id='h0', dataset='IUGC2024', pixel_size=0.25, has_seg=0, has_lmk=1, dice=np.nan,
                        hd95_px=np.nan, model=label, seed=seed, mre_mm=2.0))
        for i, r in enumerate(rows[30:]):
            held.append(dict(idx=0, id=r['id'], dataset='IUGC2024', pixel_size=0.25, has_seg=0, has_lmk=1,
                             mre_mm=2.0, n_lmk_valid=4, model=label, seed=seed))
            if seed == 42:
                aop.append(dict(model=label, set='IUGC Testing (held out)', id=r['id'], dataset='IUGC2024',
                                aop_true_deg=100 + 3 * i, aop_pred_deg=100 + 3 * i - 4))
        if seed == 42:
            aop.append(dict(model=label, set='in-split test', id='h0', dataset='IUGC2024', aop_true_deg=50,
                            aop_pred_deg=10))                         # must lose against the held-out row
    pd.DataFrame(ins).to_csv(os.path.join(folder, 'runs', 'eval', 'per_image.csv'), index=False)
    pd.DataFrame(held).to_csv(os.path.join(folder, 'runs', 'eval_iugc_test', 'per_image.csv'), index=False)
    pd.DataFrame(aop).to_csv(os.path.join(folder, 'audit_out', 'step3', 'aop_per_image.csv'), index=False)
    os.makedirs(os.path.join(folder, 'audit_out', 'step4'), exist_ok=True)
    pd.DataFrame([dict(model='abl_A4', id=r['id'], dataset=r['dataset'], dice=0.8, hd95_outline_px=7.0)
                  for r in rows[:20]]).to_csv(os.path.join(folder, 'audit_out', 'step4', 'coverage_per_image.csv'),
                                              index=False)
    return rows, split


def fake_eval(rows, split, dice, lmk_px, aop_off, zoom_off=None, levels=(0.8, 1.25)):
    """the files of one scored run on the benchmark test images"""
    import pandas as pd
    test = {(s['release'], os.path.splitext(os.path.basename(s['image']))[0]) for s in split if s['split'] == 'test'}
    per, zo = [], []
    for i, r in enumerate(rows):
        rel = 'IUGC 2025' if r['dataset'] == 'IUGC2024' else r['dataset']
        if (rel, r['id']) not in test:
            continue
        d = dict(release=rel, image=r['id'], has_seg=r['has_seg'], has_lmk=r['has_lmk'])
        if r['has_seg']:
            d.update(dice=dice, iou=dice - 0.1, hd95_px=4.0)
        if r['has_lmk']:
            t = 100 + 3 * (i - 30)
            d.update(landmark_error_px=lmk_px, aop_true=t, aop_pred=t + aop_off, aop_error=aop_off)
        per.append(d)
        for level in levels:
            z = dict(release=rel, image=r['id'], zoom=level)
            if r['has_seg']:
                z['dice'] = dice - 0.05
            if r['has_lmk']:
                off = aop_off if zoom_off is None else zoom_off
                z.update(aop_true=t, aop_pred=t + off, aop_error=off, landmark_error_px=lmk_px + 1)
            zo.append(z)
    return {'per_image.csv': pd.DataFrame(per).to_csv(index=False), 'zoom.csv': pd.DataFrame(zo).to_csv(index=False),
            'summary.json': '{}', 'DONE': 'ok'}


def test_compare_protocols(tmp):
    import pandas as pd
    import compare_protocols as CP
    rel = os.path.join(tmp, 'release')
    rows, split = fake_release(rel)
    res = os.path.join(tmp, 'results')
    os.makedirs(res)
    runs = {}
    for s in (42, 1, 2):
        runs[('benchmark', 'abl_A4', s)] = fake_eval(rows, split, 0.90, 5.0, -3.0, zoom_off=-8.0)
        runs[('benchmark', 'abl_A4_scale', s)] = fake_eval(rows, split, 0.89, 5.2, -3.0, zoom_off=-4.0)
        runs[('benchmark', 'main', s)] = fake_eval(rows, split, 0.91, 4.0, -2.0)
    for s in (1, 2):
        runs[('paper', 'abl_A4', s)] = fake_eval(rows, split, 0.84, 6.0, -5.0)
        runs[('papersmall', 'abl_A4', s)] = fake_eval(rows, split, 0.83, 6.5, -5.0)
    with zipfile.ZipFile(os.path.join(res, 'results_A1.zip'), 'w') as z:
        for (p, n, s), files in runs.items():
            for f, txt in files.items():
                z.writestr(f'eval/{p}__{n}__s{s}/{f}', txt)
        z.writestr('results_A1/logs/benchmark__abl_A4__s42.log',
                   'Loaded: 10 samples\n  benchmark split: train=100 val=10 test=20 (0 loaded images)\n'
                   '  Ep 05/100  va_MRE=3.00mm  best=3.00mm  patience=0/15\n  Ep 35/100  va_MRE=2.10mm  best=2.05mm  patience=2/15\n  Early stop at epoch 37\n'
                   '===== 2026-12-16 /usr/bin/python3 scripts/protocol_eval.py --run-dir x\n'
                   '  benchmark split: train=999 val=1 test=1\n')
        z.writestr('__MACOSX/results_A1/logs/._benchmark__abl_A4__s42.log', 'junk')
        z.writestr('results_A1/logs/paper__abl_A4__s1.log',
                   '  split: train=120 val=5 test=30\n  Ep 95/100  x\n  Ep 100/100  x\n  Early stop ep 100\n')
    out = os.path.join(tmp, 'cmp')
    with contextlib.redirect_stdout(io.StringIO()):
        CP.main(['--results', res, '--release', rel, '--out', out])
    sets = CP.common_sets(rel)
    assert len(sets['masks_independent']) == 12 and len(sets['landmarks_heldout']) == 12
    assert len(sets['landmarks_never_seen']) == 4
    agg = pd.read_csv(os.path.join(out, 'per_model.csv'))
    g = agg[(agg.model == 'abl_A4') & (agg.protocol == 'paper') & (agg.test_set == 'masks_independent')].iloc[0]
    assert g.dice_nseeds == 3 and abs(g.dice_mean - (0.80 + 0.84 + 0.84) / 3) < 1e-4, g   # stored s42 + Kaggle s1, s2
    g = agg[(agg.model == 'abl_A4') & (agg.protocol == 'paper') & (agg.test_set == 'landmarks_heldout')].iloc[0]
    assert abs(g.landmark_error_px_mean - (8.0 + 6.0 + 6.0) / 3) < 1e-4, g               # 2.0 mm / 0.25 mm per px
    d = pd.read_csv(os.path.join(out, 'protocol_delta.csv')).set_index(['model', 'test_set', 'metric'])
    r = d.loc[('abl_A4', 'masks_independent', 'dice')]
    assert abs(r.difference - (0.90 - (0.80 + 0.84 + 0.84) / 3)) < 1e-4 and r.images == 12, r
    r = d.loc[('abl_A4', 'landmarks_heldout', 'aop_abs_error')]
    assert abs(r.difference - (3.0 - (4.0 + 5.0 + 5.0) / 3)) < 1e-4, r
    sa = pd.read_csv(os.path.join(out, 'scale_augmentation.csv')).set_index(['zoom', 'metric'])
    assert abs(sa.loc[(0.8, 'aop_abs_error')].difference - (4.0 - 8.0)) < 1e-4, sa
    assert abs(sa.loc[(1.0, 'aop_abs_error')].difference) < 1e-4, sa
    zz = pd.read_csv(os.path.join(out, 'zoom.csv'))
    assert np.allclose(zz[(zz.model == 'abl_A4') & (zz.protocol == 'benchmark')].aop_mae_change, 5.0, atol=1e-4)
    assert np.allclose(zz[(zz.model == 'abl_A4') & (zz.protocol == 'paper')].aop_mae_change, 0.0, atol=1e-4)
    pr = pd.read_csv(os.path.join(out, 'per_run.csv'))
    a4 = pr[(pr.model == 'abl_A4') & (pr.protocol == 'benchmark') & (pr.test_set == 'landmarks_heldout')].iloc[0]
    assert abs(a4.aop_bias + 3.0) < 1e-4 and abs(a4.aop_sens_120 - 0.8) < 1e-4 and a4.n_aop == 12, a4
    assert 'benchmark_test' not in set(pr[pr.protocol == 'paper'].test_set)
    st = pr[(pr.model == 'abl_A4') & (pr.protocol == 'paper') & (pr.seed == 42)].set_index('test_set')
    assert st.loc['landmarks_heldout'].n_aop == 12 and abs(st.loc['landmarks_heldout'].aop_bias + 4.0) < 1e-4, st
    assert abs(st.loc['masks_independent'].hd95_px - 7.0) < 1e-4, st          # outline HD95, not the stored 6.0
    st = pr[(pr.model == 'main') & (pr.protocol == 'paper') & (pr.seed == 42)].set_index('test_set')
    assert np.isnan(st.loc['masks_independent'].get('hd95_px', np.nan)), st   # no outline HD95 stored for it
    rep = open(os.path.join(out, 'REPORT.md')).read()
    assert '| A4 | 0.827 ± 0.023 | 0.900 ± 0.000 |' in rep, rep[:1500]
    chk = open(os.path.join(out, 'checks.md')).read()
    assert 'stored paper-split runs against the retrained seeds' in chk and '0.8400, 0.8400' in chk, chk
    assert 'benchmark seg_unet s42' in open(os.path.join(out, 'checks.md')).read()
    assert r'$\pm$' in open(os.path.join(out, 'tables.tex')).read()
    opt = pd.read_csv(os.path.join(out, 'optimism.csv'))
    om = opt[(opt.level == 'over seeds') & (opt.protocol == 'paper') & (opt.model == 'abl_A4') & (opt.metric == 'dice')]
    assert len(om) == 1 and abs(om.iloc[0].own_minus_independent_mean - 0.02) < 1e-4 and om.iloc[0].seeds == 1, om
    ob = opt[(opt.level == 'over seeds') & (opt.protocol == 'benchmark') & (opt.model == 'abl_A4') & (opt.metric == 'dice')]
    assert len(ob) == 1 and abs(ob.iloc[0].own_minus_independent_mean) < 1e-4 and ob.iloc[0].seeds == 3, ob
    ol = opt[(opt.level == 'over seeds') & (opt.protocol == 'paper') & (opt.metric == 'landmark_error_px')]
    assert set(ol.own_test) == {'paper_test_landmarks'}, ol
    ri = pd.read_csv(os.path.join(out, 'run_info.csv')).set_index(['protocol', 'model', 'seed'])
    b = ri.loc[('benchmark', 'abl_A4', 42)]
    assert b.train_images == 100 and b.epochs_trained == 37 and b.max_epochs == 100 and bool(b.early_stopped), b
    assert b.val_metric == 'va_MRE (mm)' and abs(b.best_val - 2.05) < 1e-9, b
    q = ri.loc[('paper', 'abl_A4', 1)]
    assert q.train_images == 120 and q.epochs_trained == 100 and not bool(q.early_stopped), q
    assert np.isnan(ri.loc[('benchmark', 'main', 42)].get('train_images', np.nan))      # no log, no guess
    assert "own test set overstates" in rep and 'Training images and epochs trained' in rep, rep[-2000:]
    sz = pd.read_csv(os.path.join(out, 'size_control.csv'))
    r = sz[(sz.model == 'abl_A4') & (sz.test_set == 'masks_independent') & (sz.metric == 'dice')].iloc[0]
    assert abs(r.papersmall_mean - 0.83) < 1e-6 and abs(r.benchmark_mean - 0.90) < 1e-6, r
    assert abs(r.small_minus_paper - (0.83 - r.paper_mean)) < 1e-6 and abs(r.benchmark_minus_small - 0.07) < 1e-6, r
    rl = sz[(sz.model == 'abl_A4') & (sz.test_set == 'landmarks_heldout') & (sz.metric == 'landmark_error_px')].iloc[0]
    assert abs(rl.papersmall_mean - 6.5) < 1e-6, rl
    assert 'Same-size control' in rep, rep[-1500:]
    print('passed test_compare_protocols')


def test_zoom_range(tmp):
    import pandas as pd
    import zoom_range as ZR
    rel = os.path.join(tmp, 'zrelease')
    rows, split = fake_release(rel)
    res, ref = os.path.join(tmp, 'zres'), os.path.join(tmp, 'zref')
    os.makedirs(res)
    os.makedirs(ref)
    levels = (0.6, 0.7, 0.8, 1.25, 1.35, 1.5)
    with zipfile.ZipFile(os.path.join(res, 'results_ZA.zip'), 'w') as z, \
            zipfile.ZipFile(os.path.join(ref, 'results_A1.zip'), 'w') as zr:
        for s in (42, 1, 2):
            for n, dice, lmk, off, zoff in (('abl_A4', 0.90, 5.0, -3.0, -8.0), ('abl_A4_scale', 0.89, 5.2, -3.0, -4.0),
                                            ('main', 0.91, 4.0, -2.0, -6.0)):
                for f, txt in fake_eval(rows, split, dice, lmk, off, zoom_off=zoff, levels=levels).items():
                    z.writestr(f'eval/zoom__{n}__s{s}/{f}', txt)
                for f, txt in fake_eval(rows, split, dice, lmk, off, zoom_off=zoff).items():
                    zr.writestr(f'eval/benchmark__{n}__s{s}/{f}', txt)
    out = os.path.join(tmp, 'zout')
    with contextlib.redirect_stdout(io.StringIO()):
        ZR.main(['--results', res, '--reference', ref, '--release', rel, '--out', out])
    sm = pd.read_csv(os.path.join(out, 'zoom_summary.csv')).set_index(['network', 'zoom'])
    assert len(sm) == 3 * len(levels), sm
    for net, base, zo in (('A4', 3.0, 8.0), ('A4 + scale aug.', 3.0, 4.0), ('DescentNet', 2.0, 6.0)):
        for lv in levels:
            r = sm.loc[(net, lv)]
            assert r.seeds == 3 and r.n_aop == 12, r
            assert abs(r.aop_mae_change_mean - (zo - base)) < 1e-6 and abs(r.aop_mae_zoom_mean - zo) < 1e-6, r
            assert abs(r.dice_change_mean + 0.05) < 1e-6, r
            assert bool(r.inside_training_range) == (0.8 <= lv <= 1.25), r
    pr = pd.read_csv(os.path.join(out, 'zoom_paired.csv')).set_index(['metric', 'zoom', 'comparison'])
    r = pr.loc[('aop_abs_error', 1.5, 'A4 + scale aug. minus A4')]
    assert abs(r.difference + 4.0) < 1e-6 and r.images == 12 and r.resampled == 'images', r
    r = pr.loc[('dice', 0.6, 'A4 + scale aug. minus A4')]
    assert abs(r.difference + 0.01) < 1e-6 and r.resampled == 'recordings', r
    rc = pd.read_csv(os.path.join(out, 'reference.csv'))
    assert len(rc) == 9 and rc.found.all() and (rc[['max_abs_diff_dice', 'max_abs_diff_landmark_error_px']].max().max() < 1e-12), rc
    rep = open(os.path.join(out, 'ZOOM_RANGE.md')).read()
    assert 'All nine runs are present.' in rep and '| A4 | 1.5 | False | 3 | 12 | 8.000 ± 0.000 | 5.000 ± 0.000 |' in rep, rep
    print('passed test_zoom_range')


if __name__ == '__main__':
    tmp = tempfile.mkdtemp(prefix='dn_kaggle_')
    try:
        test_protocol_eval_geometry(tmp)
        test_protocol_eval_zoom_levels(tmp)
        test_protocol_eval_real_networks(tmp)
        test_run_jobs_sessions(tmp)
        test_find_releases(tmp)
        test_download(tmp)
        test_setup_env_plan(tmp)
        test_threaded_frames(tmp)
        test_check_data_compare(tmp)
        test_make_notebooks(tmp)
        test_match_benchmark_size(tmp)
        test_compare_protocols(tmp)
        test_run_jobs_zoom(tmp)
        test_protocol_eval_zooms_option(tmp)
        test_zoom_range(tmp)
        print('ALL PASSED')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
