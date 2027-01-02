#!/usr/bin/env python3
"""Run the random-split experiment (scripts/random_split.py, Finding 1) in one Kaggle session with two T4 GPUs.

    python kaggle/run_random_split.py --notebook S1 --net A4

The notebooks S1 and S2 call it. It
  1. finds JNU-IFM, PSFHS and MF-Video among the inputs (PSFHS is downloaded from Zenodo if it is not there),
  2. prepares the 5,101 images and the three splits, which stops the session within minutes if the data were read wrongly,
  3. trains and scores six runs of one network, two at a time, the two sides of one draw together (a run that fails is tried
     once more, from its last finished epoch),
  4. stops 11.2 hours after the start, so that Kaggle saves the output, and continues in the next session if the output of
     this one is attached,
  5. writes STATUS.md and results_<notebook>.zip (scores and logs, no weights).
"""
import argparse
import glob
import json
import os
import shutil
import sys
import threading
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
import run_jobs as R  # noqa: E402

SCRIPT = os.path.join(ROOT, 'scripts', 'random_split.py')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--notebook', required=True)
    p.add_argument('--net', required=True, choices=('A4', 'nnunet'))
    p.add_argument('--hours', type=float, default=11.2)
    p.add_argument('--input-root', default='/kaggle/input')
    p.add_argument('--work', default='/kaggle/working')
    p.add_argument('--tmp', default='/tmp')
    p.add_argument('--test', type=int, default=0, help='testing only: run on the CPU with this many epochs')
    a = p.parse_args()
    py, t0 = sys.executable, time.time()
    deadline = t0 + a.hours * 3600
    out, cache, logs = os.path.join(a.work, 'random_split'), os.path.join(a.tmp, 'rs_images'), os.path.join(a.work, 'logs')
    for d in (out, cache, logs):
        os.makedirs(d, exist_ok=True)
    n_gpu = 2 if a.test else R.gpu_count()
    if n_gpu < 2:
        raise SystemExit(f'{n_gpu} GPU found, two are needed. In the notebook settings choose Accelerator: GPU T4 x2.')
    if R.sh(f'{py} -c "import SimpleITK, cv2, yaml, scipy, pandas, tqdm"')[0]:
        rc, text = R.sh(f'{py} -m pip install -q SimpleITK opencv-python-headless pyyaml scipy pandas tqdm', timeout=1200)
        R.log('installed SimpleITK' if rc == 0 else f'pip failed (is Internet on?):\n{text}')
    for d, _, files in R._walk(a.input_root, 5):                       # the output of an earlier session of this notebook
        if f'{a.notebook}.json' in files and os.path.isdir(os.path.join(d, 'random_split', 'runs')):
            shutil.copytree(os.path.join(d, 'random_split', 'runs'), os.path.join(out, 'runs'), dirs_exist_ok=True)
            R.log(f'brought back the runs of {d}')
    env_data, where = R.link_data(a.input_root, a.tmp)
    if 'PSFHS' not in where:
        z = R.fetch_from_zenodo('PSFHS', a.tmp)
        if z:
            env_data['PSFHS_PATH'], where['PSFHS'] = z, 'Zenodo'
    R.log('data: ' + ', '.join(f'{k} {v}' for k, v in where.items()))
    lost = [k for k in ('JNU', 'PSFHS') if k not in where]
    if lost:
        raise SystemExit(f'Missing: {", ".join(lost)}. Add your dataset descentnet-data as an input.')
    env = dict(os.environ, **env_data, PYTHONPATH=os.path.join(ROOT, 'src'), DN_WORKERS='0' if a.test else '2', PYTHONUNBUFFERED='1', DESCENTNET_SSM='torch')
    cmd = [py, SCRIPT, 'prepare', '--out', out, '--cache', cache, '--jnu', env_data['JNU_PATH'], '--psfhs', env_data['PSFHS_PATH']]
    if 'MFVIDEO' in where and not str(env_data['MFVIDEO_PATH']).endswith('.zip'):
        cmd += ['--mfvideo', env_data['MFVIDEO_PATH']]
    log = os.path.join(logs, 'prepare.log')
    R.log('reading the 5,101 images and drawing the three splits, this takes some minutes')
    res = R.run_proc(cmd + (['--any-size'] if a.test else []), env, ROOT, log, deadline)
    print(open(log, errors='ignore').read(), flush=True)
    if res != 'ok':
        raise SystemExit('Preparing the images failed. Send logs/prepare.log.')

    jobs = [(d, s) for d in (1, 2, 3) for s in ('random', 'grouped')]
    state = {j: 'waiting' for j in jobs}
    name = lambda j: f'{a.net}_draw{j[0]}_{j[1]}'
    finished = lambda j: os.path.exists(os.path.join(out, 'runs', name(j), 'DONE'))

    def status(final=False):
        L = [f'# Notebook {a.notebook}', '', f'Hours used: {(time.time() - t0) / 3600:.2f}', '', '| Run | State |', '|---|---|'] + [f'| {name(j)} | {state[j]} |' for j in jobs] + ['']
        if final:
            left = [j for j in jobs if state[j] != 'done']
            L.append(f'ALL SIX RUNS ARE DONE. Download results_{a.notebook}.zip.' if not left else
                     (f'{len(left)} run(s) left. Run this notebook again with the output of this session as an input.' if not any(state[j] == 'failed' for j in jobs)
                      else f'A run failed. Send results_{a.notebook}.zip, its logs say why.'))
        open(os.path.join(a.work, 'STATUS.md'), 'w').write('\n'.join(L) + '\n')
        json.dump({name(j): state[j] for j in jobs}, open(os.path.join(a.work, f'{a.notebook}.json'), 'w'))

    todo, lock, again = [j for j in jobs if not finished(j)], threading.Lock(), set()
    for j in jobs:
        if finished(j):
            state[j] = 'done'

    def worker(gpu):
        while True:
            with lock:
                if not todo or deadline - time.time() < 900:
                    return
                j = todo.pop(0)
            state[j] = f'training on GPU {gpu}'
            status()
            R.log(f'GPU {gpu}: {name(j)} starts')
            lf = os.path.join(logs, name(j) + '.log')
            c = [py, SCRIPT, 'train', '--out', out, '--cache', cache, '--net', a.net, '--draw', str(j[0]), '--side', j[1]] + (['--smoke', str(a.test)] if a.test else [])
            res = R.run_proc(c, dict(env, CUDA_VISIBLE_DEVICES='' if a.test else str(gpu)), ROOT, lf, deadline)
            state[j] = 'done' if res == 'ok' and finished(j) else ('stopped at the time limit' if res == 'stopped' else 'failed')
            tail = [x for x in open(lf, errors='ignore').read().splitlines() if x.strip()]
            ep = [x for x in tail if ' Ep ' in x]
            R.log(f'GPU {gpu}: {name(j)} {state[j]}. {ep[-1].strip() if ep else ""}')
            if state[j] == 'failed':
                print('\n'.join(tail[-15:]), flush=True)
                with lock:
                    if j not in again:                                 # one more try, from its last finished epoch
                        again.add(j)
                        todo.append(j)
                        state[j] = 'waiting for its second try'
            status()

    status()
    ts = [threading.Thread(target=worker, args=(g,)) for g in range(n_gpu)]
    for t in ts:
        t.start()
    beat = time.time()
    while any(t.is_alive() for t in ts):
        time.sleep(1 if a.test else 20)
        if time.time() - beat > 1800:                                  # a line every half hour
            beat = time.time()
            for j in jobs:
                if state[j].startswith('training'):
                    x = [y for y in open(os.path.join(logs, name(j) + '.log'), errors='ignore').read().splitlines() if ' Ep ' in y]
                    R.log(f'{name(j)}: {x[-1].strip() if x else "starting"}')
    status(final=True)
    print(R.sh(f'{py} {SCRIPT} table --out {out}')[1], flush=True)
    z = os.path.join(a.work, f'results_{a.notebook}.zip')
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
        for q in sorted(glob.glob(os.path.join(out, '**', '*'), recursive=True)) + sorted(glob.glob(os.path.join(logs, '*'))) + [os.path.join(a.work, 'STATUS.md')]:
            if os.path.isfile(q) and not q.endswith(('.pth', '.tmp', '.npz')):
                f.write(q, os.path.relpath(q, a.work))
    print(open(os.path.join(a.work, 'STATUS.md')).read(), flush=True)
    R.log(f'results: {z}')


if __name__ == '__main__':
    main()
