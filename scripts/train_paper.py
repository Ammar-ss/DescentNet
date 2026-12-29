#!/usr/bin/env python3
"""Train every network behind the paper: the 182 runs of configs/paper_runs.csv.

    python scripts/train_paper.py --gpus 0,1                     all of them
    python scripts/train_paper.py --gpus 0 --groups main         one group
    python scripts/train_paper.py --gpus 0 --only main --seeds 42
    python scripts/train_paper.py --dry-run                      print the runs and stop

  main              54 runs   the 25 compared networks, the 21 ablations, 4 leave-one-release-out runs and 4 further seeds
  splits            45 runs   both splits with three seeds, and the same-size control (Finding 1). Each run is scored after
                              training on the images that the splits share, and the zoom test follows for nine of them
  without_mfvideo    8 runs   A4 and the nnU-Net-style network without MF-Video in training, three seeds each, and two more seeds
                              of ablation D3, DescentNet without it (Finding 1)
  true_shape        12 runs   A4 and PHD-Net-style on the de-duplicated split with the width of every frame restored, on
                              cropped and on padded frames, three seeds each (Finding 3)
  shipped_order     42 runs   the landmark files as shipped (Finding 2)
  other_splits       2 runs   DescentNet on two other splits, landmark files as shipped
  stale_batchnorm   17 runs   averaged weights with stale BatchNorm statistics
  second_softmax     2 runs   SimCC-style and TokenPose-style before their output was corrected

One run per GPU at a time, the rest wait. A finished run is skipped and a stopped one goes on from its last epoch, so the same
command can be started again at any time. The runs land in the folders that the column `folder` names. Logs are beside them.

This is weeks of GPU time. The 37 runs of the group `splits` whose time is known took 164 hours on T4 GPUs
(release/review_checks/gpu_time.csv). The 12 runs of `true_shape` took one Kaggle session of
8.2 and one of 9.8 hours, each on two T4 GPUs, and those of `without_mfvideo` about 10 and 14 hours. Networks trained again do not give the same numbers to the last digit, because GPU
training is not deterministic. Expect differences of the size of those between the seeds in Table S15.
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from collections import Counter, deque

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
RUNS = os.path.join(ROOT, 'configs', 'paper_runs.csv')
GROUPS = ('main', 'splits', 'without_mfvideo', 'true_shape', 'shipped_order', 'other_splits', 'stale_batchnorm', 'second_softmax')
ZOOMS = '0.6,0.7,0.8,1.25,1.35,1.5'
ZOOMED = ('main', 'abl_A4', 'abl_A4_scale')
# main runs that are also scored on the images both splits share (columns Earlier of Tables 8 and S32)
SCORED = [('main', 42), ('main', 1), ('main', 2)] + [(n, 42) for n in ('abl_A4', 'lmk_phdnet', 'joint_dtnet', 'seg_unet', 'seg_nnunet',
                                                                        'seg_transunet', 'seg_vmunet', 'lmk_hrnet_w32')]
KIND = {'runs_benchmark': 'benchmark', 'runs_paper': 'paper', 'runs_papersmall': 'papersmall', 'runs_benchmarkcrop': 'benchmarkcrop',
        'runs_benchmarkpad': 'benchmarkpad', 'runs_paperwithoutmfvideo': 'paperwithoutmfvideo'}


def read_runs():
    with open(RUNS, newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))


def settings(r):
    """the environment that puts the training code into the state of this run"""
    return {'DN_SPLIT': r['split'], 'DN_TRAIN_MATCH': 'benchmark' if r['training_set'].startswith('cut') else '',
            'DN_LEAVE_OUT': 'MF-Video' if r['training_set'] == 'without MF-Video' else '',
            'DN_LANDMARK_ORDER': r['landmark_order'], 'DN_STALE_BN': '1' if r['batchnorm'].startswith('stale') else '',
            'DN_PROB_HEATMAPS': '1' if r['heatmaps'] == 'probabilities' else '',
            'DN_SPLIT_SEED': r['split_seed'] if r['split_seed'].isdigit() else 'none',
            'DN_SHAPE': '' if r['frame_shape'] == 'square' else r['frame_shape']}


def job(folder, name, seed, smoke=False):
    """(save root, log file, score jobs) of one run"""
    parts = folder.split('/')
    root = '/'.join(parts[:-2])                                            # .../seed<N>/<name>
    kind = KIND.get(parts[1]) if parts[0] == 'retraining' else None
    if kind:
        jid = f'{kind}__{name}__s{seed}'
        score = [(jid, kind, ())]
        if kind == 'benchmark' and name in ZOOMED:
            score.append((f'zoom__{name}__s{seed}', 'benchmark', ('--zooms', ZOOMS)))
        return root, f'retraining/logs/{jid}.log', score
    score = [(f'paperscore__{name}__s{seed}', 'paper', ())] if parts[0] == 'runs' and (name, int(seed)) in SCORED else []
    return root, f'{root}/logs/{name}_seed{seed}.log', score


def steps(r, smoke=False):
    """the commands of one run that are still to do: [(command, extra environment, log file)]"""
    root, log, score = job(r['folder'], r['name'], r['seed'])
    py, out = sys.executable, []
    if smoke or not os.path.exists(os.path.join(ROOT, r['folder'], 'DONE')):
        out.append(([py, 'scripts/run.py', '--name', r['name'], '--seed', r['seed'], '--save-root', root] + (['--smoke'] if smoke else []),
                    settings(r), log))
    for jid, proto, extra in ([] if smoke else score):
        base = 'zoom_range' if jid.startswith('zoom') else 'retraining'
        if os.path.exists(os.path.join(ROOT, base, 'eval', jid, 'DONE')):
            continue
        if r['frame_shape'] != 'square':                                   # the images of the same test part, drawn in the true shape
            cmd = [py, 'scripts/shape_eval.py', '--run-dir', r['folder'], '--name', r['name'], '--seed', r['seed'], '--shape', r['frame_shape']]
        else:
            cmd = [py, 'scripts/protocol_eval.py', '--run-dir', r['folder'], '--name', r['name'], '--seed', r['seed'],
                   '--protocol', 'paper' if proto.startswith('paper') else 'benchmark']
        out.append((cmd + ['--out', f'{base}/eval/{jid}', *extra], {'DN_SPLIT': 'benchmark', 'DN_TRAIN_MATCH': '', 'DN_LEAVE_OUT': '', 'DN_SHAPE': ''},
                    log if base == 'retraining' and jid in log else f'{base}/logs/{jid}.log'))
    return out


def select(a):
    want = a.groups.split(',') if a.groups else list(GROUPS)
    bad = set(want) - set(GROUPS)
    if bad:
        raise SystemExit(f'unknown group {", ".join(sorted(bad))}; the groups are {", ".join(GROUPS)}')
    runs = [r for g in want for r in read_runs() if r['group'] == g]
    if a.only:
        runs = [r for r in runs if r['name'] in a.only.split(',')]
    if a.seeds:
        runs = [r for r in runs if r['seed'] in a.seeds.split(',')]
    return runs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gpus', default='0', help='GPU numbers, comma-separated')
    ap.add_argument('--groups', help='comma-separated groups (default: all)')
    ap.add_argument('--only', help='comma-separated network names, as in configs/paper_runs.csv')
    ap.add_argument('--seeds', help='comma-separated training seeds')
    ap.add_argument('--smoke', action='store_true', help='two epochs on a few images, to test the installation')
    ap.add_argument('--dry-run', action='store_true', help='print what would run')
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    runs = select(a)
    todo = [(r, s) for r in runs for s in [steps(r, a.smoke)] if s]
    print(f'{len(runs)} runs ({", ".join(f"{k} {v}" for k, v in Counter(r["group"] for r in runs).items())}), {len(todo)} with work left')
    if a.dry_run:
        for r, s in todo:
            print(f'\n{r["folder"]}')
            for cmd, env, log in s:
                print('  ' + ' '.join(f'{k}={v}' for k, v in env.items() if v) + ' python ' + ' '.join(cmd[1:]))
        return 0
    base = dict(os.environ, PYTHONPATH=os.path.join(ROOT, 'src'), PYTHONUNBUFFERED='1')
    base.setdefault('DN_CACHE', os.path.join(ROOT, 'cache'))
    gpus, queue, active, failed = deque(a.gpus.split(',')), deque(todo), {}, []

    def start(gpu, r, left):
        cmd, env, log = left[0]
        os.makedirs(os.path.dirname(log), exist_ok=True)
        fh = open(log, 'a')
        fh.write(f'\n===== {time.strftime("%Y-%m-%d %H:%M:%S")} {" ".join(cmd)}\n')
        fh.flush()
        active[gpu] = (subprocess.Popen(cmd, env=dict(base, **env, CUDA_VISIBLE_DEVICES=gpu), stdout=fh, stderr=subprocess.STDOUT), r, left, fh)
        print(f'  [GPU {gpu}] {r["folder"]}: {os.path.basename(cmd[1])}, log {log}', flush=True)

    while queue or active:
        while queue and gpus:
            start(gpus.popleft(), *queue.popleft())
        time.sleep(2)
        for gpu, (p, r, left, fh) in list(active.items()):
            if p.poll() is None:
                continue
            fh.close()
            del active[gpu]
            if p.returncode == 0 and left[1:]:
                start(gpu, r, left[1:])
                continue
            if p.returncode:
                failed.append(r['folder'])
                why = 'killed, most likely out of memory' if p.returncode == -9 else f'exit code {p.returncode}'
                print(f'  [GPU {gpu}] {r["folder"]}: FAILED ({why}), see {left[0][2]}', flush=True)
            gpus.append(gpu)
    print(f'\n{len(todo) - len(failed)} finished, {len(failed)} failed' + ''.join(f'\n  {f}' for f in failed))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
