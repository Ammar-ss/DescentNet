#!/usr/bin/env python
"""Fan experiments across N GPUs - one experiment per GPU, queue the rest. Restart-safe.

    python scripts/launch.py --gpus 0,1,2,3,4,5,6,7,8 --group all --seeds 42,1,2
    python scripts/launch.py --gpus 0,1,2 --group sota --smoke
    python scripts/launch.py --gpus 0 --only main,seg_unet
"""
import argparse, subprocess, os, sys, time
from collections import deque

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', default='0'); ap.add_argument('--group', default='all',
                    choices=['all','ablations','sota','lodo'])
    ap.add_argument('--seeds', default='42'); ap.add_argument('--only', default=None)
    ap.add_argument('--smoke', action='store_true'); ap.add_argument('--save-root', default=None,
                    help='default: ./runs, or ./runs_benchmark with split: benchmark')
    a = ap.parse_args()
    from descentnet import config as C
    a.save_root = a.save_root or C.SAVE_ROOT
    from descentnet.registry import build_registry, GROUPS
    reg = build_registry()
    names = a.only.split(',') if a.only else GROUPS[a.group](reg)
    seeds = [int(s) for s in a.seeds.split(',')]; gpus = [int(g) for g in a.gpus.split(',')]
    run_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run.py')
    jobs = deque((n, s) for s in seeds for n in names); total = len(jobs)
    print(f"{total} jobs ({len(names)} x {len(seeds)} seeds) on {len(gpus)} GPUs.")
    logdir = os.path.join(a.save_root, 'logs'); os.makedirs(logdir, exist_ok=True)
    running, free, done = {}, deque(gpus), 0
    while jobs or running:
        while jobs and free:
            g = free.popleft(); name, seed = jobs.popleft()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            cmd = [sys.executable, run_py, '--name', name, '--seed', str(seed), '--save-root', a.save_root]
            if a.smoke: cmd.append('--smoke')
            lf = open(os.path.join(logdir, f'{name}_seed{seed}.log'), 'w')
            running[g] = (subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT), (name, seed), lf)
            print(f"  [GPU {g}] -> {name} (seed {seed}) | queued {len(jobs)}")
        time.sleep(2)
        for g,(p,meta,lf) in list(running.items()):
            if p.poll() is not None:
                lf.close(); done+=1
                st='ok' if p.returncode==0 else f'FAIL({p.returncode})'
                print(f"  [GPU {g}] done {meta[0]} seed{meta[1]} -> {st} [{done}/{total}]")
                del running[g]; free.append(g)
    print("\nAll jobs finished. Run: python scripts/aggregate.py")

if __name__ == '__main__': main()
