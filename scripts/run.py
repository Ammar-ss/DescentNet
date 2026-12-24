#!/usr/bin/env python
"""Run ONE experiment (train+eval+checkpoint), pinned to one GPU. Resumable.

    CUDA_VISIBLE_DEVICES=0 python scripts/run.py --name main
    CUDA_VISIBLE_DEVICES=1 python scripts/run.py --name seg_unet --smoke
    python scripts/run.py --list            # list all experiments
"""
import argparse, glob, os, json, traceback, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name'); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--no-resume', action='store_true', help='start again at the first epoch; deletes the checkpoints of a stopped run in its folder')
    ap.add_argument('--save-root', default=None); ap.add_argument('--list', action='store_true')
    a = ap.parse_args()

    from descentnet import config as C
    from descentnet.registry import build_registry, dispatch
    from descentnet.data import setup
    reg = build_registry()

    if a.list:
        from collections import defaultdict
        by = defaultdict(list)
        for n, s in reg.items(): by[s['kind']].append(n)
        for k in sorted(by):
            print(f"\n{k} ({len(by[k])}):"); [print("  ", n) for n in by[k]]
        print(f"\nTOTAL: {len(reg)} experiments"); return
    if not a.name: ap.error("--name required (or use --list)")
    if a.save_root: C.SAVE_ROOT = a.save_root
    if a.name not in reg: raise SystemExit(f"unknown '{a.name}'. Use --list.")
    if reg[a.name].get('aug_scale'):              # A4 with scale augmentation
        os.environ['DN_AUG_SCALE'] = reg[a.name]['aug_scale']
    if os.environ.get('DN_CUDNN_BENCHMARK') == '1':
        import torch
        torch.backends.cudnn.benchmark = True

    # smoke tests go to a separate folder so their 2-epoch checkpoints/DONE flags
    # are never mistaken for finished real runs
    root = C.SAVE_ROOT.rstrip('/') + ('_smoke' if a.smoke else '')
    save_dir = os.path.join(root, f'seed{a.seed}', a.name); os.makedirs(save_dir, exist_ok=True)
    if os.path.exists(os.path.join(save_dir, 'DONE')) and not a.smoke:
        print(f"[{a.name}] already DONE - skip."); return
    print(f"[{a.name}] seed={a.seed} smoke={a.smoke}")
    if a.no_resume:
        for p in glob.glob(os.path.join(glob.escape(save_dir), '*.pth*')): os.remove(p)
    ctx = setup(seed=a.seed, smoke=a.smoke); cfg = C.apply_smoke(C.CFG, a.smoke)
    try:
        m = dispatch(reg[a.name], ctx, cfg, save_dir, resume=not a.no_resume)
        if isinstance(m, dict): m['split_seed'] = cfg.get('SPLIT_SEED') if cfg.get('SPLIT_SEED') is not None else a.seed
        json.dump(m, open(os.path.join(save_dir,'metrics.json'),'w'), indent=2, default=float)
        open(os.path.join(save_dir,'DONE'),'w').write('ok'); print(f"[{a.name}] COMPLETE")
    except Exception as e:
        open(os.path.join(save_dir,'FAILED'),'w').write(traceback.format_exc())
        print(f"[{a.name}] FAILED: {e}"); traceback.print_exc(); sys.exit(1)

if __name__ == '__main__': main()
