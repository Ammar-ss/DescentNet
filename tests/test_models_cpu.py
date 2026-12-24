"""Build every trained model of the paper and run it once on a CPU.

    python tests/test_models_cpu.py                 DescentNet, A4 and one baseline of each kind (a few minutes)
    python tests/test_models_cpu.py --all           DescentNet, 21 ablations and 24 baselines (slow on a CPU)
    python tests/test_models_cpu.py NAME [NAME ...] chosen models, e.g. main abl_A4 seg_unet

Each model is built exactly as scripts/evaluate.py builds it for scoring, with random weights, and is
called as during evaluation, model(image, dataset_label, pixel_size). The test checks that the outputs
have the right shapes and are finite. The state-space layers run as plain PyTorch (mamba_torch.py)
unless mamba-ssm and a GPU are present. No data and no checkpoints are needed.
"""
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path[:0] = [os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')]

import torch  # noqa: E402

QUICK = ['main', 'abl_A4', 'seg_unet', 'seg_vmunet', 'lmk_phdnet', 'joint_dtnet']


def names(argv):
    from descentnet.registry import build_registry
    reg = [n for n in build_registry() if n.split('_')[0] in ('main', 'abl', 'seg', 'lmk', 'joint')]
    if '--all' in argv:
        return reg
    chosen = [a for a in argv if not a.startswith('-')]
    for n in chosen:
        if n not in reg:
            raise SystemExit(f'{n} is not one of the models: {", ".join(reg)}')
    return chosen or QUICK


def run(name):
    import evaluate as E
    torch.manual_seed(0)
    m, tag, key, kw = E.build(name)
    m.eval()
    x = torch.randn(1, 1, 256, 256)
    dom = torch.tensor([2], dtype=torch.long)
    ps = torch.tensor([0.5], dtype=torch.float32)
    t = time.time()
    with torch.no_grad():
        o = m(x, dom, ps, **kw)
    sec = time.time() - t
    mask, hm = o['mask'], o['heatmaps_tp']
    assert mask.shape[0] == 1 and mask.shape[-2:] == (256, 256), (name, tuple(mask.shape))
    assert hm.shape[:2] == (1, 4), (name, tuple(hm.shape))
    assert torch.isfinite(mask).all() and torch.isfinite(hm).all(), name
    n_par = sum(p.numel() for p in m.parameters())
    print(f'{name:18s} ok  weights {key:5s}  parameters {n_par / 1e6:6.2f} M  mask {tuple(mask.shape)}  '
          f'heatmaps {tuple(hm.shape)}  {sec:6.1f} s', flush=True)


def test_quick():
    for n in QUICK[:2]:
        run(n)


if __name__ == '__main__':
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    from descentnet.mamba_torch import ssm_backend
    print('state-space layer:', ssm_backend())
    failed = []
    for n in names(sys.argv[1:]):
        try:
            run(n)
        except Exception as e:
            failed.append(n)
            print(f'{n:18s} FAILED  {type(e).__name__}: {e}', flush=True)
    print('ALL PASSED' if not failed else 'FAILED: ' + ', '.join(failed))
    sys.exit(1 if failed else 0)
