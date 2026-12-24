"""Parameters, multiply-accumulates and CPU latency of every model (random weights; no checkpoint needed).

Usage: python3 -I cost.py CODE_DIR CPU_MAMBA_DIR OUT_CSV
Example, from the repository folder: python analysis/cost.py . audit/cpu_mamba cost.csv
Models already in OUT_CSV are skipped, so a stopped run continues where it stopped.
MACs: fvcore FlopCountAnalysis on one 1x256x256 input (it counts one multiply-add per FLOP for conv, linear and matmul;
element-wise operations are not counted, and the selective scan inside each Mamba block is left out).
Latency: median of 10 batch-1 forward passes after 2 warm-up passes, on this machine's CPU, single process.
"""
import os
import sys
import time
import warnings
import platform

CODE, CPU_MAMBA, OUT = sys.argv[1:4]
sys.path[:0] = [CPU_MAMBA, os.path.join(CODE, 'src'), os.path.join(CODE, 'scripts')]
os.environ['DN_CONFIG'] = os.path.join(CODE, 'configs', 'config.yaml')
os.environ.setdefault('SAVE_ROOT', '/tmp/dn_runs')
warnings.filterwarnings('ignore')
import torch  # noqa: E402
import pandas as pd  # noqa: E402
from fvcore.nn import FlopCountAnalysis  # noqa: E402
import evaluate as E  # noqa: E402
import descentnet.mamba_torch as MT  # noqa: E402
_SCAN = MT.selective_scan


def _scan_for_count(u, delta, A, B, C, D, z, delta_bias, **kw):
    """stand-in used only while fvcore counts: same output shape, element-wise operations only. fvcore does not
    count element-wise operations, so the recurrence of the scan adds nothing to the count either way, and tracing
    the step-by-step loop of the real scan would take hours and tens of GB. Latency is timed with the real scan."""
    return u * torch.nn.functional.silu(z)
import logging  # noqa: E402
logging.getLogger('fvcore').setLevel(logging.ERROR)

torch.set_num_threads(max(1, os.cpu_count() or 1))
NAMES = (['main'] + [f'abl_{t}' for t in ['A1', 'A2', 'A3', 'A3b', 'A4', 'A5', 'A6', 'A7', 'A8', 'A8b', 'B1', 'B2', 'B3', 'B4',
                                         'C1', 'C2', 'C3', 'C4', 'D1', 'D2', 'D3']]
         + ['seg_unet', 'seg_attn_unet', 'seg_nnunet', 'seg_transunet', 'seg_swinunet', 'seg_swinunetr', 'seg_segformer',
            'seg_uctransnet', 'seg_vmunet', 'seg_hvmunet', 'seg_mcssm', 'seg_psfhsnet', 'joint_dann', 'joint_dtnet',
            'joint_skullengine', 'joint_hardshare', 'joint_swinmt', 'lmk_hrnet_w32', 'lmk_simcc', 'lmk_tokenpose',
            'lmk_vitpose', 'lmk_phdnet', 'lmk_lunet_lmk', 'lmk_unet_hm'])
rows = []
done = set(pd.read_csv(OUT).model) if os.path.exists(OUT) else set()
if done:
    rows = pd.read_csv(OUT).to_dict('records')
x = torch.randn(1, 1, 256, 256)
dom = torch.tensor([0])
ps = torch.tensor([0.5])


class Wrap(torch.nn.Module):
    def __init__(self, m, kw):
        super().__init__()
        self.m, self.kw = m, kw

    def forward(self, img):
        o = self.m(img, dom, ps, **self.kw)
        return tuple(v for v in o.values() if torch.is_tensor(v)) if isinstance(o, dict) else o


for name in NAMES:
    if name in done:
        continue
    t0 = time.time()
    try:
        m, tag, key, kw = E.build(name)
        m.eval()
        n_all = sum(p.numel() for p in m.parameters())
        n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
        w = Wrap(m, kw).eval()
        with torch.no_grad():
            try:
                MT.selective_scan = _scan_for_count
                fa = FlopCountAnalysis(w, (x,))
                fa.unsupported_ops_warnings(False)
                fa.uncalled_modules_warnings(False)
                macs = fa.total() / 1e9
            except Exception as e:
                macs = float('nan')
                print(f'  {name}: MAC count failed ({type(e).__name__})')
            finally:
                MT.selective_scan = _SCAN
            for _ in range(2):
                w(x)
            ts = []
            for _ in range(10):
                t = time.perf_counter()
                w(x)
                ts.append(time.perf_counter() - t)
        ts.sort()
        rows.append(dict(model=name, params_M=n_all / 1e6, trainable_params_M=n_train / 1e6, gmacs=macs,
                         cpu_ms_bs1=1000 * ts[len(ts) // 2]))
        print(f'{name:20s} params {n_all / 1e6:7.2f} M  GMACs {macs:7.2f}  CPU {1000 * ts[len(ts) // 2]:8.1f} ms  ({time.time() - t0:.0f} s)', flush=True)
    except Exception as e:
        rows.append(dict(model=name, error=f'{type(e).__name__}: {e}'))
        print(f'{name}: FAILED {type(e).__name__}: {e}', flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
print('cpu:', platform.processor() or platform.machine(), '| threads', torch.get_num_threads(), '| torch', torch.__version__)
