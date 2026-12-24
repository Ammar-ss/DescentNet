"""The plain PyTorch Mamba layer (src/descentnet/mamba_torch.py).

    python -m pytest tests/test_mamba_torch.py      or      python tests/test_mamba_torch.py

Checks that the layer has the parameter names and shapes of mamba_ssm.Mamba 2.2.4 (so the GPU
checkpoints load), that its scan equals the recurrence written out step by step, and that gradients flow.
If mamba-ssm and a GPU are present, it also compares the layer with the CUDA layer on the same weights.
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from descentnet.mamba_torch import MambaTorch, selective_scan  # noqa: E402

# parameter names and shapes of mamba_ssm.Mamba(d_model=64, d_state=16, d_conv=4, expand=2), version 2.2.4
EXPECTED = {'A_log': (128, 16), 'D': (128,), 'in_proj.weight': (256, 64), 'conv1d.weight': (128, 1, 4),
            'conv1d.bias': (128,), 'x_proj.weight': (36, 128), 'dt_proj.weight': (128, 4), 'dt_proj.bias': (128,),
            'out_proj.weight': (64, 128)}


def recurrence(u, delta, A, B, C, D, z, delta_bias):
    """h_t = exp(delta_t A) h_{t-1} + delta_t B_t u_t, y_t = C_t . h_t, out = (y + D u) * silu(z), one step at a time"""
    delta = F.softplus(delta + delta_bias[None, :, None]).double()
    u, A, B, C, D, z = u.double(), A.double(), B.double(), C.double(), D.double(), z.double()
    b, d, l = u.shape
    h = torch.zeros(b, d, A.shape[1], dtype=torch.float64)
    out = torch.zeros(b, d, l, dtype=torch.float64)
    for t in range(l):
        h = torch.exp(delta[:, :, t, None] * A[None]) * h + (delta[:, :, t] * u[:, :, t])[:, :, None] * B[:, None, :, t]
        out[:, :, t] = (h * C[:, None, :, t]).sum(-1)
    return ((out + u * D[None, :, None]) * F.silu(z)).float()


def test_parameters_match_mamba_ssm():
    m = MambaTorch(64, d_state=16, d_conv=4, expand=2)
    got = {k: tuple(v.shape) for k, v in m.state_dict().items()}
    assert got == EXPECTED, got


def test_scan_equals_recurrence():
    torch.manual_seed(0)
    for b, d, n, l in [(2, 8, 16, 7), (1, 16, 16, 300), (3, 4, 8, 2100)]:   # 2100 crosses a block boundary
        u, delta, z = torch.randn(b, d, l), torch.randn(b, d, l), torch.randn(b, d, l)
        A = -torch.exp(torch.randn(d, n))
        B, C = torch.randn(b, n, l), torch.randn(b, n, l)
        D, db = torch.randn(d), torch.randn(d)
        y = selective_scan(u, delta, A, B, C, D, z, db)
        ref = recurrence(u, delta, A, B, C, D, z, db)
        err = ((y - ref).abs().max() / ref.abs().max()).item()
        assert err < 1e-5, (b, d, n, l, err)


def test_forward_and_backward():
    torch.manual_seed(1)
    m = MambaTorch(32)
    x = torch.randn(2, 50, 32, requires_grad=True)
    y = m(x)
    assert y.shape == x.shape
    y.square().mean().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(m.A_log.grad).all()


def test_same_as_cuda_layer_if_present():
    try:
        from mamba_ssm import Mamba as Official
    except Exception:
        print('mamba-ssm not installed: CUDA comparison skipped')
        return
    if Official is MambaTorch or not torch.cuda.is_available():
        print('no GPU or no mamba-ssm: CUDA comparison skipped')
        return
    torch.manual_seed(2)
    ref = Official(d_model=64, d_state=16, d_conv=4, expand=2).cuda().eval()
    new = MambaTorch(64).cuda().eval()
    new.load_state_dict(ref.state_dict())
    x = torch.randn(2, 1024, 64, device='cuda')
    with torch.no_grad():
        a, b = ref(x), new(x)
    err = ((a - b).abs().max() / a.abs().max()).item()
    print(f'CUDA layer against plain PyTorch layer: max relative difference {err:.2e}')
    assert err < 1e-3


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('passed', name)
