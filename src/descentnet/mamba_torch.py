"""Mamba layer that also runs without CUDA.

DescentNet and the state-space baselines were trained with the fused CUDA layer of mamba-ssm 2.2.4
(`mamba_ssm.Mamba`), which needs an NVIDIA GPU. `MambaTorch` below is the same layer in plain PyTorch:
the same parameters with the same names, shapes and initial values, and the computation of mamba-ssm's
reference path (`mamba_simple.Mamba` with `selective_scan_ref`), equal to it up to float32 rounding. A checkpoint
trained with one loads into the other. It is slower than the CUDA layer, but every model of the paper can then run on
a CPU or on Apple silicon.

`Mamba(...)` returns the CUDA layer when mamba-ssm is installed and a GPU is present, and `MambaTorch`
otherwise. Set DESCENTNET_SSM=mamba_ssm or DESCENTNET_SSM=torch to force one of the two.
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


def selective_scan(u, delta, A, B, C, D, z, delta_bias, block=1024):
    """Selective scan with input-dependent B and C, softplus on delta, and the z gate.

    h_t = exp(delta_t A) h_{t-1} + delta_t B_t u_t,  y_t = C_t . h_t,  out = (y + D u) * silu(z)

    u, delta, z: (b, d, l); A: (d, n), negative; B, C: (b, n, l); D, delta_bias: (d,).
    The computation of mamba_ssm.ops.selective_scan_interface.selective_scan_ref(..., delta_softplus=True).
    exp(delta A), delta B u and the readout C . h are computed for blocks of `block` steps at a time, and only
    the recurrence itself runs step by step. Without gradients the steps write into one buffer, which is about
    twice as fast on a CPU.
    """
    dtype_in = u.dtype
    u, delta, B, C, A = u.float(), delta.float(), B.float(), C.float(), A.float()
    delta = F.softplus(delta + delta_bias.float()[None, :, None])
    b, d, l = u.shape
    x = u.new_zeros(b, d, A.shape[1])
    grad = torch.is_grad_enabled() and any(t.requires_grad for t in (u, delta, A, B, C, D, z))
    ys = []
    for s in range(0, l, block):
        e = min(s + block, l)
        dl = delta[:, :, s:e].permute(2, 0, 1)                                          # (t, b, d)
        dA = torch.exp(dl.unsqueeze(-1) * A)                                              # (t, b, d, n)
        dBu = (dl * u[:, :, s:e].permute(2, 0, 1)).unsqueeze(-1) * B[:, :, s:e].permute(2, 0, 1).unsqueeze(2)
        if grad:
            hs = []
            for i in range(e - s):
                x = dA[i] * x + dBu[i]
                hs.append(x)
            hs = torch.stack(hs)
        else:
            hs = torch.empty_like(dA)
            for i in range(e - s):
                x = torch.addcmul(dBu[i], dA[i], x, out=hs[i])
        ys.append((hs * C[:, :, s:e].permute(2, 0, 1).unsqueeze(2)).sum(-1))             # (t, b, d)
    y = torch.cat(ys, dim=0).permute(1, 2, 0)
    y = y + u * D.float()[None, :, None]
    y = y * F.silu(z.float())
    return y.to(dtype_in)


class MambaTorch(nn.Module):
    """Plain PyTorch version of mamba_ssm.Mamba (mamba_ssm/modules/mamba_simple.py, version 2.2.4)."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank='auto', dt_min=0.001, dt_max=0.1,
                 dt_init='random', dt_scale=1.0, dt_init_floor=1e-4, conv_bias=True, bias=False,
                 use_fast_path=True, layer_idx=None, device=None, dtype=None):
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == 'auto' else dt_rank
        self.use_fast_path = use_fast_path   # kept for the same attributes; there is no fused path here
        self.layer_idx = layer_idx

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv1d = nn.Conv1d(in_channels=self.d_inner, out_channels=self.d_inner, bias=conv_bias,
                                kernel_size=d_conv, groups=self.d_inner, padding=d_conv - 1, **factory_kwargs)
        self.activation = 'silu'
        self.act = nn.SiLU()
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)

        # same initialisation, in the same order, as mamba_simple.Mamba
        dt_init_std = self.dt_rank ** -0.5 * dt_scale
        if dt_init == 'constant':
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == 'random':
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(torch.rand(self.d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
                       + math.log(dt_min)).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True

        A = torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device).repeat(self.d_inner, 1).contiguous()
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.d_inner, device=device))
        self.D._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

    def forward(self, hidden_states, inference_params=None):
        """hidden_states: (B, L, D) -> (B, L, D)"""
        if inference_params is not None:
            raise NotImplementedError('MambaTorch does not support step-by-step decoding (inference_params)')
        batch, seqlen, _ = hidden_states.shape
        xz = self.in_proj.weight @ hidden_states.reshape(batch * seqlen, self.d_model).t()   # (2 d_inner, B L)
        xz = xz.view(-1, batch, seqlen).permute(1, 0, 2)                                    # (B, 2 d_inner, L)
        if self.in_proj.bias is not None:
            xz = xz + self.in_proj.bias.to(dtype=xz.dtype)[:, None]
        A = -torch.exp(self.A_log.float())
        x, z = xz.chunk(2, dim=1)
        x = self.act(self.conv1d(x)[..., :seqlen])
        x_dbl = self.x_proj(x.permute(0, 2, 1).reshape(batch * seqlen, self.d_inner))
        dt, Bm, Cm = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = (self.dt_proj.weight @ dt.t()).view(self.d_inner, batch, seqlen).permute(1, 0, 2)
        Bm = Bm.view(batch, seqlen, self.d_state).permute(0, 2, 1).contiguous()
        Cm = Cm.view(batch, seqlen, self.d_state).permute(0, 2, 1).contiguous()
        y = selective_scan(x, dt, A, Bm, Cm, self.D.float(), z, self.dt_proj.bias.float())
        return self.out_proj(y.transpose(1, 2))


def _official():
    """the mamba-ssm layer, or None when mamba-ssm is not installed (or is this module's stand-in)"""
    try:
        from mamba_ssm import Mamba as official
    except Exception:
        return None
    return None if official is MambaTorch else official


def ssm_backend():
    choice = os.environ.get('DESCENTNET_SSM', 'auto').lower()
    if choice == 'torch':
        return 'torch'
    if choice == 'mamba_ssm':
        if _official() is None:
            raise ImportError('DESCENTNET_SSM=mamba_ssm, but mamba-ssm is not installed')
        return 'mamba_ssm'
    return 'mamba_ssm' if (_official() is not None and torch.cuda.is_available()) else 'torch'


def Mamba(d_model, d_state=16, d_conv=4, expand=2, **kwargs):
    """mamba_ssm.Mamba on a CUDA machine with mamba-ssm, MambaTorch everywhere else"""
    if ssm_backend() == 'mamba_ssm':
        return _official()(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand, **kwargs)
    return MambaTorch(d_model, d_state=d_state, d_conv=d_conv, expand=expand, **kwargs)
