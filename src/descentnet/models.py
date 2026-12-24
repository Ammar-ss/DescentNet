"""DescentNet and its modules, named as in the paper: DualPathBlock (dual-path encoder stage), DynamicRAS
(D-RAS) and RASPositionalEncoding (static RAS), CDFRBottleneck (CDFR) and DPAFModule (DPAF skip fusion)."""
import math, copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from descentnet.mamba_torch import Mamba   # mamba_ssm.Mamba on CUDA, plain PyTorch elsewhere

class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.:
            return x
        keep  = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask  = (torch.rand(shape, device=x.device) < keep).float()
        return x * mask / keep


class CNNResidualSE(nn.Module):
    def __init__(self, in_c, out_c, r=8):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(out_c))
        self.skip = nn.Conv2d(in_c, out_c, 1, bias=False) if in_c != out_c else nn.Identity()
        mid = max(1, out_c // r)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(out_c, mid), nn.ReLU(inplace=True),
            nn.Linear(mid, out_c), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        h = self.conv(x)
        w = self.se(h).view(h.shape[0], h.shape[1], 1, 1)
        h = h * w
        return self.relu(h + self.skip(x))

class RASPositionalEncoding(nn.Module):
    """
    Resolution-Aware Scanning (RAS) encoding.

    Maps the per-sample physical pixel spacing (mm/px) to a
    per-channel affine modulation  (1 + α) · seq + β  of the
    SSM input sequence, letting the Mamba scanner calibrate its
    context window to the actual tissue scale.

    Initialised to identity (zero weights) so training begins
    identically to a model without RAS and gradually learns the
    resolution calibration.

    Args:
        d_model  : SSM channel dimension (= out_c of DualPathBlock)
        n_freqs  : number of sinusoidal frequency bands (default 16)
    """
    def __init__(self, d_model: int, n_freqs: int = 16):
        super().__init__()
        self.d_model = d_model
        self.n_freqs = n_freqs
        # log-spaced bands: captures fine (1 rad/log-mm) to coarse (100 rad/log-mm)
        freqs = torch.exp(
            torch.linspace(math.log(1.0), math.log(100.0), n_freqs))
        self.register_buffer('freqs', freqs)          # (n_freqs,)  non-trainable
        # learned projection: sinusoidal code → (scale_residual α, bias β)
        self.proj = nn.Linear(2 * n_freqs, 2 * d_model, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)                # identity at init

    def forward(self, seq: torch.Tensor,
                pixel_sizes: torch.Tensor) -> torch.Tensor:
        """
        seq         : (B, L, C)  - norm-projected SSM input sequence
        pixel_sizes : (B,)       - mm per pixel for each sample
        Returns     : (B, L, C)  - affine-modulated sequence
        """
        ps     = pixel_sizes.to(seq.device).float()           # (B,)
        log_ps = torch.log(ps.clamp(min=0.05, max=5.0))       # (B,)
        log_ps = log_ps.unsqueeze(-1)                          # (B, 1)
        enc = torch.cat([
            torch.sin(log_ps * self.freqs),                    # (B, n_freqs)
            torch.cos(log_ps * self.freqs),                    # (B, n_freqs)
        ], dim=-1)                                             # (B, 2*n_freqs)
        ab    = self.proj(enc)                                 # (B, 2*d_model)
        alpha = ab[:, :self.d_model].unsqueeze(1)              # (B, 1, C)
        beta  = ab[:, self.d_model:].unsqueeze(1)              # (B, 1, C)
        return (1.0 + alpha) * seq + beta                      # identity when α=β=0


class DynamicRAS(nn.Module):
    """
    Dynamic Resolution-Aware Scanning (D-RAS).

    Static RAS modulates the SSM input using ONLY the scalar physical pixel
    spacing. When a dataset ships no spacing (constant fallback), that input is
    constant across every sample, so static RAS collapses to a learned bias.

    D-RAS makes the modulation *dynamic* by conditioning a per-channel affine
    (1+alpha)*seq + beta on three signals:
        (1) physical pixel spacing         - sinusoidal encoding  [as static RAS]
        (2) effective spatial resolution   - log(H*W) encoding    [per-stage]
        (3) per-image content summary      - pooled sequence      [per-image]
    and additionally predicts dynamic gates over the 4 scan directions, so the
    scanner learns how much horizontal/vertical scanning to apply as a function
    of resolution and content (rather than a hard per-stage choice).

    All output heads are zero-initialised, so at t=0 the module is EXACTLY the
    identity (alpha=beta=0, direction gates=1) - training starts identical to a
    model without RAS and gradually learns the calibration.
    """
    def __init__(self, d_model: int, n_freqs: int = 16, content_dim: int = 16):
        super().__init__()
        self.d_model = d_model
        self.n_freqs = n_freqs
        freqs = torch.exp(torch.linspace(math.log(1.0), math.log(100.0), n_freqs))
        self.register_buffer('freqs', freqs)                       # (n_freqs,)
        self.content_proj = nn.Linear(d_model, content_dim)
        code_dim = 2 * n_freqs + 2 * n_freqs + content_dim         # spacing+res+content
        self.affine   = nn.Linear(code_dim, 2 * d_model)           # -> (alpha, beta)
        self.dir_head = nn.Linear(code_dim, 4)                     # -> 4 direction gates
        nn.init.zeros_(self.affine.weight);   nn.init.zeros_(self.affine.bias)
        nn.init.zeros_(self.dir_head.weight); nn.init.zeros_(self.dir_head.bias)

    def _sincos(self, val):                                        # (B,1)->(B,2*n_freqs)
        return torch.cat([torch.sin(val * self.freqs),
                          torch.cos(val * self.freqs)], dim=-1)

    def _code(self, seq, pixel_sizes, hw):
        B = seq.shape[0]; H, W = hw
        ps = pixel_sizes.to(seq.device).float().clamp(0.05, 5.0).view(B, 1)
        sp = self._sincos(torch.log(ps))                           # spacing
        res = torch.full((B, 1), math.log(float(H * W) + 1.0),
                         device=seq.device, dtype=seq.dtype)
        rs = self._sincos(res)                                     # resolution
        ct = self.content_proj(seq.mean(dim=1))                    # content (B,content_dim)
        return torch.cat([sp, rs, ct], dim=-1)                     # (B, code_dim)

    def forward(self, seq, pixel_sizes, hw):
        """Returns (modulated_seq, dir_gates(B,4))."""
        code  = self._code(seq, pixel_sizes, hw)
        ab    = self.affine(code)
        alpha = ab[:, :self.d_model].unsqueeze(1)
        beta  = ab[:, self.d_model:].unsqueeze(1)
        mod   = (1.0 + alpha) * seq + beta                         # identity when ab=0
        gates = 1.0 + torch.tanh(self.dir_head(code))             # (B,4), ==1 at init
        return mod, gates


class DualPathBlock(nn.Module):
    def __init__(self, in_c, out_c, n_dirs=4, drop_path=0.1,
                 no_downsample=False, use_ras=True, dynamic_ras=False):
        super().__init__()
        self.cnn      = CNNResidualSE(in_c, out_c)
        self.norm     = nn.LayerNorm(out_c)
        self.proj_in  = nn.Linear(out_c, out_c, bias=False)
        self.proj_out = nn.Linear(out_c, out_c, bias=False)
        self.n_dirs   = n_dirs
        if n_dirs == 4:
            self.ssm_r = Mamba(out_c, d_state=16, d_conv=4, expand=2)
            self.ssm_l = Mamba(out_c, d_state=16, d_conv=4, expand=2)
            self.ssm_u = Mamba(out_c, d_state=16, d_conv=4, expand=2)
            self.ssm_d = Mamba(out_c, d_state=16, d_conv=4, expand=2)
        else:
            self.ssm = Mamba(out_c, d_state=16, d_conv=4, expand=2)
        self.drop_path  = DropPath(drop_path)
        self.downsample = (None if no_downsample else
                           nn.Conv2d(out_c, out_c, 3, stride=2, padding=1, bias=False))
        # RAS: dynamic (D-RAS), static, or none - one module per block
        self.dynamic_ras = bool(use_ras and dynamic_ras)
        if not use_ras:
            self.ras = None
        elif dynamic_ras:
            self.ras = DynamicRAS(out_c)
        else:
            self.ras = RASPositionalEncoding(out_c)

    def _mamba_forward(self, x, pixel_sizes=None):
        B, C, H, W = x.shape
        seq        = x.flatten(2).transpose(1, 2)  
        seq        = self.norm(seq)
        seq        = self.proj_in(seq)
        # ── RAS: inject resolution-aware modulation before scanning ──
        dir_gates = None
        if self.ras is not None and pixel_sizes is not None:
            if self.dynamic_ras:
                seq, dir_gates = self.ras(seq, pixel_sizes, (H, W))
            else:
                seq = self.ras(seq, pixel_sizes)
        # ── 4-directional or 1-directional Mamba scan ────────────────
        if self.n_dirs == 4:
            # D-RAS directional gates (==1 at init -> original equal sum)
            if dir_gates is not None:
                gr = dir_gates[:, 0].view(B, 1, 1); gl = dir_gates[:, 1].view(B, 1, 1)
                gu = dir_gates[:, 2].view(B, 1, 1); gd = dir_gates[:, 3].view(B, 1, 1)
            else:
                gr = gl = gu = gd = 1.0
            y  = gr * self.ssm_r(seq)
            y += gl * self.ssm_l(seq.flip(1)).flip(1)
            # build seq_t from the norm+projected 'seq' (not raw x) so all 4 scanning directions operate on the same input distribution.
            seq_t = seq.reshape(B, H, W, C).transpose(1, 2).reshape(B, W * H, C)
            y_t   = self.ssm_u(seq_t)
            y    += gu * (y_t.reshape(B, W, H, C).transpose(1, 2).reshape(B, H * W, C))
            y_td  = self.ssm_d(seq_t.flip(1)).flip(1)
            y    += gd * (y_td.reshape(B, W, H, C).transpose(1, 2).reshape(B, H * W, C))
        else:
            y = self.ssm(seq)
        y = self.proj_out(y)
        return self.drop_path(y.transpose(1, 2).reshape(B, C, H, W))  

    def forward(self, x, pixel_sizes=None):
        h    = self.cnn(x)
        h    = h + self._mamba_forward(h, pixel_sizes=pixel_sizes)
        skip = h
        down = self.downsample(h) if self.downsample is not None else None
        return skip, down


class DPAFModule(nn.Module):
    def __init__(self, enc_c, dec_c, out_c):
        super().__init__()
        cat_c = enc_c + dec_c
        mid   = max(1, cat_c // 8)
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(cat_c, mid), nn.ReLU(inplace=True),
            nn.Linear(mid, cat_c), nn.Sigmoid())
        self.sa_conv  = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        self.proj_pre = nn.Sequential(
            nn.Conv2d(cat_c, out_c, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(out_c), nn.ReLU(inplace=True))
        self.norm  = nn.LayerNorm(out_c)
        self.mamba = Mamba(out_c, d_state=16, d_conv=4, expand=2)

    def forward(self, enc, dec):
        cat = torch.cat([enc, dec], dim=1)
        w_c = self.ca(cat).view(cat.shape[0], cat.shape[1], 1, 1)
        cat = cat * w_c
        mp  = cat.max(1, keepdim=True)[0]
        ap  = cat.mean(1, keepdim=True)
        w_s = torch.sigmoid(self.sa_conv(torch.cat([mp, ap], 1)))
        cat = cat * w_s
        feat = self.proj_pre(cat)
        B, C, H, W = feat.shape
        seq  = self.norm(feat.flatten(2).transpose(1, 2))
        seq  = self.mamba(seq)
        return feat + seq.transpose(1, 2).reshape(B, C, H, W)


class CDFRBottleneck(nn.Module):
    def __init__(self, in_c=320, num_domains=3):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(in_c, in_c, 3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(in_c), nn.ReLU(inplace=True))
        mid = 80
        self.shared_mlp = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(in_c, mid), nn.ReLU(inplace=True),
            nn.Linear(mid, mid))
        self.gates = nn.ModuleList([
            nn.Sequential(nn.Linear(mid, in_c), nn.Sigmoid())
            for _ in range(num_domains)])
        self.domain_cls  = nn.Linear(mid, num_domains)
        self.num_domains = num_domains

    def forward(self, x, domain_label=None, pixel_sizes=None):
        c      = self.refine(x)
        e      = self.shared_mlp(c)
        logits = self.domain_cls(e)
        if domain_label is not None:
            gate_weights = []
            for b in range(x.shape[0]):
                k = min(max(int(domain_label[b].item()), 0), self.num_domains - 1)
                gate_weights.append(self.gates[k](e[b:b + 1]))
            w = torch.cat(gate_weights, dim=0)
        else:
            w = sum(g(e) for g in self.gates) / self.num_domains
        w   = w.view(w.shape[0], w.shape[1], 1, 1)
        out = c * w + c
        return out, logits


class SegDecBlock(nn.Module):
    def __init__(self, in_c, skip_c, out_c, use_aux=False):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.mmaf = DPAFModule(skip_c, in_c, out_c)   # the name mmaf is part of the checkpoint keys
        self.cnn  = CNNResidualSE(out_c, out_c)
        self.norm = nn.LayerNorm(out_c)  
        self.ssm  = Mamba(out_c, d_state=16, d_conv=4, expand=2)
        self.aux  = nn.Conv2d(out_c, 1, 1) if use_aux else None

    def forward(self, x, skip):
        x    = self.up(x)
        out  = self.mmaf(skip, x)
        out  = self.cnn(out)
        B, C, H, W = out.shape
        seq  = self.norm(out.flatten(2).transpose(1, 2))   
        seq  = self.ssm(seq)
        out  = out + seq.transpose(1, 2).reshape(B, C, H, W)
        aux  = self.aux(out) if self.aux else None
        return out, aux

class LmkDecBlock(nn.Module):
    def __init__(self, in_c, skip_c, out_c, has_skip=True):
        super().__init__()
        self.up       = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.has_skip = has_skip
        in_ch         = (in_c + skip_c) if has_skip else in_c
        self.proj     = nn.Sequential(
            nn.Conv2d(in_ch, out_c, 1, bias=False),
            nn.InstanceNorm2d(out_c),       
            nn.ReLU(inplace=True))
        self.ssm       = Mamba(out_c, d_state=16, d_conv=4, expand=2)
        self.norm      = nn.LayerNorm(out_c)
        self.light_cnn = nn.Sequential(
            nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(out_c, affine=True),
            nn.ReLU(inplace=True))

    def forward(self, x, skip=None):
        x = self.up(x)
        if self.has_skip and skip is not None:
            x = torch.cat([x, skip], dim=1)
        x = self.proj(x)
        B, C, H, W = x.shape
        seq = self.norm(x.flatten(2).transpose(1, 2))
        seq = self.ssm(seq)
        x   = x + seq.transpose(1, 2).reshape(B, C, H, W)
        return self.light_cnn(x)


class DescentNet(nn.Module):
    """
    Input : (B, 1, 256, 256)  greyscale ultrasound

    Outputs (dict):
      mask          (B, 1, 256, 256)  sigmoid binary segmentation mask
      heatmaps_tp   (B, 4,  32,  32)  landmark heatmaps: PS1, PS2, FH1, FH2
      aux1          (B, 1,  16,  16)  deep auxiliary seg head
      aux2          (B, 1,  32,  32)  shallow auxiliary seg head
      domain_logits (B, 3)            CDFR domain classification logits

    landmark decoder terminates at ld3 (32×32) directly.
    Previously had ld2 (64×64) + ld1 (128×128) + hm_down strided conv  - 
    upsampling only to be downsampled back to 32×32. Removed entirely:
    saves ~4× compute, eliminates blurring through unnecessary up/down cycle.
    """
    def __init__(self, num_domains=3, drop_path=0.1, use_ras=True, dynamic_ras=True):
        super().__init__()

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1, bias=True),
            nn.InstanceNorm2d(32), nn.ReLU(inplace=True))

        # Encoder
        # Encoder - use_ras propagated so RAS is active when enabled
        self.enc1 = DualPathBlock( 32,  64, n_dirs=4, drop_path=drop_path, use_ras=use_ras, dynamic_ras=dynamic_ras)
        self.enc2 = DualPathBlock( 64, 128, n_dirs=4, drop_path=drop_path, use_ras=use_ras, dynamic_ras=dynamic_ras)
        self.enc3 = DualPathBlock(128, 256, n_dirs=1, drop_path=drop_path, use_ras=use_ras, dynamic_ras=dynamic_ras)
        self.enc4 = DualPathBlock(256, 320, n_dirs=1, drop_path=drop_path, no_downsample=True, use_ras=use_ras, dynamic_ras=dynamic_ras)

        # CDFR Bottleneck
        self.cdfr = CDFRBottleneck(in_c=320, num_domains=num_domains)

        # Seg Decoder
        self.sd4 = SegDecBlock(320, 320, 256, use_aux=True)
        self.sd3 = SegDecBlock(256, 256, 128, use_aux=True)
        self.sd2 = SegDecBlock(128, 128,  64, use_aux=False)
        self.sd1 = SegDecBlock( 64,  64,  64, use_aux=False)
        self.seg_up        = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.seg_skip_proj = nn.Conv2d(32, 32, 1, bias=False)
        self.seg_refine    = nn.Sequential(
            nn.Conv2d(64 + 32, 32, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(32), nn.ReLU(inplace=True))
        self.seg_head = nn.Sequential(nn.Conv2d(32, 1, 1), nn.Sigmoid())

        # Landmark Decoder
        # bot(8×8) → ld4(16×16) → ld3(32×32) → hm_tp head.
        # ld2, ld1, hm_down removed - wasted compute with no quality benefit.
        self.ld4   = LmkDecBlock(320, 320, 64, has_skip=True)  # 8→16, uses s4
        self.ld3   = LmkDecBlock( 64, 256, 64, has_skip=True)  # 16→32, uses s3
        self.hm_tp = nn.Conv2d(64, 4, 1)                        # head at 32×32

    def forward(self, x, domain_label=None, pixel_sizes=None):
        # Stem
        stem_feat = self.stem(x)                                   # (B, 32, 128, 128)
        # Encoder - pixel_sizes passed for RAS modulation
        s1, d1 = self.enc1(stem_feat, pixel_sizes=pixel_sizes)     # s1:(B,64,128)
        s2, d2 = self.enc2(d1,        pixel_sizes=pixel_sizes)     # s2:(B,128,64)
        s3, d3 = self.enc3(d2,        pixel_sizes=pixel_sizes)     # s3:(B,256,32)
        s4, _  = self.enc4(d3,        pixel_sizes=pixel_sizes)     # s4:(B,320,16,16)
        # CDFR Bottleneck
        bot, dom_logits = self.cdfr(s4, domain_label)
        # Seg Decoder
        fd4, aux1 = self.sd4(bot, s4)
        fd3, aux2 = self.sd3(fd4, s3)
        fd2, _    = self.sd2(fd3, s2)
        fd1, _    = self.sd1(fd2, s1)
        up256 = self.seg_up(fd1)
        sk    = F.interpolate(self.seg_skip_proj(stem_feat),
                               size=up256.shape[-2:], mode='bilinear', align_corners=False)
        mask  = self.seg_head(self.seg_refine(torch.cat([up256, sk], 1)))
        # Landmark Decoder
        ld4   = self.ld4(bot, s4)
        ld3   = self.ld3(ld4, s3)
        hm_tp = self.hm_tp(ld3)
        return {
            'mask':          mask,
            'heatmaps_tp':   hm_tp,
            'aux1':          aux1,
            'aux2':          aux2,
            'domain_logits': dom_logits,
        }

