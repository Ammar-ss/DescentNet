"""sota.py - all SOTA baselines (12 seg + 7 landmark + 5 joint) and their trainers."""
import os, math, copy, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from descentnet import config as SETTINGS
from descentnet.config import CFG, DEVICE
from descentnet.utils import move_batch
from descentnet.mamba_torch import Mamba   # mamba_ssm.Mamba on CUDA, plain PyTorch elsewhere
from descentnet.models import DropPath
from descentnet.metrics import seg_metrics_full
from descentnet.losses import soft_argmax, make_heatmap, wing_loss
from descentnet.data import make_loaders
from descentnet.engine import compute_loss_ablated, _eval_model, _atomic_save
# aliases used by the merged integration layers
_CFG = CFG; _DEVICE = DEVICE; _make_loaders = make_loaders
_cla = compute_loss_ablated; _eval_main = _eval_model

# constants some baselines expect
N_LMK=4; HM_SIZE=32; N_LMK_J=4; HM_SZ_J=32

# ============ SEG ============
SEG_SOTA_DIR='./runs/seg_sota'
SEG_EPOCHS=100;SEG_WARMUP=10;SEG_LR=1e-4;SEG_WD=1e-4;SEG_ACCUM=2;SEG_PATIENCE=15;SEG_EMA=0.999


SEG_EPOCHS   = CFG['EPOCHS']
SEG_WARMUP   = CFG['WARMUP']
SEG_LR       = CFG['LR']
SEG_WD       = CFG['WD']
SEG_ACCUM    = CFG['ACCUM']
SEG_PATIENCE = CFG['PATIENCE']
SEG_EMA      = CFG['EMA_DECAY']


def _seg_out(mask, B, device):
    return {
        'mask':          mask,
        'heatmaps_tp':   torch.zeros(B, 4, 32, 32, device=device),
        'aux1':          None,
        'aux2':          None,
        'domain_logits': torch.zeros(B, 3, device=device),
    }


def _conv_bn_relu(in_c, out_c, k=3, s=1, p=1, norm=nn.BatchNorm2d):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, k, s, p, bias=False),
        norm(out_c), nn.ReLU(inplace=True))


class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, norm=nn.BatchNorm2d):
        super().__init__()
        self.block = nn.Sequential(
            _conv_bn_relu(in_c,  out_c, norm=norm),
            _conv_bn_relu(out_c, out_c, norm=norm))
    def forward(self, x): return self.block(x)


class ResConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c,  out_c, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(out_c), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(out_c))
        self.skip = (nn.Conv2d(in_c, out_c, 1, bias=False)
                     if in_c != out_c else nn.Identity())
        self.act  = nn.LeakyReLU(0.01, inplace=True)
    def forward(self, x): return self.act(self.conv(x) + self.skip(x))


def _window_partition(x, ws):
    B, H, W, C = x.shape
    x = x.view(B, H//ws, ws, W//ws, ws, C)
    return x.permute(0,1,3,2,4,5).contiguous().view(-1, ws, ws, C)

def _window_reverse(wins, ws, H, W):
    B = int(wins.shape[0] / (H * W / ws / ws))
    x = wins.view(B, H//ws, W//ws, ws, ws, -1)
    return x.permute(0,1,3,2,4,5).contiguous().view(B, H, W, -1)


class WindowAttention(nn.Module):
    def __init__(self, dim, ws, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim; self.ws = ws; self.num_heads = num_heads
        head_dim   = dim // num_heads
        self.scale = head_dim ** -0.5
        self.rpb   = nn.Parameter(torch.zeros((2*ws-1)*(2*ws-1), num_heads))
        nn.init.trunc_normal_(self.rpb, std=.02)
        coords_h = torch.arange(ws); coords_w = torch.arange(ws)
        coords   = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'))
        coords_f = torch.flatten(coords, 1)
        rel      = coords_f[:, :, None] - coords_f[:, None, :]
        rel      = rel.permute(1,2,0).contiguous()
        rel[:,:,0] += ws-1; rel[:,:,1] += ws-1
        rel[:,:,0] *= 2*ws-1
        self.register_buffer('rel_idx', rel.sum(-1))
        self.qkv     = nn.Linear(dim, dim*3, bias=qkv_bias)
        self.proj    = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C//self.num_heads)
        q, k, v = qkv.permute(2,0,3,1,4).unbind(0)
        attn = (q @ k.transpose(-2,-1)) * self.scale
        rpb  = self.rpb[self.rel_idx.view(-1)].view(
            self.ws**2, self.ws**2, -1).permute(2,0,1).unsqueeze(0)
        attn = attn + rpb
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_//nW, nW, self.num_heads, N, N)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = self.attn_drop(F.softmax(attn, dim=-1))
        x = (attn @ v).transpose(1,2).reshape(B_, N, C)
        return self.proj_drop(self.proj(x))


class SwinBlock(nn.Module):
    def __init__(self, dim, num_heads, ws=8, shift=False, mlp_ratio=4., drop_path=0.1):
        super().__init__()
        self.ws    = ws; self.shift = shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = WindowAttention(dim, ws, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hid    = int(dim * mlp_ratio)
        self.mlp   = nn.Sequential(nn.Linear(dim, mlp_hid), nn.GELU(), nn.Linear(mlp_hid, dim))
        self.dp    = nn.Identity() if drop_path == 0. else _DropPathSimple(drop_path)

    def forward(self, x, H, W):
        B, L, C = x.shape
        xr = x.view(B, H, W, C)
        if self.shift:
            sw  = self.ws // 2
            xr  = torch.roll(xr, shifts=(-sw, -sw), dims=(1, 2))
            img_mask = torch.zeros(1, H, W, 1, device=x.device)
            slices_h = (slice(0,-self.ws), slice(-self.ws,-sw), slice(-sw,None))
            slices_w = (slice(0,-self.ws), slice(-self.ws,-sw), slice(-sw,None))
            cnt = 0
            for sh in slices_h:
                for sw_ in slices_w:
                    img_mask[:,sh,sw_,:] = cnt; cnt += 1
            # FIX: flatten each window to (nW, ws*ws) so the pairwise
            # attention mask broadcasts correctly (was (nW, ws, ws) -> 64-vs-8 crash)
            mask_wins = _window_partition(img_mask, self.ws).view(-1, self.ws * self.ws)
            attn_mask = mask_wins.unsqueeze(1) - mask_wins.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask!=0, -100.).masked_fill(attn_mask==0, 0.)
        else:
            attn_mask = None
        wins   = _window_partition(xr, self.ws)
        wins   = wins.view(-1, self.ws*self.ws, C)
        a_wins = self.attn(self.norm1(wins), mask=attn_mask)
        wins   = wins + self.dp(a_wins)
        xr     = _window_reverse(wins.view(-1, self.ws, self.ws, C), self.ws, H, W)
        if self.shift:
            sw = self.ws // 2
            xr = torch.roll(xr, shifts=(sw, sw), dims=(1, 2))
        x  = x + xr.view(B, L, C)
        x  = x + self.dp(self.mlp(self.norm2(x)))
        return x


class _DropPathSimple(nn.Module):
    def __init__(self, p): super().__init__(); self.p = p
    def forward(self, x):
        if not self.training or self.p == 0.: return x
        keep  = 1 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim-1)
        mask  = torch.rand(shape, device=x.device) < keep
        return x * mask.float() / keep


class PatchMerging(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm      = nn.LayerNorm(4*dim)
        self.reduction = nn.Linear(4*dim, 2*dim, bias=False)
    def forward(self, x, H, W):
        B, L, C = x.shape
        x = x.view(B, H, W, C)
        x0 = x[:,0::2,0::2,:]; x1 = x[:,1::2,0::2,:]
        x2 = x[:,0::2,1::2,:]; x3 = x[:,1::2,1::2,:]
        x  = torch.cat([x0,x1,x2,x3], dim=-1).view(B, -1, 4*C)
        return self.reduction(self.norm(x)), H//2, W//2


def _make_swin_stage(dim, depth, num_heads, ws=8, drop_path=0.1):
    return nn.ModuleList([
        SwinBlock(dim, num_heads, ws=ws, shift=(i%2==1), drop_path=drop_path)
        for i in range(depth)])


class UNet(nn.Module):
    def __init__(self, in_c=1, base=64):
        super().__init__()
        c = [base, base*2, base*4, base*8, base*16]
        self.enc1 = ConvBlock(in_c, c[0])
        self.enc2 = ConvBlock(c[0], c[1])
        self.enc3 = ConvBlock(c[1], c[2])
        self.enc4 = ConvBlock(c[2], c[3])
        self.bot  = ConvBlock(c[3], c[4])
        self.pool = nn.MaxPool2d(2)
        self.up4  = nn.ConvTranspose2d(c[4], c[3], 2, 2)
        self.dec4 = ConvBlock(c[4], c[3])
        self.up3  = nn.ConvTranspose2d(c[3], c[2], 2, 2)
        self.dec3 = ConvBlock(c[3], c[2])
        self.up2  = nn.ConvTranspose2d(c[2], c[1], 2, 2)
        self.dec2 = ConvBlock(c[2], c[1])
        self.up1  = nn.ConvTranspose2d(c[1], c[0], 2, 2)
        self.dec1 = ConvBlock(c[1], c[0])
        self.head = nn.Sequential(nn.Conv2d(c[0], 1, 1), nn.Sigmoid())

    def forward(self, x, domain_label=None, pixel_sizes=None):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b  = self.bot(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b),  e4], 1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return _seg_out(self.head(d1), x.shape[0], x.device)


class AttentionGate(nn.Module):
    def __init__(self, x_c, g_c, inter_c):
        super().__init__()
        self.Wx  = nn.Conv2d(x_c,    inter_c, 1, bias=False)
        self.Wg  = nn.Conv2d(g_c,    inter_c, 1, bias=False)
        self.psi = nn.Sequential(nn.Conv2d(inter_c, 1, 1, bias=True), nn.Sigmoid())
    def forward(self, x, g):
        g_up = F.interpolate(g, size=x.shape[-2:], mode='bilinear', align_corners=False)
        att  = self.psi(F.relu(self.Wx(x) + self.Wg(g_up), inplace=True))
        return x * att


class AttentionUNet(nn.Module):
    def __init__(self, in_c=1, base=64):
        super().__init__()
        c = [base, base*2, base*4, base*8, base*16]
        self.enc1 = ConvBlock(in_c, c[0]);  self.enc2 = ConvBlock(c[0], c[1])
        self.enc3 = ConvBlock(c[1], c[2]);  self.enc4 = ConvBlock(c[2], c[3])
        self.bot  = ConvBlock(c[3], c[4]);  self.pool = nn.MaxPool2d(2)
        self.up4  = nn.ConvTranspose2d(c[4], c[3], 2, 2)
        self.ag4  = AttentionGate(c[3], c[3], c[3]//2)
        self.dec4 = ConvBlock(c[4], c[3])
        self.up3  = nn.ConvTranspose2d(c[3], c[2], 2, 2)
        self.ag3  = AttentionGate(c[2], c[2], c[2]//2)
        self.dec3 = ConvBlock(c[3], c[2])
        self.up2  = nn.ConvTranspose2d(c[2], c[1], 2, 2)
        self.ag2  = AttentionGate(c[1], c[1], c[1]//2)
        self.dec2 = ConvBlock(c[2], c[1])
        self.up1  = nn.ConvTranspose2d(c[1], c[0], 2, 2)
        self.ag1  = AttentionGate(c[0], c[0], c[0]//2)
        self.dec1 = ConvBlock(c[1], c[0])
        self.head = nn.Sequential(nn.Conv2d(c[0], 1, 1), nn.Sigmoid())

    def forward(self, x, domain_label=None, pixel_sizes=None):
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2)); e4 = self.enc4(self.pool(e3))
        b  = self.bot(self.pool(e4))
        u4 = self.up4(b);  d4 = self.dec4(torch.cat([u4, self.ag4(e4, u4)], 1))
        u3 = self.up3(d4); d3 = self.dec3(torch.cat([u3, self.ag3(e3, u3)], 1))
        u2 = self.up2(d3); d2 = self.dec2(torch.cat([u2, self.ag2(e2, u2)], 1))
        u1 = self.up1(d2); d1 = self.dec1(torch.cat([u1, self.ag1(e1, u1)], 1))
        return _seg_out(self.head(d1), x.shape[0], x.device)


class ViTLayer(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., drop=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        mlp_dim    = int(dim * mlp_ratio)
        self.mlp   = nn.Sequential(
            nn.Linear(dim, mlp_dim), nn.GELU(), nn.Dropout(drop),
            nn.Linear(mlp_dim, dim), nn.Dropout(drop))
    def forward(self, x):
        xn = self.norm1(x); a, _ = self.attn(xn, xn, xn, need_weights=False)
        x  = x + a
        return x + self.mlp(self.norm2(x))


class TransUNet(nn.Module):
    def __init__(self, in_c=1, vit_dim=512, vit_layers=12, vit_heads=8):
        super().__init__()
        self.enc1 = nn.Sequential(_conv_bn_relu(in_c, 64), _conv_bn_relu(64, 64))
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), _conv_bn_relu(64,  128), _conv_bn_relu(128, 128))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), _conv_bn_relu(128, 256), _conv_bn_relu(256, 256))
        self.enc4 = nn.Sequential(nn.MaxPool2d(2), _conv_bn_relu(256, 512), _conv_bn_relu(512, 512))
        self.to_tokens   = nn.Conv2d(512, vit_dim, 1, bias=False)
        self.pos_emb     = nn.Parameter(torch.zeros(1, 256, vit_dim))
        nn.init.trunc_normal_(self.pos_emb, std=.02)
        self.vit         = nn.Sequential(*[ViTLayer(vit_dim, vit_heads) for _ in range(vit_layers)])
        self.norm_vit    = nn.LayerNorm(vit_dim)
        self.from_tokens = nn.Conv2d(vit_dim, 512, 1, bias=False)
        self.up4  = nn.ConvTranspose2d(512, 256, 2, 2)
        self.dec4 = ConvBlock(256 + 512, 256)  
        self.up3  = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec3 = ConvBlock(128 + 256, 128)  
        self.up2  = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec2 = ConvBlock(64  + 128, 64)   
        self.up1  = nn.ConvTranspose2d(64,  64, 2, 2)
        self.dec1 = ConvBlock(64  + 64,  64)  
        self.head = nn.Sequential(nn.Conv2d(64, 1, 1), nn.Sigmoid())

    def forward(self, x, domain_label=None, pixel_sizes=None):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        feat = F.max_pool2d(e4, 2)
        tok  = self.to_tokens(feat)
        B, C, H, W = tok.shape
        seq = tok.flatten(2).transpose(1, 2) + self.pos_emb[:, :H*W, :]
        seq = self.norm_vit(self.vit(seq))
        rec = self.from_tokens(seq.transpose(1,2).reshape(B, C, H, W))
        d4  = self.dec4(torch.cat([self.up4(rec), e4], 1))
        d3  = self.dec3(torch.cat([self.up3(d4),  e3], 1))
        d2  = self.dec2(torch.cat([self.up2(d3),  e2], 1))
        d1  = self.dec1(torch.cat([self.up1(d2),  e1], 1))
        return _seg_out(self.head(d1), B, x.device)


class SwinUNet(nn.Module):
    def __init__(self, in_c=1, embed=96, ws=8,
                 depths=(2,2,6,2), num_heads=(3,6,12,24)):
        super().__init__()
        self.patch_embed = nn.Sequential(
            nn.Conv2d(in_c, embed, 4, 4, 0, bias=False),
            nn.Flatten(2))
        self.norm_in = nn.LayerNorm(embed)
        dims = [embed * (2**i) for i in range(4)]   # [96,192,384,768]
        self.dims = dims
        self.ws   = ws

        # Encoder
        self.enc_stages = nn.ModuleList()
        self.merges     = nn.ModuleList()
        for i in range(4):
            self.enc_stages.append(_make_swin_stage(dims[i], depths[i], num_heads[i], ws))
            if i < 3:
                self.merges.append(PatchMerging(dims[i]))

        # Bottleneck
        self.bottleneck = _make_swin_stage(dims[3], 2, num_heads[3], ws)

        dec_in_dims = [dims[3]+dims[2], dims[2]+dims[1], dims[1]+dims[0], dims[0]]
        dec_out_dims = [dims[2], dims[1], dims[0], embed//2]
        self.dec_projs  = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(dec_in_dims[i]),
                          nn.Linear(dec_in_dims[i], dec_out_dims[i], bias=False))
            for i in range(4)])
        self.dec_stages = nn.ModuleList([
            _make_swin_stage(dec_out_dims[i], depths[3-i], num_heads[3-i], ws)
            for i in range(4)])

        # Final head: 128×128, embed//2=48 → upsample to 256×256
        self.head = nn.Sequential(
            nn.Linear(embed//2, 16), nn.GELU(),
            nn.Linear(16, 1))

    def _run_stage(self, x, H, W, stage):
        for blk in stage: x = blk(x, H, W)
        return x

    def forward(self, x, domain_label=None, pixel_sizes=None):
        B = x.shape[0]
        feat = self.patch_embed(x).transpose(1, 2)   # B, 4096, embed
        feat = self.norm_in(feat)
        H, W = 64, 64

        # Encoder
        skips = []   # (seq, H, W, dim) at each stage
        for i in range(4):
            feat = self._run_stage(feat, H, W, self.enc_stages[i])
            skips.append((feat, H, W))
            if i < 3:
                feat, H, W = self.merges[i](feat, H, W)

        feat = self._run_stage(feat, H, W, self.bottleneck)
        # After bottleneck: H=8, W=8, dims[3]=768

        for i in range(4):
            # Bilinear upsample: seq → spatial → upsample → seq
            C_curr = feat.shape[-1]
            f_s    = feat.transpose(1,2).reshape(B, C_curr, H, W)
            H2, W2 = H*2, W*2
            f_up   = F.interpolate(f_s, size=(H2, W2), mode='bilinear', align_corners=False)
            f_up   = f_up.flatten(2).transpose(1,2)   # B, H2*W2, C_curr

            if i < 3:
                # skips[2-i]: i=0→skips[2], i=1→skips[1], i=2→skips[0], i=3→skips[-1](==skips[3]).
                # Note: i=3 uses Python negative indexing which wraps to skips[3] - the bottleneck.
                # For i<3 this correctly uses earlier-stage skips in reverse order.
                skip_feat, sH, sW = skips[2-i]
                # Resize skip to match H2×W2 if needed (should already match)
                if sH != H2 or sW != W2:
                    skip_feat = skip_feat.transpose(1,2).reshape(B, skip_feat.shape[-1], sH, sW)
                    skip_feat = F.interpolate(skip_feat, size=(H2, W2),
                                              mode='bilinear', align_corners=False)
                    skip_feat = skip_feat.flatten(2).transpose(1,2)
                feat = torch.cat([f_up, skip_feat], dim=-1)    # B, H2*W2, C+skip
            else:
                feat = f_up    # final expansion, no skip

            feat = self.dec_projs[i](feat)    # project to dec_out_dims[i]
            H, W  = H2, W2
            feat  = self._run_stage(feat, H, W, self.dec_stages[i])

        # feat: B, 128*128, 48 - upsample to 256×256
        C_fin = feat.shape[-1]
        f_s   = feat.transpose(1,2).reshape(B, C_fin, H, W)
        f_s   = F.interpolate(f_s, size=(256, 256), mode='bilinear', align_corners=False)
        feat  = f_s.flatten(2).transpose(1,2)   # B, 65536, 48
        mask  = torch.sigmoid(self.head(feat)).reshape(B, 1, 256, 256)
        return _seg_out(mask, B, x.device)


class nnUNetStyle(nn.Module):
    def __init__(self, in_c=1):
        super().__init__()
        ch = [32, 64, 128, 256, 320, 320]
        self.enc  = nn.ModuleList([ResConvBlock(in_c if i==0 else ch[i-1], ch[i])
                                   for i in range(6)])
        self.pool = nn.MaxPool2d(2)
        self.dec  = nn.ModuleList()
        self.ups  = nn.ModuleList()
        for i in range(5, 0, -1):
            self.ups.append(nn.ConvTranspose2d(ch[i], ch[i-1], 2, 2))
            self.dec.append(ResConvBlock(ch[i-1]*2, ch[i-1]))
        self.ds_heads = nn.ModuleList([
            nn.Conv2d(ch[2], 1, 1),   
            nn.Conv2d(ch[1], 1, 1),   
            nn.Conv2d(ch[0], 1, 1),   
        ])
        self.head = nn.Sequential(nn.Conv2d(ch[0], 1, 1), nn.Sigmoid())

    def forward(self, x, domain_label=None, pixel_sizes=None):
        skips = []
        h = x
        for i, enc in enumerate(self.enc):
            h = enc(h); skips.append(h)
            if i < 5: h = self.pool(h)

        aux_outs = []
        for i, (up, dec) in enumerate(zip(self.ups, self.dec)):
            h = dec(torch.cat([up(h), skips[4-i]], 1))
            if i in (2, 3, 4):
                aux_outs.append(self.ds_heads[i-2](h))

        mask = self.head(h)
        B    = x.shape[0]
        aux1 = F.interpolate(aux_outs[0], size=(16,16), mode='bilinear', align_corners=False) if aux_outs else None
        aux2 = F.interpolate(aux_outs[1], size=(32,32),mode='bilinear', align_corners=False) if len(aux_outs) > 1 else None
        return {'mask': mask, 'heatmaps_tp': torch.zeros(B,4,32,32,device=x.device),
                'aux1': aux1, 'aux2': aux2,
                'domain_logits': torch.zeros(B,3,device=x.device)}


class CCTModule(nn.Module):
    def __init__(self, skip_dims, d_model=256, num_heads=8, num_layers=4,
                 max_spatial=32):
        super().__init__()
        self.d_model     = d_model
        self.max_spatial = max_spatial
        self.proj_in  = nn.ModuleList([nn.Linear(c, d_model) for c in skip_dims])
        self.proj_out = nn.ModuleList([nn.Linear(d_model, c) for c in skip_dims])
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=num_heads, dim_feedforward=d_model*4,dropout=0.1, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, skips):
        tokens       = []
        spatial_info = []    # (C, H_orig, W_orig, H_red, W_red)

        for i, s in enumerate(skips):
            B, C, H, W = s.shape
            if H > self.max_spatial or W > self.max_spatial:
                s_red = F.adaptive_avg_pool2d(s, (self.max_spatial, self.max_spatial))
                Hr, Wr = self.max_spatial, self.max_spatial
            else:
                s_red = s; Hr, Wr = H, W
            spatial_info.append((C, H, W, Hr, Wr))
            s_flat = s_red.flatten(2).transpose(1, 2)     # B, Hr*Wr, C
            tokens.append(self.proj_in[i](s_flat))        # B, Hr*Wr, d_model

        merged = self.transformer(torch.cat(tokens, dim=1))

        enhanced = []
        offset   = 0
        for i, (C, H, W, Hr, Wr) in enumerate(spatial_info):
            n   = Hr * Wr
            tok = merged[:, offset:offset+n, :]
            tok = self.proj_out[i](tok)                    # B, Hr*Wr, C
            # Upsample back to original skip resolution
            s_enh = tok.transpose(1,2).reshape(B, C, Hr, Wr)
            if Hr != H or Wr != W:
                s_enh = F.interpolate(s_enh, size=(H, W), mode='bilinear', align_corners=False)
            enhanced.append(s_enh)
            offset += n
        return enhanced


class UCTransNet(nn.Module):
    def __init__(self, in_c=1, base=64, d_model=256):
        super().__init__()
        c = [base, base*2, base*4, base*8, base*16]
        self.enc1 = ConvBlock(in_c, c[0]); self.enc2 = ConvBlock(c[0], c[1])
        self.enc3 = ConvBlock(c[1], c[2]); self.enc4 = ConvBlock(c[2], c[3])
        self.bot  = ConvBlock(c[3], c[4]); self.pool = nn.MaxPool2d(2)
        self.cct  = CCTModule(skip_dims=[c[0], c[1], c[2], c[3]],
                              d_model=d_model, max_spatial=32)
        self.up4  = nn.ConvTranspose2d(c[4], c[3], 2, 2)
        self.dec4 = ConvBlock(c[4], c[3])
        self.up3  = nn.ConvTranspose2d(c[3], c[2], 2, 2)
        self.dec3 = ConvBlock(c[3], c[2])
        self.up2  = nn.ConvTranspose2d(c[2], c[1], 2, 2)
        self.dec2 = ConvBlock(c[2], c[1])
        self.up1  = nn.ConvTranspose2d(c[1], c[0], 2, 2)
        self.dec1 = ConvBlock(c[1], c[0])
        self.head = nn.Sequential(nn.Conv2d(c[0], 1, 1), nn.Sigmoid())

    def forward(self, x, domain_label=None, pixel_sizes=None):
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2)); e4 = self.enc4(self.pool(e3))
        b  = self.bot(self.pool(e4))
        e1_e, e2_e, e3_e, e4_e = self.cct([e1, e2, e3, e4])
        d4 = self.dec4(torch.cat([self.up4(b),  e4_e], 1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3_e], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2_e], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1_e], 1))
        return _seg_out(self.head(d1), x.shape[0], x.device)


class SwinEncoder2D(nn.Module):
    def __init__(self, in_c=1, embed=48, ws=8, depths=(2,2,4,2), num_heads=(3,6,12,24)):
        super().__init__()
        dims = [embed * (2**i) for i in range(4)]
        self.patch_embed = nn.Sequential(nn.Conv2d(in_c, embed, 4, 4, 0, bias=False))
        self.norm_in  = nn.LayerNorm(embed)
        self.stages   = nn.ModuleList()
        self.merges   = nn.ModuleList()
        self.norms    = nn.ModuleList()
        for i in range(4):
            self.stages.append(_make_swin_stage(dims[i], depths[i], num_heads[i], ws))
            self.norms.append(nn.LayerNorm(dims[i]))
            if i < 3:
                self.merges.append(PatchMerging(dims[i]))
        self.dims = dims

    def forward(self, x):
        B = x.shape[0]
        feat = self.patch_embed(x)
        H, W = feat.shape[-2:]
        feat = feat.flatten(2).transpose(1, 2)
        feat = self.norm_in(feat)
        outs = []
        for i in range(4):
            for blk in self.stages[i]: feat = blk(feat, H, W)
            feat_norm = self.norms[i](feat)
            C = feat_norm.shape[-1]
            outs.append(feat_norm.transpose(1,2).reshape(B, C, H, W))
            if i < 3:
                feat, H, W = self.merges[i](feat, H, W)
        return outs


class SwinUNETR(nn.Module):
    def __init__(self, in_c=1, embed=48, ws=8):
        super().__init__()
        self.encoder = SwinEncoder2D(in_c, embed, ws)
        dims = self.encoder.dims
        self.dec4 = ResConvBlock(dims[3]+dims[2], dims[2])
        self.dec3 = ResConvBlock(dims[2]+dims[1], dims[1])
        self.dec2 = ResConvBlock(dims[1]+dims[0], dims[0])
        self.dec1 = ResConvBlock(dims[0]+in_c,    dims[0])
        self.head = nn.Sequential(nn.Conv2d(dims[0], 1, 1), nn.Sigmoid())
        self.stem_skip = nn.Sequential(nn.Conv2d(in_c, in_c, 3, 1, 1, bias=False),nn.InstanceNorm2d(in_c), nn.LeakyReLU(0.01, inplace=True))

    def forward(self, x, domain_label=None, pixel_sizes=None):
        B = x.shape[0]
        outs = self.encoder(x)
        f4, f3, f2, f1 = outs[3], outs[2], outs[1], outs[0]
        d = F.interpolate(f4, size=f3.shape[-2:], mode='bilinear', align_corners=False)
        d = self.dec4(torch.cat([d, f3], 1))
        d = F.interpolate(d, size=f2.shape[-2:], mode='bilinear', align_corners=False)
        d = self.dec3(torch.cat([d, f2], 1))
        d = F.interpolate(d, size=f1.shape[-2:], mode='bilinear', align_corners=False)
        d = self.dec2(torch.cat([d, f1], 1))
        d = F.interpolate(d, size=(256,256), mode='bilinear', align_corners=False)
        d = self.dec1(torch.cat([d, self.stem_skip(x)], 1))
        return _seg_out(self.head(d), B, x.device)


class EfficientSelfAttn(nn.Module):
    def __init__(self, dim, num_heads, sr_ratio=1):
        super().__init__()
        self.num_heads = num_heads
        head_dim  = dim // num_heads
        self.scale = head_dim ** -0.5
        self.q  = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, dim*2, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.sr   = (nn.Conv2d(dim, dim, sr_ratio, sr_ratio, 0, bias=False) if sr_ratio > 1 else None)
        self.norm = nn.LayerNorm(dim) if sr_ratio > 1 else None

    def forward(self, x, H, W):
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, C//self.num_heads).permute(0,2,1,3)
        if self.sr is not None:
            x_r = x.transpose(1,2).reshape(B, C, H, W)
            x_r = self.sr(x_r).flatten(2).transpose(1, 2)
            x_r = self.norm(x_r)
        else:
            x_r = x
        kv = self.kv(x_r).reshape(B,-1,2,self.num_heads,C//self.num_heads).permute(2,0,3,1,4)
        k, v = kv.unbind(0)
        attn = F.softmax((q @ k.transpose(-2,-1)) * self.scale, dim=-1)
        x = (attn @ v).transpose(1,2).reshape(B, N, C)
        return self.proj(x)


class MixFFN(nn.Module):
    def __init__(self, dim, mlp_ratio=4):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1  = nn.Linear(dim, hidden)
        self.dw   = nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden, bias=False)
        self.fc2  = nn.Linear(hidden, dim)
    def forward(self, x, H, W):
        B, N, C = x.shape
        x = self.fc1(x)
        x = x.transpose(1,2).reshape(B,-1,H,W)
        x = F.gelu(self.dw(x))
        x = x.flatten(2).transpose(1,2)
        return self.fc2(x)


class MiTBlock(nn.Module):
    def __init__(self, dim, num_heads, sr_ratio=1, mlp_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim); self.attn = EfficientSelfAttn(dim, num_heads, sr_ratio)
        self.norm2 = nn.LayerNorm(dim); self.ffn  = MixFFN(dim, mlp_ratio)
    def forward(self, x, H, W):
        x = x + self.attn(self.norm1(x), H, W)
        return x + self.ffn(self.norm2(x), H, W)


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c, out_c, patch_size=7, stride=4):
        super().__init__()
        pad = patch_size // 2
        self.proj = nn.Conv2d(in_c, out_c, patch_size, stride, pad, bias=False)
        self.norm = nn.LayerNorm(out_c)
    def forward(self, x):
        x = self.proj(x); H, W = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        return self.norm(x), H, W


class PSFHSNet(nn.Module):
    """SegFormer-B2 + boundary in the paper. A MiT-B2 encoder as in SegFormer (Xie et al., NeurIPS 2021) with a
    256-channel all-MLP decoder and an added boundary head whose map is added to the mask. Earlier versions of
    the code called it PSFHSNet. The class name and the key 'psfhsnet' stay because the released runs use them.
    """
    def __init__(self, in_c=1, decoder_dim=256):
        super().__init__()
        embed_dims = [64, 128, 320, 512]
        num_heads  = [1, 2, 5, 8]
        sr_ratios  = [8, 4, 2, 1]
        depths     = [3, 4, 6, 3]
        self.patch_embeds = nn.ModuleList([
            OverlapPatchEmbed(in_c if i==0 else embed_dims[i-1], embed_dims[i],
                              patch_size=7 if i==0 else 3, stride=4 if i==0 else 2)
            for i in range(4)])
        self.blocks = nn.ModuleList([
            nn.ModuleList([MiTBlock(embed_dims[i], num_heads[i], sr_ratios[i])
                           for _ in range(depths[i])]) for i in range(4)])
        self.norms  = nn.ModuleList([nn.LayerNorm(d) for d in embed_dims])
        self.linear_c = nn.ModuleList([nn.Linear(d, decoder_dim) for d in embed_dims])
        self.fuse   = nn.Sequential(nn.Conv2d(decoder_dim*4, decoder_dim, 1, bias=False),nn.BatchNorm2d(decoder_dim), nn.ReLU(inplace=True))
        self.head   = nn.Sequential(nn.Conv2d(decoder_dim, 1, 1), nn.Sigmoid())
        self.boundary = nn.Sequential(nn.Conv2d(decoder_dim, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),nn.Conv2d(64, 1, 1), nn.Sigmoid())

    def forward(self, x, domain_label=None, pixel_sizes=None):
        B = x.shape[0]; features = []; Hs = []; Ws = []
        for i in range(4):
            x_in = x if i == 0 else features[-1].transpose(1,2).reshape(B,-1,Hs[-1],Ws[-1])
            feat, H, W = self.patch_embeds[i](x_in)
            Hs.append(H); Ws.append(W)
            for blk in self.blocks[i]: feat = blk(feat, H, W)
            features.append(self.norms[i](feat))
        target_H, target_W = Hs[0], Ws[0]
        fused = []
        for i, feat in enumerate(features):
            H, W = Hs[i], Ws[i]
            f = self.linear_c[i](feat).transpose(1,2).reshape(B,-1,H,W)
            f = F.interpolate(f, size=(target_H, target_W), mode='bilinear', align_corners=False)
            fused.append(f)
        fused = self.fuse(torch.cat(fused, dim=1))
        mask  = F.interpolate(self.head(fused), size=(256,256), mode='bilinear', align_corners=False)
        bnd   = F.interpolate(self.boundary(fused), size=(256,256), mode='bilinear', align_corners=False)
        return _seg_out(torch.clamp(mask + 0.3*bnd, 0., 1.), B, x.device)


class _HSS2DBlock(nn.Module):
    """
    High-order SS2D block from H-VMUNet (Wu et al. 2025).

    First-order : 4-directional VSS scan aggregated by channel attention.
    Second-order: Hadamard product of the channel-attended output with
                  itself, approximating the quadratic Volterra kernel
                  described in the paper. A learned scalar gate α blends
                  first- and second-order terms.
    """
    def __init__(self, dim: int, drop_path: float = 0.1):
        super().__init__()
        self.norm      = nn.LayerNorm(dim)
        self.proj_in   = nn.Linear(dim, dim, bias=False)
        self.proj_out  = nn.Linear(dim, dim)
        # 4-directional first-order scans
        self.ssm_r = Mamba(dim, d_state=16, d_conv=4, expand=2)
        self.ssm_l = Mamba(dim, d_state=16, d_conv=4, expand=2)
        self.ssm_u = Mamba(dim, d_state=16, d_conv=4, expand=2)
        self.ssm_d = Mamba(dim, d_state=16, d_conv=4, expand=2)
        # Channel attention gate (squeeze-and-excitation style)
        self.ch_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dim, max(dim // 4, 1)), nn.GELU(),
            nn.Linear(max(dim // 4, 1), dim), nn.Sigmoid())
        # Second-order: projects the Hadamard term back to dim
        self.ho_proj = nn.Linear(dim, dim)
        # Learnable gate blending first and second order (init near 0)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.drop_path = DropPath(drop_path)
        # FFN
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # ── flatten spatial for SSM ──────────────────────────
        seq   = self.norm(x.flatten(2).transpose(1, 2))  # (B, H*W, C)
        seq   = self.proj_in(seq)

        # ── 4-direction first-order scan ─────────────────────
        y   = self.ssm_r(seq)
        y  += self.ssm_l(seq.flip(1)).flip(1)
        st  = seq.reshape(B, H, W, C).transpose(1, 2).reshape(B, W * H, C)
        yu  = self.ssm_u(st)
        y  += yu.reshape(B, W, H, C).transpose(1, 2).reshape(B, H * W, C)
        yd  = self.ssm_d(st.flip(1)).flip(1)
        y  += yd.reshape(B, W, H, C).transpose(1, 2).reshape(B, H * W, C)

        # ── channel attention ─────────────────────────────────
        y_map  = y.transpose(1, 2).reshape(B, C, H, W)
        gate   = self.ch_gate(y_map).unsqueeze(1)          # (B, 1, C)
        y_att  = y * gate                                   # (B, H*W, C)

        # ── second-order (Hadamard) term ──────────────────────
        y_ho   = self.ho_proj(y_att * y_att)                # element-wise square → quadratic kernel

        # ── blend first + second order ────────────────────────
        y_out  = y_att + torch.tanh(self.alpha) * y_ho      # α≈0 at init → identity
        y_out  = self.proj_out(y_out)

        out = x + self.drop_path(
            y_out.transpose(1, 2).reshape(B, C, H, W))

        # ── FFN ───────────────────────────────────────────────
        seq2 = out.flatten(2).transpose(1, 2)
        out  = out + self.drop_path(
            self.ffn(self.ffn_norm(seq2))
                .transpose(1, 2).reshape(B, C, H, W))
        return out


class HVMUNet(nn.Module):
    """
    H-VMUNet: High-order Vision Mamba UNet (Wu et al., Neurocomputing 2025).

    U-Net encoder-decoder with H-SS2D blocks at every scale. The high-order
    Hadamard term in each block captures non-linear feature interactions that
    standard first-order SSMs miss, improving boundary delineation in
    medical segmentation tasks.

    Input : (B, 1, 256, 256)
    Output: dict with sigmoid 'mask' (B, 1, 256, 256) and zero-filled
            auxiliary keys for API compatibility with compute_loss_ablated.
    """
    def __init__(self, in_c: int = 1,
                 dims: tuple = (32, 64, 128, 256),
                 drop_path: float = 0.1):
        super().__init__()
        d0, d1, d2, d3 = dims
        # Encoder stem + downsampling
        self.stem  = nn.Sequential(
            nn.Conv2d(in_c, d0, 7, stride=2, padding=3, bias=False),
            nn.InstanceNorm2d(d0), nn.GELU())
        self.down1 = nn.Conv2d(d0, d1, 3, stride=2, padding=1, bias=False)
        self.down2 = nn.Conv2d(d1, d2, 3, stride=2, padding=1, bias=False)
        self.down3 = nn.Conv2d(d2, d3, 3, stride=2, padding=1, bias=False)
        # H-SS2D blocks at each scale
        self.hss1  = _HSS2DBlock(d0, drop_path)
        self.hss2  = _HSS2DBlock(d1, drop_path)
        self.hss3  = _HSS2DBlock(d2, drop_path)
        self.hss4  = _HSS2DBlock(d3, drop_path)   # bottleneck
        # Decoder
        self.up3   = nn.ConvTranspose2d(d3, d2, 2, 2)
        self.dec3  = ResConvBlock(d2 * 2, d2)
        self.up2   = nn.ConvTranspose2d(d2, d1, 2, 2)
        self.dec2  = ResConvBlock(d1 * 2, d1)
        self.up1   = nn.ConvTranspose2d(d1, d0, 2, 2)
        self.dec1  = ResConvBlock(d0 * 2, d0)
        # Final upsample to 256 × 256
        self.up0   = nn.ConvTranspose2d(d0, d0 // 2, 2, 2)
        self.head  = nn.Sequential(
            nn.Conv2d(d0 // 2, d0 // 4, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(d0 // 4), nn.GELU(),
            nn.Conv2d(d0 // 4, 1, 1), nn.Sigmoid())

    def forward(self, x, domain_label=None, pixel_sizes=None):
        B = x.shape[0]
        # Encoder
        e1 = self.hss1(self.stem(x))                    # B, d0, 128, 128
        e2 = self.hss2(self.down1(e1))                  # B, d1,  64,  64
        e3 = self.hss3(self.down2(e2))                  # B, d2,  32,  32
        e4 = self.hss4(self.down3(e3))                  # B, d3,  16,  16
        # Decoder
        d  = self.dec3(torch.cat([self.up3(e4), e3], 1))
        d  = self.dec2(torch.cat([self.up2(d),  e2], 1))
        d  = self.dec1(torch.cat([self.up1(d),  e1], 1))
        mask = self.head(self.up0(d))                    # B, 1, 256, 256
        return _seg_out(mask, B, x.device)


class _ContextClusterSSM(nn.Module):
    """
    Context Clustering + SSM block from MC-SSM (Zhu et al. 2025).

    Step 1 - Context Clustering (CC):
        Tokens are softly assigned to K cluster centroids via cosine
        similarity. Each cluster representative is a weighted sum of its
        member tokens' values. Every token is then enriched by scattering
        its cluster representative back to it - injecting semantic context
        before the SSM scan.

    Step 2 - SSM scan on the context-enriched sequence (bi-directional).

    Centroids are learnable parameters; the clustering is differentiable
    end-to-end via soft assignment weights.
    """
    def __init__(self, dim: int, n_clusters: int = 8,
                 drop_path: float = 0.1):
        super().__init__()
        self.n_clusters = n_clusters
        self.norm       = nn.LayerNorm(dim)
        # Context clustering projections
        self.q_proj     = nn.Linear(dim, dim, bias=False)
        self.v_proj     = nn.Linear(dim, dim, bias=False)
        self.centroids  = nn.Parameter(torch.randn(1, n_clusters, dim) * 0.02)
        self.merge      = nn.Linear(dim, dim)
        # Bi-directional SSM
        self.ssm_fwd    = Mamba(dim, d_state=16, d_conv=4, expand=2)
        self.ssm_bwd    = Mamba(dim, d_state=16, d_conv=4, expand=2)
        self.proj_out   = nn.Linear(dim, dim)
        self.drop_path  = DropPath(drop_path)
        # FFN
        self.ffn_norm   = nn.LayerNorm(dim)
        self.ffn        = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        seq = self.norm(x.flatten(2).transpose(1, 2))   # (B, L, C)

        # ── Context Clustering ────────────────────────────────
        # FIX: eps in normalize prevents 0/0 -> NaN on all-zero tokens.
        q = F.normalize(self.q_proj(seq), dim=-1, eps=1e-6)   # (B, L, C)
        c = F.normalize(
            self.centroids.expand(B, -1, -1), dim=-1, eps=1e-6)  # (B, K, C)
        # cosine logits in [-1,1]; bound the temperature so softmax stays stable
        temp    = min(float(C) ** 0.5, 8.0)
        scores  = torch.einsum('blc,bkc->blk', q, c) * temp
        scores  = torch.nan_to_num(scores, nan=0.0, posinf=30.0, neginf=-30.0)
        weights = F.softmax(scores, dim=-1)              # (B, L, K)

        # Pool cluster representatives from value projections
        v    = self.v_proj(seq)                          # (B, L, C)
        reps = torch.einsum('blk,blc->bkc', weights, v) # (B, K, C)

        # Scatter cluster context back to each token
        ctx = torch.einsum('blk,bkc->blc', weights, reps)  # (B, L, C)
        seq = seq + self.merge(ctx)                      # context-enriched

        # ── Bi-directional SSM ────────────────────────────────
        y = self.ssm_fwd(seq) + self.ssm_bwd(seq.flip(1)).flip(1)
        y = self.proj_out(y)

        out = x + self.drop_path(
            y.transpose(1, 2).reshape(B, C, H, W))

        # ── FFN ───────────────────────────────────────────────
        seq2 = out.flatten(2).transpose(1, 2)
        out  = out + self.drop_path(
            self.ffn(self.ffn_norm(seq2))
                .transpose(1, 2).reshape(B, C, H, W))
        return out


class MCSSMNet(nn.Module):
    """
    MC-SSM: Merging Context Clustering with Visual State Space Models
    (Zhu et al., IEEE Trans. Med. Imaging 44(5) 2131-2142, 2025).

    Combines soft context clustering (K=8 semantic clusters) with
    bi-directional SSM scanning at every encoder scale. The clustering step
    enriches each spatial token with context from semantically similar
    neighbours before global SSM modelling, addressing the locality
    limitation of standard sequential SSM scans.

    Input : (B, 1, 256, 256)
    Output: dict with sigmoid 'mask' (B, 1, 256, 256).
    """
    def __init__(self, in_c: int = 1,
                 dims: tuple = (32, 64, 128, 256),
                 n_clusters: int = 8,
                 drop_path: float = 0.1):
        super().__init__()
        d0, d1, d2, d3 = dims
        # Encoder
        self.stem  = nn.Sequential(
            nn.Conv2d(in_c, d0, 7, stride=2, padding=3, bias=False),
            nn.InstanceNorm2d(d0), nn.GELU())
        self.down1 = nn.Conv2d(d0, d1, 3, stride=2, padding=1, bias=False)
        self.down2 = nn.Conv2d(d1, d2, 3, stride=2, padding=1, bias=False)
        self.down3 = nn.Conv2d(d2, d3, 3, stride=2, padding=1, bias=False)
        # CC-SSM blocks at each scale
        K = n_clusters
        self.cc1   = _ContextClusterSSM(d0, K, drop_path)
        self.cc2   = _ContextClusterSSM(d1, K, drop_path)
        self.cc3   = _ContextClusterSSM(d2, K, drop_path)
        self.cc4   = _ContextClusterSSM(d3, K, drop_path)   # bottleneck
        # Decoder
        self.up3   = nn.ConvTranspose2d(d3, d2, 2, 2)
        self.dec3  = ResConvBlock(d2 * 2, d2)
        self.up2   = nn.ConvTranspose2d(d2, d1, 2, 2)
        self.dec2  = ResConvBlock(d1 * 2, d1)
        self.up1   = nn.ConvTranspose2d(d1, d0, 2, 2)
        self.dec1  = ResConvBlock(d0 * 2, d0)
        self.up0   = nn.ConvTranspose2d(d0, d0 // 2, 2, 2)
        self.head  = nn.Sequential(
            nn.Conv2d(d0 // 2, d0 // 4, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(d0 // 4), nn.GELU(),
            nn.Conv2d(d0 // 4, 1, 1), nn.Sigmoid())

    def forward(self, x, domain_label=None, pixel_sizes=None):
        B = x.shape[0]
        e1 = self.cc1(self.stem(x))
        e2 = self.cc2(self.down1(e1))
        e3 = self.cc3(self.down2(e2))
        e4 = self.cc4(self.down3(e3))
        d  = self.dec3(torch.cat([self.up3(e4), e3], 1))
        d  = self.dec2(torch.cat([self.up2(d),  e2], 1))
        d  = self.dec1(torch.cat([self.up1(d),  e1], 1))
        return _seg_out(self.head(self.up0(d)), B, x.device)


class _VSSBlock(nn.Module):
    """
    Visual State Space (VSS) block: purely Mamba-based, no CNN branch.
    4-directional 2D selective scan (SS2D) with layer norm + residual
    + feed-forward network.  Contrast with DualPathBlock (DescentNet)
    which adds a CNN-SE branch to the same scan structure.
    """
    def __init__(self, dim: int, drop_path: float = 0.1):
        super().__init__()
        self.norm      = nn.LayerNorm(dim)
        self.proj_in   = nn.Linear(dim, dim, bias=False)
        self.proj_out  = nn.Linear(dim, dim)
        self.ssm_r = Mamba(dim, d_state=16, d_conv=4, expand=2)
        self.ssm_l = Mamba(dim, d_state=16, d_conv=4, expand=2)
        self.ssm_u = Mamba(dim, d_state=16, d_conv=4, expand=2)
        self.ssm_d = Mamba(dim, d_state=16, d_conv=4, expand=2)
        self.drop_path = DropPath(drop_path)
        self.ffn_norm  = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        seq = self.norm(x.flatten(2).transpose(1, 2))   # (B, HW, C)
        seq = self.proj_in(seq)
        y   = self.ssm_r(seq)
        y  += self.ssm_l(seq.flip(1)).flip(1)
        # build st from norm+projected 'seq' (not raw x),
        # so U/D scans see the same input distribution as L/R scans.
        st  = seq.reshape(B, H, W, C).transpose(1, 2).reshape(B, W * H, C)
        yu  = self.ssm_u(st)
        y  += yu.reshape(B, W, H, C).transpose(1, 2).reshape(B, H * W, C)
        yd  = self.ssm_d(st.flip(1)).flip(1)
        y  += yd.reshape(B, W, H, C).transpose(1, 2).reshape(B, H * W, C)
        y   = self.proj_out(y)
        out = x + self.drop_path(y.transpose(1, 2).reshape(B, C, H, W))
        seq2 = out.flatten(2).transpose(1, 2)
        return out + self.drop_path(
            self.ffn(self.ffn_norm(seq2)).transpose(1, 2).reshape(B, C, H, W))


class _VMPatchMerge(nn.Module):
    """2× spatial downsampling via pixel-unshuffling + linear projection."""
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.proj = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x0, x1 = x[:, :, 0::2, 0::2], x[:, :, 1::2, 0::2]
        x2, x3 = x[:, :, 0::2, 1::2], x[:, :, 1::2, 1::2]
        y = torch.cat([x0, x1, x2, x3], 1)          # (B, 4C, H/2, W/2)
        y = y.flatten(2).transpose(1, 2)              # (B, H/2*W/2, 4C)
        y = self.proj(self.norm(y))                   # (B, H/2*W/2, 2C)
        return y.transpose(1, 2).reshape(B, 2*C, H//2, W//2)


class _VMPatchExpand(nn.Module):
    """2× spatial upsampling via transposed conv."""
    def __init__(self, dim: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(dim, dim // 2, 2, 2, bias=False),
            nn.InstanceNorm2d(dim // 2), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(x)


class VMUNet(nn.Module):
    """
    VM-UNet: Vision Mamba UNet (Ruan et al. 2024).

    Pure Mamba encoder-decoder: no CNN convolutions anywhere in the
    main pathway.  Every feature transformation is a VSS block
    (4-directional 2-D selective scan).  Downsampling/upsampling via
    patch merging/expanding.

    Directly comparable to H-VMUNet (which adds a high-order Hadamard
    term to the same SS2D scan) and to DescentNet (which adds a
    parallel CNN-SE branch).

    dims=(32,64,128,256), depth=2 per stage → ~12 M params.
    """
    def __init__(self, in_c: int = 1,
                 dims: tuple = (32, 64, 128, 256),
                 depth: int = 2,
                 drop_path: float = 0.1):
        super().__init__()
        d0, d1, d2, d3 = dims
        # Patch embedding stem (4× downsample → 64×64 for 256 input)
        self.stem = nn.Sequential(
            nn.Conv2d(in_c, d0, 4, stride=4, bias=False),
            # LayerNorm([d0, 64, 64]) normalises over C×H×W simultaneously,
            # which is non-standard and breaks if input size changes. Use InstanceNorm2d
            # (normalises per-channel per-sample over H×W), matching vision model practice.
            nn.InstanceNorm2d(d0, affine=True))
        # Encoder VSS stages
        dpr = torch.linspace(0, drop_path, depth * 4).tolist()
        self.stage1  = nn.Sequential(*[_VSSBlock(d0, dpr[i])          for i in range(depth)])
        self.merge1  = _VMPatchMerge(d0)
        self.stage2  = nn.Sequential(*[_VSSBlock(d1, dpr[depth+i])    for i in range(depth)])
        self.merge2  = _VMPatchMerge(d1)
        self.stage3  = nn.Sequential(*[_VSSBlock(d2, dpr[depth*2+i])  for i in range(depth)])
        self.merge3  = _VMPatchMerge(d2)
        self.stage4  = nn.Sequential(*[_VSSBlock(d3, dpr[depth*3+i])  for i in range(depth)])  # bottleneck
        # Decoder VSS stages
        self.expand3 = _VMPatchExpand(d3)
        self.dec3    = nn.Sequential(_VSSBlock(d2 + d3//2, drop_path), _VSSBlock(d2 + d3//2, drop_path))
        self.norm3   = nn.LayerNorm(d2 + d3//2)
        self.proj3   = nn.Conv2d(d2 + d3//2, d2, 1, bias=False)
        self.expand2 = _VMPatchExpand(d2)
        self.dec2    = nn.Sequential(_VSSBlock(d1 + d2//2, drop_path), _VSSBlock(d1 + d2//2, drop_path))
        self.proj2   = nn.Conv2d(d1 + d2//2, d1, 1, bias=False)
        self.expand1 = _VMPatchExpand(d1)
        self.dec1    = nn.Sequential(_VSSBlock(d0 + d1//2, drop_path), _VSSBlock(d0 + d1//2, drop_path))
        self.proj1   = nn.Conv2d(d0 + d1//2, d0, 1, bias=False)
        # Final upsample 64→256
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(d0, d0 // 2, 4, 4, bias=False),
            nn.InstanceNorm2d(d0 // 2), nn.GELU())
        self.head = nn.Sequential(
            nn.Conv2d(d0 // 2, d0 // 4, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(d0 // 4), nn.GELU(),
            nn.Conv2d(d0 // 4, 1, 1), nn.Sigmoid())

    def forward(self, x, domain_label=None, pixel_sizes=None):
        B = x.shape[0]
        f = self.stem(x)                                      # B,d0,64,64
        e1 = self.stage1(f)                                   # B,d0,64,64
        e2 = self.stage2(self.merge1(e1))                     # B,d1,32,32
        e3 = self.stage3(self.merge2(e2))                     # B,d2,16,16
        e4 = self.stage4(self.merge3(e3))                     # B,d3,8,8
        d  = self.proj3(self.dec3(torch.cat([self.expand3(e4), e3], 1)))  # B,d2,16,16
        d  = self.proj2(self.dec2(torch.cat([self.expand2(d),  e2], 1)))  # B,d1,32,32
        d  = self.proj1(self.dec1(torch.cat([self.expand1(d),  e1], 1)))  # B,d0,64,64
        return _seg_out(self.head(self.final_up(d)), B, x.device)


class _OvlPatchEmbed(nn.Module):
    """Overlapping patch embedding (stride < patch_size for local continuity)."""
    def __init__(self, in_c: int, out_c: int,
                 patch: int, stride: int, pad: int):
        super().__init__()
        self.proj = nn.Conv2d(in_c, out_c, patch, stride, pad, bias=False)
        self.norm = nn.LayerNorm(out_c)

    def forward(self, x):
        x = self.proj(x)                                     # (B, C, H, W)
        B, C, H, W = x.shape
        x = self.norm(x.flatten(2).transpose(1, 2))          # (B, HW, C)
        return x, H, W


class _EfficientAttn(nn.Module):
    """
    Efficient self-attention with spatial-reduction ratio sr.
    K and V are spatially pooled by sr× before attention,
    reducing complexity from O(N²) to O(N·N/sr²).
    """
    def __init__(self, dim: int, heads: int,
                 sr: int, drop: float = 0.1):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.q     = nn.Linear(dim, dim)
        self.kv    = nn.Linear(dim, dim * 2)
        self.proj  = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(drop)
        self.sr    = sr
        if sr > 1:
            self.sr_conv = nn.Conv2d(dim, dim, sr, stride=sr, bias=False)
            self.sr_norm = nn.LayerNorm(dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        h = self.heads; d = C // h
        q = self.q(x).reshape(B, N, h, d).permute(0, 2, 1, 3)    # (B,h,N,d)
        if self.sr > 1:
            xs = x.transpose(1, 2).reshape(B, C, H, W)
            xs = self.sr_conv(xs).flatten(2).transpose(1, 2)       # (B,N/sr²,C)
            xs = self.sr_norm(xs)
        else:
            xs = x
        kv = self.kv(xs).reshape(B, -1, 2, h, d).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = F.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        attn = self.attn_drop(attn)
        out  = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class _MixFFN(nn.Module):
    """Mix-FFN: depth-wise conv encodes local positional information."""
    def __init__(self, dim: int, expand: int = 4, drop: float = 0.1):
        super().__init__()
        hid        = dim * expand
        self.fc1   = nn.Linear(dim, hid)
        self.dw    = nn.Conv2d(hid, hid, 3, 1, 1, groups=hid, bias=False)
        self.fc2   = nn.Linear(hid, dim)
        self.drop  = nn.Dropout(drop)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = F.gelu(self.fc1(x))
        x = self.dw(x.transpose(1, 2).reshape(B, -1, H, W)
                   ).flatten(2).transpose(1, 2)
        return self.drop(self.fc2(self.drop(x)))


class _MiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int,
                 sr: int, drop: float = 0.1,
                 drop_path: float = 0.0):
        super().__init__()
        self.norm1    = nn.LayerNorm(dim)
        self.attn     = _EfficientAttn(dim, heads, sr, drop)
        self.norm2    = nn.LayerNorm(dim)
        self.ffn      = _MixFFN(dim, drop=drop)
        self.dp       = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x, H, W):
        x = x + self.dp(self.attn(self.norm1(x), H, W))
        return x + self.dp(self.ffn(self.norm2(x), H, W))


class SegFormerB0(nn.Module):
    """
    SegFormer-B0 (Xie et al., NeurIPS 2021).

    Mix Transformer (MiT-B0) hierarchical encoder with 4 stages of
    overlapping patch embedding and efficient self-attention
    (sr_ratios 8→4→2→1).  No positional encoding (rotation/scale
    invariance from Mix-FFN depth-wise conv).

    All-MLP decoder: projects all 4 scale features to D=256,
    bilinearly upsamples to 1/4 resolution, concatenates, then
    1×1 conv + 4× bilinear → sigmoid mask.  No cross-attention.

    B0 scale: embed_dims=[32,64,160,256], total ≈3.7 M params.
    """
    def __init__(self, in_c: int = 1,
                 embed_dims: tuple = (32, 64, 160, 256),
                 sr_ratios: tuple  = (8, 4, 2, 1),
                 heads:     tuple  = (1, 2, 5, 8),
                 depths:    tuple  = (2, 2, 2, 2),
                 drop_path: float  = 0.1,
                 decoder_dim: int  = 256):
        super().__init__()
        total_depth = sum(depths)
        dpr = torch.linspace(0, drop_path, total_depth).tolist()
        idx = 0
        self.stages = nn.ModuleList()
        self.embeds = nn.ModuleList()
        for i, (d, h, sr, dp) in enumerate(zip(
                embed_dims, heads, sr_ratios, depths)):
            in_ch = in_c if i == 0 else embed_dims[i-1]
            patch  = 7 if i == 0 else 3
            stride = 4 if i == 0 else 2
            pad    = 3 if i == 0 else 1
            self.embeds.append(_OvlPatchEmbed(in_ch, d, patch, stride, pad))
            self.stages.append(nn.ModuleList([
                _MiTBlock(d, h, sr, drop=0.0, drop_path=dpr[idx + j])
                for j in range(dp)]))
            idx += dp
        self.norms = nn.ModuleList([nn.LayerNorm(d) for d in embed_dims])
        # All-MLP decoder
        self.dec_projs = nn.ModuleList([
            nn.Linear(d, decoder_dim) for d in embed_dims])
        self.dec_fuse  = nn.Sequential(
            nn.Conv2d(decoder_dim * len(embed_dims), decoder_dim, 1, bias=False),
            nn.BatchNorm2d(decoder_dim), nn.ReLU(inplace=True))
        self.head = nn.Sequential(
            nn.Conv2d(decoder_dim, decoder_dim // 4, 1, bias=False),
            nn.BatchNorm2d(decoder_dim // 4), nn.ReLU(inplace=True),
            nn.Conv2d(decoder_dim // 4, 1, 1), nn.Sigmoid())

    def forward(self, x, domain_label=None, pixel_sizes=None):
        B = x.shape[0]
        feats = []
        hw_list = []
        for embed, stage, norm in zip(self.embeds, self.stages, self.norms):
            x, H, W = embed(x)                   # tokens
            for blk in stage:
                x = blk(x, H, W)
            x = norm(x)
            # feats stores the normalised 2D feature map at this stage's resolution
            feats.append(x.transpose(1, 2).reshape(B, -1, H, W))
            hw_list.append((H, W))
            # Convert tokens back to 2D spatial tensor for the next OverlapPatchEmbed
            x = x.transpose(1, 2).reshape(B, -1, H, W)

        # MLP decoder: upsample all to 1/4 input resolution
        H0, W0 = hw_list[0]
        outs = []
        for i, (f, proj) in enumerate(zip(feats, self.dec_projs)):
            B, C, H, W = f.shape
            t = proj(f.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(B, -1, H, W)
            if (H, W) != (H0, W0):
                t = F.interpolate(t, size=(H0, W0),
                                   mode='bilinear', align_corners=False)
            outs.append(t)
        fused = self.dec_fuse(torch.cat(outs, 1))          # B, D, H0, W0
        mask  = F.interpolate(
            self.head(fused), size=(256, 256),
            mode='bilinear', align_corners=False)
        return _seg_out(mask, B, x.device)


SEG_SOTA_REGISTRY = [
    ('unet',       'U-Net (Ronneberger 2015)',              lambda: UNet()),
    ('attn_unet',  'Attention U-Net (Oktay 2018)',          lambda: AttentionUNet()),
    ('transunet',  'TransUNet-style (Chen 2021)',                  lambda: TransUNet()),
    ('swinunet',   'Swin-Unet-style (Cao ECCVW 2022)',                   lambda: SwinUNet()),
    ('nnunet',     'nnU-Net-style U-Net (Isensee 2021)',           lambda: nnUNetStyle()),
    ('uctransnet', 'UCTransNet-style (Wang 2022)',                 lambda: UCTransNet()),
    ('swinunetr',  'Swin UNETR-style (Hatamizadeh 2022)',           lambda: SwinUNETR()),
    ('psfhsnet',   'SegFormer-B2 + boundary (Xie NeurIPS 2021)',              lambda: PSFHSNet()),
    ('hvmunet',    'H-vmunet-style (Wu Neurocomp. 2025)',          lambda: HVMUNet()),  
    ('mcssm',      'MC-SSM-style (Zhu IEEE-TMI 2025)',             lambda: MCSSMNet()),  
    ('segformer',  'SegFormer-B0 (Xie NeurIPS 2021)',     lambda: SegFormerB0()), 
    ('vmunet',     'VM-UNet-style (Ruan 2025)',                 lambda: VMUNet()),  
]


@torch.no_grad()
def _seg_eval(m, te_ld):
    """FIX: takes explicit model arg (pass EMA model)."""
    m.eval()
    dice_buf, iou_buf, hd95_buf, bf1_buf = [], [], [], []
    for batch in te_ld:
        batch = move_batch(batch, DEVICE)
        if not batch['has_seg'].bool().any(): continue
        out = m(batch['image'], batch['domain'], batch['pixel_size']) 
        for b in range(batch['image'].size(0)):
            if not batch['has_seg'][b]: continue
            pm = out['mask'][b, 0].cpu().numpy() > 0.5
            gm = batch['mask'][b, 0].cpu().numpy() > 0.5
            sm = seg_metrics_full(pm, gm)
            dice_buf.append(sm['dice']); iou_buf.append(sm['iou'])
            hd95_buf.append(sm['hd95']); bf1_buf.append(sm['boundary_f1'])
    return {
        'dice': np.array(dice_buf), 'iou':  np.array(iou_buf),
        'hd95': np.array(hd95_buf), 'bf1':  np.array(bf1_buf)}


def _zero_seg_head_bias(model):
    """Zero the final 1-channel conv bias so sigmoid starts at 0.5 (equal
    fg/bg) instead of a random negative bias that collapses to all-background.
    Fixes UNet/AttnUNet/UCTransNet exact-0.0000 Dice under the shared LR."""
    last1 = None
    for mod in model.modules():
        if isinstance(mod, torch.nn.Conv2d) and mod.out_channels == 1 and mod.bias is not None:
            last1 = mod
    if last1 is not None:
        torch.nn.init.zeros_(last1.bias)
    return model


def _seg_train_eval(tag, label, model_fn, tr_ld, va_ld, te_ld):
    ckpt_path = os.path.join(SEG_SOTA_DIR, f'{tag}_best.pth')
    print(f'\n{"─"*65}')
    print(f'  {tag.upper()}: {label}')
    n_params = sum(p.numel() for p in model_fn().parameters() if p.requires_grad)
    print(f'  Params: {n_params/1e6:.2f}M')
    print(f'{"─"*65}')

    if os.path.exists(ckpt_path) and os.path.exists(ckpt_path + '.trained'):
        print('  ✓ Cached checkpoint found - loading EMA weights for eval')
        m  = model_fn().to(DEVICE)
        ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        state = ck.get('ema', ck['model'])
        m.load_state_dict(state, strict=False)
        return _seg_eval(m, te_ld), ck.get('best_val', float('nan'))

    m     = _zero_seg_head_bias(model_fn()).to(DEVICE)
    ema_m = copy.deepcopy(m)
    for p in ema_m.parameters(): p.requires_grad_(False)
    ema_m.eval()

    opt   = optim.AdamW(m.parameters(), lr=SEG_LR, weight_decay=SEG_WD)
    lam_f = lambda ep: (((ep+1)/SEG_WARMUP) if ep < SEG_WARMUP else
                        0.5*(1+math.cos(math.pi*(ep-SEG_WARMUP)/
                                        max(SEG_EPOCHS-SEG_WARMUP,1))))
    sched    = optim.lr_scheduler.LambdaLR(opt, lr_lambda=lam_f)
    best_val = float('inf'); no_improve = 0
    _last = ckpt_path.replace('_best.pth', '_last.pth'); _start = 1
    if os.path.exists(_last):   # continue an interrupted run (one Kaggle session is 12 hours)
        _lk = torch.load(_last, map_location=DEVICE, weights_only=False)
        m.load_state_dict(_lk['model'], strict=False)
        if _lk.get('ema') is not None: ema_m.load_state_dict(_lk['ema'], strict=False)
        if _lk.get('optimizer'): opt.load_state_dict(_lk['optimizer'])
        if _lk.get('scheduler'): sched.load_state_dict(_lk['scheduler'])
        _start = int(_lk.get('epoch', 0)) + 1
        best_val = float(_lk.get('best_val', best_val)); no_improve = int(_lk.get('no_improve', 0))
        print(f'  [resume] {tag}: from epoch {_start}')

    for epoch in range(1, SEG_EPOCHS+1):
        if epoch < _start:
            continue
        if no_improve >= SEG_PATIENCE:   # stopped early before an interruption
            break
        m.train(); opt.zero_grad()
        for step, batch in enumerate(tr_ld):
            batch = move_batch(batch, DEVICE)
            if not batch['has_seg'].bool().any(): continue
            out  = m(batch['image'], batch['domain'], batch['pixel_size']) 
            loss, _ = compute_loss_ablated(out, batch, lam_lmk=0., lam_dom=0.)
            (loss / SEG_ACCUM).backward()
            if (step+1) % SEG_ACCUM == 0 or (step+1) == len(tr_ld):
                if any(p.grad is not None for p in m.parameters()):
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
                    opt.step(); opt.zero_grad()
                    with torch.no_grad():
                        for p, ep in zip(m.parameters(), ema_m.parameters()):
                            ep.data.mul_(SEG_EMA).add_(p.data, alpha=1.-SEG_EMA)
                        # also copy BatchNorm running stats; without this the EMA model was
                        # evaluated with its initial BN statistics (BN baselines collapsed)
                        if not SETTINGS.STALE_BN:
                            for b_, eb_ in zip(m.buffers(), ema_m.buffers()):
                                eb_.copy_(b_)
        sched.step()

        ema_m.eval()
        va_losses = []
        with torch.no_grad():
            for batch in va_ld:
                batch = move_batch(batch, DEVICE)
                if not batch['has_seg'].bool().any(): continue
                # pixel_size must be passed for RAS - omission makes val loss
                # slightly lower than train loss (RAS inactive), biasing best-ckpt selection.
                out = ema_m(batch['image'], batch['domain'], batch['pixel_size'])
                _, ld = compute_loss_ablated(out, batch, lam_lmk=0., lam_dom=0.)
                va_losses.append(ld['seg'])
        va_t = float(np.mean(va_losses)) if va_losses else float('inf')

        if va_t < best_val:
            best_val   = va_t; no_improve = 0
            _atomic_save({'model': m.state_dict(), 'ema': ema_m.state_dict(),
                          'epoch': epoch, 'best_val': best_val}, ckpt_path)
        elif epoch > SEG_WARMUP:
            no_improve += 1
        _atomic_save({'model': m.state_dict(), 'ema': ema_m.state_dict(), 'optimizer': opt.state_dict(),
                      'scheduler': sched.state_dict(), 'epoch': epoch, 'best_val': best_val,
                      'no_improve': no_improve}, _last)
        if epoch % 5 == 0:
            print(f'  Ep {epoch:02d}/{SEG_EPOCHS}  va_seg={va_t:.4f}  'f'best={best_val:.4f}  patience={no_improve}/{SEG_PATIENCE}')
        if no_improve >= SEG_PATIENCE:
            print(f'  Early stop ep {epoch}'); break

    open(ckpt_path + '.trained', 'w').write('ok')   # training finished -> safe to reuse as cache
    # load EMA weights for final test eval
    ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    state = ck.get('ema', ck['model'])
    ema_m.load_state_dict(state, strict=False)
    return _seg_eval(ema_m, te_ld), best_val


seg_sota_results = {}


# ==========================================================================
# REPO INTEGRATION LAYER (seg SOTA)
# ==========================================================================
import os as _os

# tag -> factory, built from the proven registry
SEG_SOTA_MODELS = {tag: fn for (tag, label, fn) in SEG_SOTA_REGISTRY}
SEG_SOTA_LABELS = {tag: label for (tag, label, fn) in SEG_SOTA_REGISTRY}

def _set_seg_globals(cfg, save_dir):
    g = globals()
    g['SEG_EPOCHS']=cfg['EPOCHS']; g['SEG_WARMUP']=cfg['WARMUP']; g['SEG_LR']=cfg['LR']
    g['SEG_WD']=cfg['WD']; g['SEG_ACCUM']=cfg['ACCUM']; g['SEG_PATIENCE']=cfg['PATIENCE']
    g['SEG_EMA']=cfg['EMA_DECAY']; g['SEG_SOTA_DIR']=save_dir
    g['DEVICE']=_DEVICE; g['compute_loss_ablated']=_cla
    _os.makedirs(save_dir, exist_ok=True)

def train_sota_seg(tag, ctx, cfg, save_dir, resume=True):
    """Train one seg SOTA baseline on the canonical split; returns metrics."""
    _set_seg_globals(cfg, save_dir)
    tr, va, te = ctx['tr'], ctx['va'], ctx['te']
    filt = lambda S: [s for s in S if s['task'].get('has_segmentation')]
    tr_ld, va_ld, te_ld = _make_loaders(filt(tr), filt(va), filt(te), cfg['BATCH'])
    label = SEG_SOTA_LABELS.get(tag, tag)
    fn = SEG_SOTA_MODELS[tag]
    metrics, best_val = _seg_train_eval(tag, label, fn, tr_ld, va_ld, te_ld)
    out = {'tag': tag, 'best_val': float(best_val)}
    for k, v in (metrics.items() if isinstance(metrics, dict) else []):
        try:
            import numpy as _np
            arr=_np.asarray(v, dtype=float)
            out[k+'_mean']=float(arr.mean()) if arr.size else float('nan')
        except Exception: pass
    return out


# ============ LMK ============
LMK_SOTA_DIR='./runs/lmk_sota'
LMK_EPOCHS=100;LMK_WARMUP=10;LMK_LR=1e-4;LMK_WD=1e-4;LMK_ACCUM=2;LMK_PATIENCE=15;LMK_EMA=0.999


LMK_EPOCHS   = CFG['EPOCHS']
LMK_WARMUP   = CFG['WARMUP']
LMK_LR       = CFG['LR']
LMK_WD       = CFG['WD']
LMK_ACCUM    = CFG['ACCUM']
LMK_EMA_D    = CFG['EMA_DECAY']
LMK_PATIENCE = CFG['PATIENCE']
N_LMK        = 4
HM_SIZE      = 32


def _lmk_out(hm, B, device):
    return {
        'mask':          torch.zeros(B, 1, 256, 256, device=device),
        'heatmaps_tp':   hm,
        'aux1':          None,
        'aux2':          None,
        'domain_logits': torch.zeros(B, 3, device=device),
    }


class _ConvBNReLU(nn.Sequential):
    def __init__(self, in_c, out_c, k=3, s=1, p=1, groups=1):
        super().__init__(
            nn.Conv2d(in_c, out_c, k, s, p, groups=groups, bias=False),
            nn.BatchNorm2d(out_c), nn.ReLU(inplace=True))


class _ResBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            _ConvBNReLU(in_c, out_c),
            nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_c))
        self.skip = (nn.Conv2d(in_c, out_c, 1, bias=False)
                     if in_c != out_c else nn.Identity())
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x): return self.relu(self.conv(x) + self.skip(x))


class UNetHeatmap(nn.Module):
    def __init__(self, in_c=1, base=64, n_lmk=N_LMK):
        super().__init__()
        c = [base, base*2, base*4, base*8, base*16]
        self.enc1 = nn.Sequential(_ConvBNReLU(in_c, c[0]), _ConvBNReLU(c[0], c[0]))
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), _ConvBNReLU(c[0], c[1]), _ConvBNReLU(c[1], c[1]))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), _ConvBNReLU(c[1], c[2]), _ConvBNReLU(c[2], c[2]))
        self.enc4 = nn.Sequential(nn.MaxPool2d(2), _ConvBNReLU(c[2], c[3]), _ConvBNReLU(c[3], c[3]))
        self.bot  = nn.Sequential(nn.MaxPool2d(2), _ConvBNReLU(c[3], c[4]), _ConvBNReLU(c[4], c[4]))
        self.up4  = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec4 = nn.Sequential(_ConvBNReLU(c[4]+c[3], c[3]), _ConvBNReLU(c[3], c[3]))
        self.up3  = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec3 = nn.Sequential(_ConvBNReLU(c[3]+c[2], c[2]), _ConvBNReLU(c[2], c[2]))
        self.hm_proj = nn.Sequential(
            _ConvBNReLU(c[2], 128),
            nn.AdaptiveAvgPool2d((HM_SIZE, HM_SIZE)),
            _ConvBNReLU(128, 64))
        self.hm_head = nn.Conv2d(64, n_lmk, 1, bias=True)
        nn.init.normal_(self.hm_head.weight, std=0.01)
        nn.init.constant_(self.hm_head.bias, 0.)

    def forward(self, x, domain_label=None, pixel_sizes=None):
        B = x.shape[0]
        e1 = self.enc1(x); e2 = self.enc2(e1); e3 = self.enc3(e2)
        e4 = self.enc4(e3); b  = self.bot(e4)
        d4 = self.dec4(torch.cat([self.up4(b), e4], 1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        return _lmk_out(self.hm_head(self.hm_proj(d3)), B, x.device)


class _PHDBranch(nn.Module):
    def __init__(self, in_c, hm_c=128):
        super().__init__()
        self.feat      = nn.Sequential(_ConvBNReLU(in_c, hm_c), _ConvBNReLU(hm_c, hm_c), _ConvBNReLU(hm_c, hm_c))
        self.hm_head   = nn.Conv2d(hm_c, 1, 1, bias=True)
        self.disp_head = nn.Conv2d(hm_c, 2, 1, bias=True)
        self.var_head  = nn.Conv2d(hm_c, 1, 1, bias=True)
        nn.init.normal_(self.hm_head.weight, std=0.01); nn.init.constant_(self.hm_head.bias, 0.)
        nn.init.zeros_(self.disp_head.weight);          nn.init.zeros_(self.disp_head.bias)

    def forward(self, x):
        f = self.feat(x)
        hm = self.hm_head(f); disp = self.disp_head(f); var = self.var_head(f)
        disp_mag  = (disp.pow(2).sum(dim=1, keepdim=True) + 1e-6).sqrt()
        disp_gate = torch.sigmoid(-disp_mag)
        return hm + disp_gate


class PHDNet(nn.Module):
    def __init__(self, in_c=1, backbone_base=64, n_lmk=N_LMK):
        super().__init__()
        c = [backbone_base, backbone_base*2, backbone_base*4, backbone_base*8]
        self.stem   = nn.Sequential(_ConvBNReLU(in_c, c[0], k=7, s=2, p=3), nn.MaxPool2d(3, stride=2, padding=1))
        self.layer1 = nn.Sequential(_ResBlock(c[0], c[0]), _ResBlock(c[0], c[0]))
        self.layer2 = nn.Sequential(nn.MaxPool2d(2), _ResBlock(c[0], c[1]), _ResBlock(c[1], c[1]))
        self.layer3 = nn.Sequential(nn.MaxPool2d(2), _ResBlock(c[1], c[2]), _ResBlock(c[2], c[2]))
        self.layer4 = nn.Sequential(nn.MaxPool2d(2), _ResBlock(c[2], c[3]), _ResBlock(c[3], c[3]))
        fpn_c = 256
        self.lat4 = nn.Conv2d(c[3], fpn_c, 1, bias=False); self.lat3 = nn.Conv2d(c[2], fpn_c, 1, bias=False)
        self.lat2 = nn.Conv2d(c[1], fpn_c, 1, bias=False); self.lat1 = nn.Conv2d(c[0], fpn_c, 1, bias=False)
        self.fpn_smooth = nn.ModuleList([_ConvBNReLU(fpn_c, fpn_c) for _ in range(4)])
        self.agg      = _ConvBNReLU(fpn_c*4, fpn_c)
        self.branches = nn.ModuleList([_PHDBranch(fpn_c) for _ in range(n_lmk)])

    def _fpn(self, p1, p2, p3, p4):
        f4 = self.fpn_smooth[3](self.lat4(p4))
        f3 = self.fpn_smooth[2](self.lat3(p3) + F.interpolate(f4, size=p3.shape[-2:], mode='nearest'))
        f2 = self.fpn_smooth[1](self.lat2(p2) + F.interpolate(f3, size=p2.shape[-2:], mode='nearest'))
        f1 = self.fpn_smooth[0](self.lat1(p1) + F.interpolate(f2, size=p1.shape[-2:], mode='nearest'))
        feats = [F.adaptive_avg_pool2d(fi, (HM_SIZE, HM_SIZE)) for fi in [f1, f2, f3, f4]]
        return self.agg(torch.cat(feats, dim=1))

    def forward(self, x, domain_label=None, pixel_sizes=None):
        B  = x.shape[0]
        p1 = self.layer1(self.stem(x)); p2 = self.layer2(p1)
        p3 = self.layer3(p2);           p4 = self.layer4(p3)
        feat = self._fpn(p1, p2, p3, p4)
        hms  = [branch(feat) for branch in self.branches]
        return _lmk_out(torch.cat(hms, dim=1), B, x.device)


class _HRFusion(nn.Module):
    def __init__(self, branch_channels):
        super().__init__()
        n = len(branch_channels)
        self.fuse_layers = nn.ModuleList()
        for i in range(n):
            row = nn.ModuleList()
            for j in range(n):
                if i == j:
                    row.append(nn.Identity())
                elif j < i:
                    downs = []
                    for k in range(i - j):
                        in_c  = branch_channels[j]
                        out_c = branch_channels[i] if k == i-j-1 else branch_channels[j]
                        downs.append(nn.Sequential(
                            nn.Conv2d(in_c, out_c, 3, stride=2, padding=1, bias=False),
                            nn.BatchNorm2d(out_c),
                            nn.ReLU(inplace=True) if k < i-j-1 else nn.Identity()))
                    row.append(nn.Sequential(*downs))
                else:
                    row.append(nn.Sequential(
                        nn.Conv2d(branch_channels[j], branch_channels[i], 1, bias=False),
                        nn.BatchNorm2d(branch_channels[i])))
            self.fuse_layers.append(row)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, branches):
        fused = []
        for i in range(len(branches)):
            out = branches[i]
            for j in range(len(branches)):
                if i == j: continue
                contrib = self.fuse_layers[i][j](branches[j])
                if contrib.shape[-2:] != out.shape[-2:]:
                    contrib = F.interpolate(contrib, size=out.shape[-2:],
                                            mode='bilinear', align_corners=False)
                out = out + contrib
            fused.append(self.relu(out))
        return fused


class _HRBasicUnit(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x): return self.relu(self.block(x) + x)


class _HRStage(nn.Module):
    def __init__(self, branch_channels, n_blocks=4, n_fusions=1):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(*[_HRBasicUnit(c) for _ in range(n_blocks)])
            for c in branch_channels])
        self.fusions = nn.ModuleList([_HRFusion(branch_channels) for _ in range(n_fusions)])
    def forward(self, x_list):
        x_list = [branch(x) for branch, x in zip(self.branches, x_list)]
        for fuse in self.fusions: x_list = fuse(x_list)
        return x_list


class HRNetW32(nn.Module):
    def __init__(self, in_c=1, w=32, n_lmk=N_LMK):
        super().__init__()
        W = [w, w*2, w*4, w*8]
        self.stem    = nn.Sequential(_ConvBNReLU(in_c, 64, k=3, s=2, p=1), _ConvBNReLU(64, 64, k=3, s=2, p=1))
        self.trans0  = nn.Sequential(_ConvBNReLU(64, W[0], k=3, s=1, p=1))
        self.stage1  = nn.Sequential(*[_HRBasicUnit(W[0]) for _ in range(4)])
        self.trans1_new = nn.Sequential(nn.Conv2d(W[0], W[1], 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(W[1]), nn.ReLU(inplace=True))
        self.stage2  = _HRStage([W[0], W[1]], n_blocks=4, n_fusions=1)
        self.trans2_new = nn.Sequential(nn.Conv2d(W[1], W[2], 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(W[2]), nn.ReLU(inplace=True))
        self.stage3  = _HRStage([W[0], W[1], W[2]], n_blocks=4, n_fusions=4)
        self.trans3_new = nn.Sequential(nn.Conv2d(W[2], W[3], 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(W[3]), nn.ReLU(inplace=True))
        self.stage4  = _HRStage([W[0], W[1], W[2], W[3]], n_blocks=4, n_fusions=3)
        agg_in = sum(W)
        self.head = nn.Sequential(
            nn.Conv2d(agg_in, 256, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, 1, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((HM_SIZE, HM_SIZE)),
            nn.Conv2d(128, n_lmk, 1, bias=True))
        nn.init.normal_(self.head[-1].weight, std=0.01)
        nn.init.constant_(self.head[-1].bias, 0.)
        self.W = W

    def forward(self, x, domain_label=None, pixel_sizes=None):
        B  = x.shape[0]
        s  = self.stem(x); b0 = self.trans0(s); b0 = self.stage1(b0)
        b1 = self.trans1_new(b0); b0, b1 = self.stage2([b0, b1])
        b2 = self.trans2_new(b1); b0, b1, b2 = self.stage3([b0, b1, b2])
        b3 = self.trans3_new(b2); b0, b1, b2, b3 = self.stage4([b0, b1, b2, b3])
        H, W = b0.shape[-2:]
        agg  = torch.cat([b0,
                           F.interpolate(b1, (H,W), mode='bilinear', align_corners=False),
                           F.interpolate(b2, (H,W), mode='bilinear', align_corners=False),
                           F.interpolate(b3, (H,W), mode='bilinear', align_corners=False)], dim=1)
        return _lmk_out(self.head(agg), B, x.device)


class _DepthwiseSepConv(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.dw = nn.Sequential(nn.Conv2d(in_c, in_c, 3, stride, 1, groups=in_c, bias=False), nn.BatchNorm2d(in_c), nn.ReLU6(inplace=True))
        self.pw = nn.Sequential(nn.Conv2d(in_c, out_c, 1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU6(inplace=True))
    def forward(self, x): return self.pw(self.dw(x))


class _PositionalPrior(nn.Module):
    def __init__(self, n_lmk, prior_h=16, prior_w=16):
        super().__init__()
        prior = torch.zeros(1, n_lmk, prior_h, prior_w)
        ys = torch.linspace(-1,1,prior_h); xs = torch.linspace(-1,1,prior_w)
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')
        prior[0] = torch.exp(-(gx**2+gy**2)/(2*0.5**2)).unsqueeze(0).expand(n_lmk,-1,-1)
        self.prior = nn.Parameter(prior)
    def forward(self, feat):
        B, C, H, W = feat.shape
        p = F.interpolate(self.prior.expand(B,-1,-1,-1), size=(H,W), mode='bilinear', align_corners=False)
        return torch.cat([feat, p], dim=1)


class LUNetLmk(nn.Module):
    """Separable U-Net + prior in the paper. A U-Net of depthwise separable convolutions, like the local network
    of GU2Net (Zhu et al., MICCAI 2021), with a learned Gaussian position prior joined to the bottleneck.
    Earlier versions of the code called it LUNet-Lmk. The class name and the key 'lunet_lmk' stay because the
    released runs use them.
    """
    def __init__(self, in_c=1, base=32, n_lmk=N_LMK):
        super().__init__()
        c = [base, base*2, base*4, base*8, base*16]
        self.enc1 = nn.Sequential(_DepthwiseSepConv(in_c, c[0]),  _DepthwiseSepConv(c[0], c[0]))
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), _DepthwiseSepConv(c[0], c[1]), _DepthwiseSepConv(c[1], c[1]))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), _DepthwiseSepConv(c[1], c[2]), _DepthwiseSepConv(c[2], c[2]))
        self.enc4 = nn.Sequential(nn.MaxPool2d(2), _DepthwiseSepConv(c[2], c[3]), _DepthwiseSepConv(c[3], c[3]))
        self.bot  = nn.Sequential(nn.MaxPool2d(2), _DepthwiseSepConv(c[3], c[4]), _DepthwiseSepConv(c[4], c[4]))
        self.prior      = _PositionalPrior(n_lmk=n_lmk)
        self.prior_proj = nn.Sequential(nn.Conv2d(c[4]+n_lmk, c[4], 1, bias=False), nn.BatchNorm2d(c[4]), nn.ReLU(inplace=True))
        self.up4  = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec4 = nn.Sequential(_DepthwiseSepConv(c[4]+c[3], c[3]), _DepthwiseSepConv(c[3], c[3]))
        self.up3  = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec3 = nn.Sequential(_DepthwiseSepConv(c[3]+c[2], c[2]), _DepthwiseSepConv(c[2], c[2]))
        self.up2  = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec2 = nn.Sequential(_DepthwiseSepConv(c[2]+c[1], c[1]), _DepthwiseSepConv(c[1], c[1]))
        self.hm_s3 = nn.Conv2d(c[2], n_lmk, 1, bias=True)
        self.hm_s2 = nn.Conv2d(c[1], n_lmk, 1, bias=True)
        self.hm_w  = nn.Parameter(torch.tensor([0.4, 0.6]))
        for h in [self.hm_s3, self.hm_s2]:
            nn.init.normal_(h.weight, std=0.01); nn.init.constant_(h.bias, 0.)

    def forward(self, x, domain_label=None, pixel_sizes=None):
        B  = x.shape[0]
        e1 = self.enc1(x); e2 = self.enc2(e1); e3 = self.enc3(e2); e4 = self.enc4(e3)
        b  = self.prior_proj(self.prior(self.bot(e4)))
        d4 = self.dec4(torch.cat([self.up4(b), e4], 1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        hm3 = F.adaptive_avg_pool2d(self.hm_s3(d3), (HM_SIZE, HM_SIZE))
        hm2 = F.adaptive_avg_pool2d(self.hm_s2(d2), (HM_SIZE, HM_SIZE))
        w   = F.softmax(self.hm_w, dim=0)
        return _lmk_out(w[0]*hm3 + w[1]*hm2, B, x.device)


class SimCCLmk(nn.Module):
    """
    SimCC reframes landmark detection as two independent 1-D
    classification problems (x-bin and y-bin per landmark) rather
    than 2-D heatmap regression, eliminating quantisation error.
    split_ratio=2 → 512 bins per axis for a 256-px image.

    For training/eval API compatibility the output is a 32×32
    heatmap formed by the outer product of the soft x- and y-
    distributions (factored 2-D probability), compatible with the
    existing Wing+SSIM loss and soft-argmax evaluator.
    """
    def __init__(self, in_c: int = 1, base: int = 64,
                 n_lmk: int = N_LMK,
                 img_size: int = 256, split_ratio: int = 2):
        super().__init__()
        self.n_lmk  = n_lmk
        self.n_bins = img_size * split_ratio          # 512 bins per axis
        c = [base, base * 2, base * 4, base * 8]
        # ResNet-18-style encoder
        self.stem   = nn.Sequential(
            _conv_bn_relu(in_c, c[0], k=7, s=2, p=3),
            nn.MaxPool2d(3, stride=2, padding=1))
        self.layer1 = nn.Sequential(
            _conv_bn_relu(c[0], c[0]), _conv_bn_relu(c[0], c[0]))
        self.layer2 = nn.Sequential(
            nn.MaxPool2d(2),
            _conv_bn_relu(c[0], c[1]), _conv_bn_relu(c[1], c[1]))
        self.layer3 = nn.Sequential(
            nn.MaxPool2d(2),
            _conv_bn_relu(c[1], c[2]), _conv_bn_relu(c[2], c[2]))
        self.layer4 = nn.Sequential(
            nn.MaxPool2d(2),
            _conv_bn_relu(c[2], c[3]), _conv_bn_relu(c[3], c[3]))
        self.pool   = nn.AdaptiveAvgPool2d((4, 4))
        feat_dim    = c[3] * 4 * 4
        # SimCC coordinate classification heads
        self.head_x = nn.Linear(feat_dim, n_lmk * self.n_bins)
        self.head_y = nn.Linear(feat_dim, n_lmk * self.n_bins)
        nn.init.normal_(self.head_x.weight, std=0.01)
        nn.init.normal_(self.head_y.weight, std=0.01)
        nn.init.zeros_(self.head_x.bias)
        nn.init.zeros_(self.head_y.bias)

    def forward(self, x, domain_label=None, pixel_sizes=None):
        B = x.shape[0]
        f = self.pool(
            self.layer4(self.layer3(self.layer2(
                self.layer1(self.stem(x)))))).flatten(1)  # (B, feat_dim)
        lx = self.head_x(f).reshape(B, self.n_lmk, self.n_bins)
        ly = self.head_y(f).reshape(B, self.n_lmk, self.n_bins)
        # Soft distributions over bins
        px = F.softmax(lx, dim=-1)   # (B, n_lmk, n_bins)
        py = F.softmax(ly, dim=-1)
        # Resize to HM_SIZE via linear interpolation
        # sum the 512 bins into 32 (linear interpolation only sampled 2 of every 16 bins and lost the peak)
        px_hm = F.adaptive_avg_pool1d(px, HM_SIZE)                 # (B, n_lmk, 32)
        py_hm = F.adaptive_avg_pool1d(py, HM_SIZE)                 # (B, n_lmk, 32)
        # Outer product → factored 2-D heatmap  (B, n_lmk, H, W)
        # log-probabilities: the loss/evaluators softmax 'heatmaps_tp', which recovers py*px exactly
        hm = (torch.log(py_hm.clamp_min(1e-12)).unsqueeze(-1)
              + torch.log(px_hm.clamp_min(1e-12)).unsqueeze(-2))
        if SETTINGS.PROB_HEATMAPS:     # the earlier error: probabilities from sampled bins, which the loss softmaxes again
            px_hm = F.interpolate(px, size=HM_SIZE, mode='linear', align_corners=False)
            py_hm = F.interpolate(py, size=HM_SIZE, mode='linear', align_corners=False)
            hm = torch.einsum('bnh,bnw->bnhw', py_hm, px_hm)
        return _lmk_out(hm, B, x.device)


class _LmkViTBlock(nn.Module):
    """Plain ViT block (pre-norm, GELU FFN)."""
    def __init__(self, dim: int, heads: int,
                 mlp_ratio: float = 4.0, drop: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = nn.MultiheadAttention(
            dim, heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden     = int(dim * mlp_ratio)
        self.ffn   = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, dim), nn.Dropout(drop))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm1(x)
        a, _ = self.attn(xn, xn, xn, need_weights=False)
        x = x + a
        return x + self.ffn(self.norm2(x))


class ViTPoseLmk(nn.Module):
    """
    ViTPose-Ti (from scratch): plain ViT encoder (patch_size=16,
    embed_dim=192, depth=6, heads=6) with a 2-layer transposed-
    conv decoder that upsamples the 16×16 token grid to the
    32×32 landmark heatmap resolution.

    In the original ViTPose pre-trained weights on ImageNet give
    a large performance boost; here all weights are randomly
    initialised for a controlled from-scratch comparison.
    """
    def __init__(self, in_c: int = 1,
                 patch: int = 16, dim: int = 192,
                 depth: int = 6, heads: int = 6,
                 n_lmk: int = N_LMK, img_size: int = 256):
        super().__init__()
        self.patch         = patch
        self.n_side        = img_size // patch                   # 16
        n_tokens           = self.n_side ** 2                    # 256
        # Patch embedding
        self.patch_embed   = nn.Conv2d(
            in_c, dim, patch, stride=patch, bias=False)
        self.pos_embed     = nn.Parameter(
            torch.randn(1, n_tokens, dim) * 0.02)
        # Transformer
        drop_rates         = [0.1 * i / depth for i in range(depth)]
        self.blocks        = nn.ModuleList([
            _LmkViTBlock(dim, heads, drop=dr) for dr in drop_rates])
        self.norm          = nn.LayerNorm(dim)
        # Simple decoder: 16×16 → 32×32 → heatmap
        self.decoder       = nn.Sequential(
            nn.ConvTranspose2d(dim, 256, 2, 2),                  # 16→32
            nn.InstanceNorm2d(256), nn.GELU(),
            nn.Conv2d(256, 128, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(128), nn.GELU(),
            nn.Conv2d(128, n_lmk, 1, bias=True))
        nn.init.normal_(self.decoder[-1].weight, std=0.01)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, x, domain_label=None, pixel_sizes=None):
        B          = x.shape[0]
        tokens     = self.patch_embed(x)                         # B, dim, 16, 16
        seq        = tokens.flatten(2).transpose(1, 2)           # B, 256, dim
        seq        = seq + self.pos_embed
        for blk in self.blocks:
            seq    = blk(seq)
        seq        = self.norm(seq)                               # B, 256, dim
        feat_map   = seq.transpose(1, 2).reshape(
            B, -1, self.n_side, self.n_side)                     # B, dim, 16, 16
        hm         = self.decoder(feat_map)                      # B, n_lmk, 32, 32
        return _lmk_out(hm, B, x.device)


class _CrossAttnBlock(nn.Module):
    """
    Cross-attention: landmark tokens (Q) attend to spatial features (K/V).
    Followed by FFN.
    """
    def __init__(self, dim: int, heads: int, drop: float = 0.1):
        super().__init__()
        self.norm_q  = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn    = nn.MultiheadAttention(
            dim, heads, dropout=drop, batch_first=True)
        self.norm2   = nn.LayerNorm(dim)
        self.ffn     = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, tokens: torch.Tensor,
                feats: torch.Tensor) -> torch.Tensor:
        """
        tokens : (B, K, D)   - K landmark tokens
        feats  : (B, L, D)   - L spatial feature tokens
        """
        tq = self.norm_q(tokens)
        fk = self.norm_kv(feats)
        out, _ = self.attn(tq, fk, fk, need_weights=False)
        tokens  = tokens + out
        return  tokens + self.ffn(self.norm2(tokens))


class TokenPose(nn.Module):
    """
    TokenPose (Li et al., ICCV 2021) for fetal US landmark detection.

    Stage 1 - CNN backbone (ResNet-18-style) extracts multi-scale
              spatial features; the deepest scale is flattened into
              spatial tokens.

    Stage 2 - K=N_LMK learnable landmark tokens perform 4 rounds of
              cross-attention against the spatial tokens, accumulating
              task-relevant spatial context per landmark.

    Stage 3 - Each landmark token is decoded to (mu_x, mu_y) ∈ [0,1]
              via a linear head.  A differentiable Gaussian is rendered
              at the predicted coordinate to produce a 32×32 heatmap,
              fully compatible with the Wing-loss training pipeline.
    """
    def __init__(self, in_c: int = 1, base: int = 64,
                 token_dim: int = 256, heads: int = 8,
                 n_cross: int = 4, n_lmk: int = N_LMK,
                 hm_size: int = HM_SIZE, sigma: float = 1.5):
        super().__init__()
        self.n_lmk  = n_lmk
        self.hm_size = hm_size
        self.sigma  = sigma
        c = [base, base*2, base*4, base*8]
        # CNN backbone
        self.stem   = nn.Sequential(
            _conv_bn_relu(in_c, c[0], k=7, s=2, p=3),
            nn.MaxPool2d(3, stride=2, padding=1))
        self.layer1 = nn.Sequential(
            _conv_bn_relu(c[0], c[0]), _conv_bn_relu(c[0], c[0]))
        self.layer2 = nn.Sequential(
            nn.MaxPool2d(2), _conv_bn_relu(c[0], c[1]),
            _conv_bn_relu(c[1], c[1]))
        self.layer3 = nn.Sequential(
            nn.MaxPool2d(2), _conv_bn_relu(c[1], c[2]),
            _conv_bn_relu(c[2], c[2]))
        self.layer4 = nn.Sequential(
            nn.MaxPool2d(2), _conv_bn_relu(c[2], c[3]),
            _conv_bn_relu(c[3], c[3]))
        # Project CNN features to token_dim
        self.feat_proj = nn.Sequential(
            nn.Conv2d(c[3], token_dim, 1, bias=False),
            nn.LayerNorm([token_dim, 8, 8]))   # 256/2/2/2/2/2 = 8
        # Learnable landmark tokens
        self.lmk_tokens = nn.Parameter(
            torch.randn(1, n_lmk, token_dim) * 0.02)
        # Cross-attention layers
        self.cross_layers = nn.ModuleList([
            _CrossAttnBlock(token_dim, heads)
            for _ in range(n_cross)])
        self.token_norm = nn.LayerNorm(token_dim)
        # Coordinate regression head per token
        self.coord_head = nn.Linear(token_dim, 2)   # → (x, y) ∈ [0,1]
        nn.init.normal_(self.coord_head.weight, std=0.01)
        nn.init.constant_(self.coord_head.bias, 0.5)
        g = torch.arange(hm_size, dtype=torch.float32) / (hm_size - 1)
        gy, gx = torch.meshgrid(g, g, indexing='ij')
        self.register_buffer('grid_x', gx.unsqueeze(0).contiguous().clone())   # (1, H, W)
        self.register_buffer('grid_y', gy.unsqueeze(0).contiguous().clone())

    def _render_heatmaps(self, coords: torch.Tensor) -> torch.Tensor:
        """
        coords : (B, K, 2)  - (x, y) in [0,1]
        returns: (B, K, H, W) Gaussian heatmaps
        """
        B, K, _ = coords.shape
        mu_x = coords[:, :, 0].unsqueeze(-1).unsqueeze(-1)  # (B,K,1,1)
        mu_y = coords[:, :, 1].unsqueeze(-1).unsqueeze(-1)
        # grid_x/grid_y are stored as (1,H,W); add ONE dim -> (1,1,H,W)
        gx   = self.grid_x.unsqueeze(0)                      # (1,1,H,W)
        gy   = self.grid_y.unsqueeze(0)
        s    = self.sigma / self.hm_size
        # log-Gaussian: the loss/evaluators softmax 'heatmaps_tp', which gives the normalised Gaussian
        hm   = -((gx - mu_x)**2 + (gy - mu_y)**2) / (2 * s * s)
        if SETTINGS.PROB_HEATMAPS:     # the earlier error: a probability map, which the loss softmaxes again
            hm = torch.exp(hm)
        return hm   # (B, K, H, W)

    def forward(self, x, domain_label=None, pixel_sizes=None):
        B = x.shape[0]
        # CNN backbone
        f = self.layer4(self.layer3(self.layer2(
                self.layer1(self.stem(x)))))                  # B,c3,8,8
        f = self.feat_proj(f)                                 # B,D,8,8
        feat_seq = f.flatten(2).transpose(1, 2)               # B,64,D
        # Landmark tokens cross-attend to spatial features
        tokens = self.lmk_tokens.expand(B, -1, -1)           # B,K,D
        for layer in self.cross_layers:
            tokens = layer(tokens, feat_seq)
        tokens = self.token_norm(tokens)                      # B,K,D
        # Predict coordinates + render heatmaps
        coords = torch.sigmoid(self.coord_head(tokens))       # B,K,2
        hm     = self._render_heatmaps(coords)                # B,K,H,W
        return _lmk_out(hm, B, x.device)


def _lmk_loss(out, batch, lmk_lam=1.0):
    device = out['heatmaps_tp'].device
    has_tp = batch['has_lmk_tp'].bool()
    L      = torch.tensor(0.0, device=device)
    if not has_tp.any():
        return L, {}

    gt_tp  = batch['lmk_tp'][has_tp]
    hm_tp  = out['heatmaps_tp'][has_tp]
    valid  = batch['lmk_tp_valid'][has_tp]

    N_batch = hm_tp.shape[0]

    hm_prob = F.softmax(hm_tp.reshape(N_batch, N_LMK, -1), dim=-1).reshape_as(hm_tp)

    hm_gt = make_heatmap(gt_tp, H=HM_SIZE, W=HM_SIZE, sigma=1.5)
    hm_gt_flat = hm_gt.reshape(N_batch, N_LMK, -1)
    hm_gt      = (hm_gt_flat / hm_gt_flat.sum(dim=-1, keepdim=True).clamp(min=1e-8)).reshape_as(hm_gt)
    
    v_spatial = valid.unsqueeze(-1).unsqueeze(-1)
    n_valid   = (v_spatial.sum() * HM_SIZE * HM_SIZE).clamp(min=1e-5)
    hm_mse    = (F.mse_loss(hm_prob, hm_gt, reduction='none') * v_spatial).sum() / n_valid

    # Wing loss - uses raw logits for soft_argmax
    pred_c = soft_argmax(hm_tp) * (256.0 / HM_SIZE)
    wl_raw = wing_loss(pred_c, gt_tp)
    v_coord = valid.unsqueeze(-1)
    n_vc    = v_coord.sum().clamp(min=1e-5) * 2
    wing    = (wl_raw * v_coord).sum() / n_vc

    L = hm_mse + 0.1 * wing
    return lmk_lam * L, {'hm_mse': hm_mse.item(), 'wing': wing.item(), 'total': L.item()}


@torch.no_grad()
def _lmk_metrics_per_sample(out, batch):
    results  = {k: [] for k in ['mre_px','mre_mm','sdr_2mm','sdr_2p5','sdr_3mm','sdr_4mm']}
    per_lmk  = [[] for _ in range(N_LMK)]

    has_tp = batch['has_lmk_tp'].bool()
    if not has_tp.any(): return results, per_lmk

    gt_tp   = batch['lmk_tp'][has_tp].cpu().numpy()
    valid   = batch['lmk_tp_valid'][has_tp].cpu().numpy().astype(bool)
    hm      = out['heatmaps_tp'][has_tp]
    pred    = (soft_argmax(hm) * (256.0/HM_SIZE)).cpu().numpy()
    ps_vals = batch['pixel_size'][has_tp].cpu().numpy()

    for n in range(gt_tp.shape[0]):
        px_mm = float(ps_vals[n])  
        for k in range(N_LMK):
            if not valid[n, k]: continue
            err_px = float(np.linalg.norm(pred[n, k] - gt_tp[n, k]))
            err_mm = err_px * px_mm
            results['mre_px'].append(err_px)
            results['mre_mm'].append(err_mm)
            results['sdr_2mm'].append(err_mm <= 2.0)
            results['sdr_2p5'].append(err_mm <= 2.5)
            results['sdr_3mm'].append(err_mm <= 3.0)
            results['sdr_4mm'].append(err_mm <= 4.0)
            per_lmk[k].append(err_mm)

    return results, per_lmk


LMK_SOTA_REGISTRY = [
    ('unet_hm',   'U-Net heatmap regression (Payer MICCAI 2016)',  lambda: UNetHeatmap()),
    ('phdnet',    'PHD-Net-style (Schobs ISBI 2021)',            lambda: PHDNet()),
    ('hrnet_w32', 'HRNet-style (Sun 2019)',            lambda: HRNetW32()),
    ('lunet_lmk', 'Separable U-Net + prior (Zhu MICCAI 2021)',          lambda: LUNetLmk()),
    ('simcc',     'SimCC-style (Li ECCV 2022)',          lambda: SimCCLmk()),     
    ('vitpose',   'ViTPose-style (Xu NeurIPS 2022)',     lambda: ViTPoseLmk()),  
    ('tokenpose', 'TokenPose-style (Li ICCV 2021)',          lambda: TokenPose()), 
]


@torch.no_grad()
def _lmk_full_eval(m, te_ld):
    m.eval()
    all_mre = []; all_sdr2 = []; all_sdr2p5 = []
    all_sdr3 = []; all_sdr4 = []
    per_lmk_all = [[] for _ in range(N_LMK)]

    for batch in te_ld:
        batch = move_batch(batch, DEVICE)
        if not batch['has_lmk_tp'].bool().any(): continue
        out = m(batch['image'], batch['domain'], batch['pixel_size']) 
        metrics, per_lmk = _lmk_metrics_per_sample(out, batch)
        all_mre.extend(metrics['mre_mm'])
        all_sdr2.extend(metrics['sdr_2mm'])
        all_sdr2p5.extend(metrics['sdr_2p5'])
        all_sdr3.extend(metrics['sdr_3mm'])
        all_sdr4.extend(metrics['sdr_4mm'])
        for k in range(N_LMK):
            per_lmk_all[k].extend(per_lmk[k])

    mre_arr = np.array(all_mre)
    return {
        'mre_mm':      mre_arr,
        'sdr_2mm':     np.array(all_sdr2,  dtype=float),
        'sdr_2p5mm':   np.array(all_sdr2p5, dtype=float),
        'sdr_3mm':     np.array(all_sdr3,  dtype=float),
        'sdr_4mm':     np.array(all_sdr4,  dtype=float),
        'per_lmk_mre': [np.array(per_lmk_all[k]) for k in range(N_LMK)],
    }


def _lmk_train_eval(tag, label, model_fn, tr_ld, va_ld, te_ld):
    ckpt_path = os.path.join(LMK_SOTA_DIR, f'{tag}_best.pth')
    print(f'\n{"─"*65}')
    print(f'  {tag.upper()}: {label}')
    n_params = sum(p.numel() for p in model_fn().parameters() if p.requires_grad)
    print(f'  Params: {n_params/1e6:.2f}M')
    print(f'{"─"*65}')

    if os.path.exists(ckpt_path) and os.path.exists(ckpt_path + '.trained'):
        print('  ✓ Cached - loading EMA weights for eval')
        m  = model_fn().to(DEVICE)
        ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        # loadin EMA weights
        state = ck.get('ema', ck['model'])
        m.load_state_dict(state, strict=False)
        # using EMA model for eval
        return _lmk_full_eval(m, te_ld), ck.get('best_val', float('nan'))

    m     = model_fn().to(DEVICE)
    ema_m = copy.deepcopy(m)
    for p in ema_m.parameters(): p.requires_grad_(False)
    ema_m.eval()

    opt   = optim.AdamW(m.parameters(), lr=LMK_LR, weight_decay=LMK_WD)
    lam_f = lambda ep: (((ep+1)/LMK_WARMUP) if ep < LMK_WARMUP else
                        0.5*(1+math.cos(math.pi*(ep-LMK_WARMUP)/
                                        max(LMK_EPOCHS-LMK_WARMUP,1))))
    sched    = optim.lr_scheduler.LambdaLR(opt, lr_lambda=lam_f)
    best_val = float('inf'); no_improve = 0
    _last = ckpt_path.replace('_best.pth', '_last.pth'); _start = 1
    if os.path.exists(_last):   # continue an interrupted run (one Kaggle session is 12 hours)
        _lk = torch.load(_last, map_location=DEVICE, weights_only=False)
        m.load_state_dict(_lk['model'], strict=False)
        if _lk.get('ema') is not None: ema_m.load_state_dict(_lk['ema'], strict=False)
        if _lk.get('optimizer'): opt.load_state_dict(_lk['optimizer'])
        if _lk.get('scheduler'): sched.load_state_dict(_lk['scheduler'])
        _start = int(_lk.get('epoch', 0)) + 1
        best_val = float(_lk.get('best_val', best_val)); no_improve = int(_lk.get('no_improve', 0))
        print(f'  [resume] {tag}: from epoch {_start}')

    for epoch in range(1, LMK_EPOCHS+1):
        lmk_lam = min(1.0, 0.1 + (epoch / 15) * 0.9)
        if epoch < _start:
            continue
        if no_improve >= LMK_PATIENCE:   # stopped early before an interruption
            break

        m.train(); opt.zero_grad()
        for step, batch in enumerate(tr_ld):
            batch = move_batch(batch, DEVICE)
            if not batch['has_lmk_tp'].bool().any():
                if (step+1) % LMK_ACCUM == 0 or (step+1) == len(tr_ld):
                    if any(p.grad is not None for p in m.parameters()):
                        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
                        opt.step(); opt.zero_grad()
                continue
            out  = m(batch['image'], batch['domain'], batch['pixel_size'])  
            loss, _ = _lmk_loss(out, batch, lmk_lam=lmk_lam)
            (loss / LMK_ACCUM).backward()
            if (step+1) % LMK_ACCUM == 0 or (step+1) == len(tr_ld):
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
                opt.step(); opt.zero_grad()
                with torch.no_grad():
                    for p, ep in zip(m.parameters(), ema_m.parameters()):
                        ep.data.mul_(LMK_EMA_D).add_(p.data, alpha=1.-LMK_EMA_D)
                    # also copy BatchNorm running stats; without this the EMA model was
                    # evaluated with its initial BN statistics (BN baselines collapsed)
                    if not SETTINGS.STALE_BN:
                        for b_, eb_ in zip(m.buffers(), ema_m.buffers()):
                            eb_.copy_(b_)
        sched.step()

        ema_m.eval()
        va_mre_buf = []
        with torch.no_grad():
            for batch in va_ld:
                batch = move_batch(batch, DEVICE)
                if not batch['has_lmk_tp'].bool().any(): continue
                out = ema_m(batch['image'], batch['domain'], batch['pixel_size'])
                metrics, _ = _lmk_metrics_per_sample(out, batch)
                va_mre_buf.extend(metrics['mre_mm'])

        va_mre = float(np.mean(va_mre_buf)) if va_mre_buf else float('inf')
        if va_mre < best_val:
            best_val   = va_mre; no_improve = 0
            _atomic_save({'model': m.state_dict(), 'ema': ema_m.state_dict(),
                          'epoch': epoch, 'best_val': best_val}, ckpt_path)
        elif epoch > LMK_WARMUP:
            no_improve += 1
        _atomic_save({'model': m.state_dict(), 'ema': ema_m.state_dict(), 'optimizer': opt.state_dict(),
                      'scheduler': sched.state_dict(), 'epoch': epoch, 'best_val': best_val,
                      'no_improve': no_improve}, _last)
        if epoch % 5 == 0:
            print(f'  Ep {epoch:02d}/{LMK_EPOCHS}  va_MRE={va_mre:.2f}mm  '
                  f'best={best_val:.2f}mm  patience={no_improve}/{LMK_PATIENCE}')
        if no_improve >= LMK_PATIENCE:
            print(f'  Early stop ep {epoch}'); break

    open(ckpt_path + '.trained', 'w').write('ok')   # training finished -> safe to reuse as cache
    ck    = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    state = ck.get('ema', ck['model'])
    ema_m.load_state_dict(state, strict=False)
    return _lmk_full_eval(ema_m, te_ld), best_val


lmk_sota_results = {}


# ==========================================================================
# REPO INTEGRATION LAYER (lmk SOTA)
# ==========================================================================
import os as _os

# tag -> factory, built from the proven registry
LMK_SOTA_MODELS = {tag: fn for (tag, label, fn) in LMK_SOTA_REGISTRY}
LMK_SOTA_LABELS = {tag: label for (tag, label, fn) in LMK_SOTA_REGISTRY}

def _set_lmk_globals(cfg, save_dir):
    g = globals()
    g['LMK_EPOCHS']=cfg['EPOCHS']; g['LMK_WARMUP']=cfg['WARMUP']; g['LMK_LR']=cfg['LR']
    g['LMK_WD']=cfg['WD']; g['LMK_ACCUM']=cfg['ACCUM']; g['LMK_PATIENCE']=cfg['PATIENCE']
    g['LMK_EMA']=cfg['EMA_DECAY']; g['LMK_SOTA_DIR']=save_dir
    g['DEVICE']=_DEVICE; g['compute_loss_ablated']=_cla
    _os.makedirs(save_dir, exist_ok=True)

def train_sota_lmk(tag, ctx, cfg, save_dir, resume=True):
    """Train one lmk SOTA baseline on the canonical split; returns metrics."""
    _set_lmk_globals(cfg, save_dir)
    tr, va, te = ctx['tr'], ctx['va'], ctx['te']
    filt = lambda S: [s for s in S if s['task'].get('has_landmarks')]
    tr_ld, va_ld, te_ld = _make_loaders(filt(tr), filt(va), filt(te), cfg['BATCH'])
    label = LMK_SOTA_LABELS.get(tag, tag)
    fn = LMK_SOTA_MODELS[tag]
    metrics, best_val = _lmk_train_eval(tag, label, fn, tr_ld, va_ld, te_ld)
    out = {'tag': tag, 'best_val': float(best_val)}
    for k, v in (metrics.items() if isinstance(metrics, dict) else []):
        try:
            import numpy as _np
            arr=_np.asarray(v, dtype=float)
            out[k+'_mean']=float(arr.mean()) if arr.size else float('nan')
        except Exception: pass
    return out


# ============ JOINT ============
JOINT_SOTA_DIR='./runs/joint_sota'
JOINT_EPOCHS=100;JOINT_WARMUP=10;JOINT_LR=1e-4;JOINT_WD=1e-4;JOINT_ACCUM=2;JOINT_PATIENCE=15;JOINT_EMA=0.999


JOINT_EPOCHS   = CFG['EPOCHS']
JOINT_WARMUP   = CFG['WARMUP']
JOINT_LR       = CFG['LR']
JOINT_WD       = CFG['WD']
JOINT_ACCUM    = CFG['ACCUM']
JOINT_EMA_D    = CFG['EMA_DECAY']
JOINT_PATIENCE = CFG['PATIENCE']
N_LMK_J        = 4
HM_SZ_J        = 32

class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.clone()
    @staticmethod
    def backward(ctx, grad):  return -ctx.lam * grad, None

def grad_reverse(x, lam=1.0): return _GradReverse.apply(x, lam)


class _BNReLUConv(nn.Sequential):
    def __init__(self, in_c, out_c, k=3, s=1, p=1):
        super().__init__(
            nn.Conv2d(in_c, out_c, k, s, p, bias=False),
            nn.BatchNorm2d(out_c), nn.ReLU(inplace=True))

class _ResUnit(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c,c,3,1,1,bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
            nn.Conv2d(c,c,3,1,1,bias=False), nn.BatchNorm2d(c))
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x): return self.relu(self.block(x) + x)

class _ResStage(nn.Module):
    def __init__(self, in_c, out_c, n=2):
        super().__init__()
        self.proj  = (nn.Sequential(nn.Conv2d(in_c,out_c,1,bias=False), nn.BatchNorm2d(out_c))
                      if in_c != out_c else nn.Identity())
        self.units = nn.Sequential(*[_ResUnit(out_c) for _ in range(n)])
    def forward(self, x): return self.units(self.proj(x))


class _TransformerBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4., drop=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp   = nn.Sequential(
            nn.Linear(dim, int(dim*mlp_ratio)), nn.GELU(), nn.Dropout(drop),
            nn.Linear(int(dim*mlp_ratio), dim), nn.Dropout(drop))
    def forward(self, x):
        xn = self.norm1(x); a, _ = self.attn(xn, xn, xn, need_weights=False)
        x  = x + a; return x + self.mlp(self.norm2(x))


class _DTIModule(nn.Module):
    def __init__(self, seg_c, lmk_c, out_c):
        super().__init__()
        self.proj_s  = nn.Sequential(nn.Conv2d(seg_c, out_c, 1, bias=False), nn.InstanceNorm2d(out_c))
        self.proj_l  = nn.Sequential(nn.Conv2d(lmk_c, out_c, 1, bias=False), nn.InstanceNorm2d(out_c))
        self.cross_s = nn.MultiheadAttention(out_c, num_heads=4, dropout=0.1, batch_first=True)
        self.cross_l = nn.MultiheadAttention(out_c, num_heads=4, dropout=0.1, batch_first=True)
        self.gate_s  = nn.Sequential(nn.Conv2d(out_c*2, out_c, 1, bias=False), nn.Sigmoid())
        self.gate_l  = nn.Sequential(nn.Conv2d(out_c*2, out_c, 1, bias=False), nn.Sigmoid())
        self.out_s   = nn.Sequential(nn.Conv2d(out_c, seg_c, 1, bias=False), nn.InstanceNorm2d(seg_c), nn.ReLU(inplace=True))
        self.out_l   = nn.Sequential(nn.Conv2d(out_c, lmk_c, 1, bias=False), nn.InstanceNorm2d(lmk_c), nn.ReLU(inplace=True))
        self.norm_s  = nn.LayerNorm(out_c); self.norm_l = nn.LayerNorm(out_c)

    def forward(self, fs, fl):
        B, _, H, W = fs.shape
        ps = self.proj_s(fs); pl = self.proj_l(fl)
        qs = ps.flatten(2).transpose(1,2); ql = pl.flatten(2).transpose(1,2)
        qs_n = self.norm_s(qs); ql_n = self.norm_l(ql)
        cs, _ = self.cross_s(qs_n, ql_n, ql_n, need_weights=False)
        cl, _ = self.cross_l(ql_n, qs_n, qs_n, need_weights=False)
        cs = cs.transpose(1,2).reshape(B,-1,H,W)
        cl = cl.transpose(1,2).reshape(B,-1,H,W)
        gs = self.gate_s(torch.cat([ps,cs],dim=1))
        gl = self.gate_l(torch.cat([pl,cl],dim=1))
        return fs + self.out_s(ps + gs*cs), fl + self.out_l(pl + gl*cl)


class DTNet(nn.Module):
    def __init__(self, in_c=1, base=64, vit_dim=384,
                 vit_heads=6, vit_layers=3, n_lmk=N_LMK_J):  # lightened to fit 24GB
        super().__init__()
        c = [base, base*2, base*4, base*8]
        self.enc1 = nn.Sequential(_BNReLUConv(in_c,c[0]), _ResStage(c[0],c[0],n=1))
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), _ResStage(c[0],c[1]))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), _ResStage(c[1],c[2]))
        self.enc4 = nn.Sequential(nn.MaxPool2d(2), _ResStage(c[2],c[3]))
        self.to_tok  = nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(c[3],vit_dim,1,bias=False))
        self.pos_emb = nn.Parameter(torch.zeros(1,256,vit_dim))
        nn.init.trunc_normal_(self.pos_emb, std=.02)
        self.vit      = nn.Sequential(*[_TransformerBlock(vit_dim,vit_heads) for _ in range(vit_layers)])
        self.vit_norm = nn.LayerNorm(vit_dim)
        self.from_tok = nn.Conv2d(vit_dim, c[3], 1, bias=False)
        self.s_up4    = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.s_dec4   = nn.Sequential(_BNReLUConv(c[3]+c[2],c[2]), _ResStage(c[2],c[2],n=1))
        self.s_up3    = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.s_dec3   = nn.Sequential(_BNReLUConv(c[2]+c[1],c[1]), _ResStage(c[1],c[1],n=1))
        self.s_up2    = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.s_dec2   = nn.Sequential(_BNReLUConv(c[1]+c[0],c[0]), _ResStage(c[0],c[0],n=1))
        self.s_up1    = nn.Identity()   # the decoder already works at 256x256, so there is no further upsampling
        self.seg_head = nn.Sequential(nn.Conv2d(c[0],1,1), nn.Sigmoid())
        self.l_up4    = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.l_dec4   = nn.Sequential(_BNReLUConv(c[3]+c[2],c[2]), _ResStage(c[2],c[2],n=1))
        self.l_up3    = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.l_dec3   = nn.Sequential(_BNReLUConv(c[2]+c[1],c[1]), _ResStage(c[1],c[1],n=1))
        self.lmk_hm   = nn.Sequential(
            nn.AdaptiveAvgPool2d((HM_SZ_J,HM_SZ_J)),
            nn.Conv2d(c[1],64,3,1,1,bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64,n_lmk,1,bias=True))
        nn.init.normal_(self.lmk_hm[-1].weight, std=0.01)
        nn.init.constant_(self.lmk_hm[-1].bias, 0.)
        self.dti4 = _DTIModule(c[2],c[2],out_c=128)
        self.dti3 = _DTIModule(c[1],c[1],out_c=64)

    def forward(self, x, domain_label=None, pixel_sizes=None):
        B  = x.shape[0]
        e1 = self.enc1(x); e2 = self.enc2(e1); e3 = self.enc3(e2); e4 = self.enc4(e3)
        tok = self.to_tok(e4); B_,C_,H_,W_ = tok.shape
        seq = tok.flatten(2).transpose(1,2) + self.pos_emb[:,:H_*W_,:]
        seq = self.vit_norm(self.vit(seq))
        bot = self.from_tok(seq.transpose(1,2).reshape(B_,C_,H_,W_))
        bot_up = F.interpolate(bot, size=e4.shape[-2:], mode='bilinear', align_corners=False)
        sd4 = self.s_dec4(torch.cat([self.s_up4(bot_up),e3],1))
        ld4 = self.l_dec4(torch.cat([self.l_up4(bot_up),e3],1))
        sd4, ld4 = self.dti4(sd4, ld4)
        sd3 = self.s_dec3(torch.cat([self.s_up3(sd4),e2],1))
        ld3 = self.l_dec3(torch.cat([self.l_up3(ld4),e2],1))
        sd3, ld3 = self.dti3(sd3, ld3)
        sd2  = self.s_dec2(torch.cat([self.s_up2(sd3),e1],1))
        mask = self.seg_head(self.s_up1(sd2))
        hm   = self.lmk_hm(ld3)
        return {'mask':mask,'heatmaps_tp':hm,'aux1':None,'aux2':None,
                'domain_logits':torch.zeros(B,3,device=x.device)}


class _SkullEncoder(nn.Module):
    def __init__(self, in_c, base=32):
        super().__init__()
        c = [base,base*2,base*4,base*8]
        self.enc1 = nn.Sequential(_BNReLUConv(in_c,c[0]),  _ResUnit(c[0]))
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), _BNReLUConv(c[0],c[1]), _ResUnit(c[1]))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), _BNReLUConv(c[1],c[2]), _ResUnit(c[2]))
        self.enc4 = nn.Sequential(nn.MaxPool2d(2), _BNReLUConv(c[2],c[3]), _ResUnit(c[3]))
        self.bot  = nn.Sequential(nn.MaxPool2d(2), _BNReLUConv(c[3],c[3]*2), _ResUnit(c[3]*2))
        self.out_channels = c; self.bot_channels = c[3]*2
    def forward(self, x):
        e1=self.enc1(x); e2=self.enc2(e1); e3=self.enc3(e2); e4=self.enc4(e3)
        return e1,e2,e3,e4,self.bot(e4)

class _UDecoder(nn.Module):
    def __init__(self, bot_c, enc_cs, out_c=1):
        super().__init__()
        c = enc_cs
        self.up4=nn.ConvTranspose2d(bot_c,c[3],2,2); self.dec4=nn.Sequential(_BNReLUConv(c[3]*2,c[3]),_ResUnit(c[3]))
        self.up3=nn.ConvTranspose2d(c[3], c[2],2,2); self.dec3=nn.Sequential(_BNReLUConv(c[2]*2,c[2]),_ResUnit(c[2]))
        self.up2=nn.ConvTranspose2d(c[2], c[1],2,2); self.dec2=nn.Sequential(_BNReLUConv(c[1]*2,c[1]),_ResUnit(c[1]))
        self.up1=nn.ConvTranspose2d(c[1], c[0],2,2); self.dec1=nn.Sequential(_BNReLUConv(c[0]*2,c[0]),_ResUnit(c[0]))
        self.head=nn.Conv2d(c[0],out_c,1,bias=True)
    def forward(self, b, e4, e3, e2, e1):
        d4=self.dec4(torch.cat([self.up4(b),e4],1)); d3=self.dec3(torch.cat([self.up3(d4),e3],1))
        d2=self.dec2(torch.cat([self.up2(d3),e2],1)); d1=self.dec1(torch.cat([self.up1(d2),e1],1))
        return self.head(d1), d3

class _LmkCondNet(nn.Module):
    def __init__(self, in_c=2, base=32, n_lmk=N_LMK_J):
        super().__init__()
        c=[base,base*2,base*4,base*8]
        self.enc1=nn.Sequential(_BNReLUConv(in_c,c[0]),_ResUnit(c[0]))
        self.enc2=nn.Sequential(nn.MaxPool2d(2),_BNReLUConv(c[0],c[1]),_ResUnit(c[1]))
        self.enc3=nn.Sequential(nn.MaxPool2d(2),_BNReLUConv(c[1],c[2]),_ResUnit(c[2]))
        self.bot =nn.Sequential(nn.MaxPool2d(2),_BNReLUConv(c[2],c[3]),_ResUnit(c[3]))
        self.up3 =nn.ConvTranspose2d(c[3],c[2],2,2); self.d3=nn.Sequential(_BNReLUConv(c[2]*2,c[2]),_ResUnit(c[2]))
        self.up2 =nn.ConvTranspose2d(c[2],c[1],2,2); self.d2=nn.Sequential(_BNReLUConv(c[1]*2,c[1]),_ResUnit(c[1]))
        self.hm  =nn.Sequential(nn.AdaptiveAvgPool2d((HM_SZ_J,HM_SZ_J)),
                                 nn.Conv2d(c[1],64,3,1,1,bias=False),nn.BatchNorm2d(64),nn.ReLU(inplace=True),
                                 nn.Conv2d(64,n_lmk,1,bias=True))
        nn.init.normal_(self.hm[-1].weight,std=0.01); nn.init.constant_(self.hm[-1].bias,0.)
    def forward(self, x):
        e1=self.enc1(x); e2=self.enc2(e1); e3=self.enc3(e2); b=self.bot(e3)
        d3=self.d3(torch.cat([self.up3(b),e3],1)); d2=self.d2(torch.cat([self.up2(d3),e2],1))
        return self.hm(d2)

class _MaskRefineNet(nn.Module):
    def __init__(self, feat_c=64, n_lmk=N_LMK_J):
        super().__init__()
        self.hm_proj=nn.Sequential(nn.Conv2d(n_lmk,feat_c,3,1,1,bias=False),nn.BatchNorm2d(feat_c),nn.ReLU(inplace=True))
        self.refine =nn.Sequential(_BNReLUConv(feat_c*2,feat_c),_ResUnit(feat_c),nn.Conv2d(feat_c,1,1,bias=True))
    def forward(self, seg_feat, hm_logits, coarse_mask):
        H_f,W_f=seg_feat.shape[-2:]
        hm_up=F.interpolate(hm_logits,size=(H_f,W_f),mode='bilinear',align_corners=False)
        hp=self.hm_proj(torch.sigmoid(hm_up))
        delta=self.refine(torch.cat([seg_feat,hp],dim=1))
        delta_up=F.interpolate(delta,size=(256,256),mode='bilinear',align_corners=False)
        return torch.sigmoid(torch.logit(coarse_mask.clamp(1e-6,1-1e-6))+delta_up)

class SkullEngine(nn.Module):
    def __init__(self, in_c=1, base=32, n_lmk=N_LMK_J):
        super().__init__()
        self.s1_enc = _SkullEncoder(in_c=in_c, base=base)
        enc_cs      = self.s1_enc.out_channels
        bot_c       = self.s1_enc.bot_channels
        self.s1_dec = _UDecoder(bot_c, enc_cs, out_c=1)
        self.s2_lmk = _LmkCondNet(in_c=in_c + 1, base=base, n_lmk=n_lmk)
        self.s3_ref = _MaskRefineNet(feat_c=enc_cs[2], n_lmk=n_lmk)
        self.s1_aux = nn.Conv2d(enc_cs[2], 1, 1, bias=True)

    def forward(self, x, domain_label=None, pixel_sizes=None):
        B = x.shape[0]
        e1, e2, e3, e4, b = self.s1_enc(x)
        coarse_logit, d3  = self.s1_dec(b, e4, e3, e2, e1)
        coarse_mask        = torch.sigmoid(coarse_logit)
        aux_logit          = self.s1_aux(d3)              # raw logits - sigmoid applied by loss
        hm_logits          = self.s2_lmk(torch.cat([x, coarse_mask], dim=1))
        refined_mask       = self.s3_ref(d3, hm_logits, coarse_mask)
        aux1 = F.interpolate(aux_logit, size=(16, 16), mode='bilinear', align_corners=False)
        aux2 = F.interpolate(aux_logit, size=(32, 32), mode='bilinear', align_corners=False)
        return {'mask':          refined_mask,
                'heatmaps_tp':   hm_logits,
                'aux1':          aux1,
                'aux2':          aux2,
                'domain_logits': torch.zeros(B, 3, device=x.device),}

class DANNSharedEncoder(nn.Module):
    def __init__(self, in_c=1, base=64):
        super().__init__()
        c=[base,base*2,base*4,base*8]
        self.enc1=nn.Sequential(_BNReLUConv(in_c,c[0]),nn.MaxPool2d(2),_ResStage(c[0],c[0]))
        self.enc2=nn.Sequential(nn.MaxPool2d(2),_ResStage(c[0],c[1]))
        self.enc3=nn.Sequential(nn.MaxPool2d(2),_ResStage(c[1],c[2]))
        self.enc4=nn.Sequential(nn.MaxPool2d(2),_ResStage(c[2],c[3]))
        self.bot =nn.Sequential(nn.MaxPool2d(2),_BNReLUConv(c[3],c[3]),_ResUnit(c[3]))
        self.dims=c; self.bot_dim=c[3]
    def forward(self, x):
        e1=self.enc1(x); e2=self.enc2(e1); e3=self.enc3(e2); e4=self.enc4(e3)
        return e1,e2,e3,e4,self.bot(e4)

class _DANNSegDecoder(nn.Module):
    def __init__(self, bot_c, enc_dims):
        super().__init__()
        c=enc_dims
        self.up4=nn.ConvTranspose2d(bot_c,c[3],2,2); self.d4=nn.Sequential(_BNReLUConv(c[3]+c[3],c[3]),_ResUnit(c[3]))
        self.up3=nn.ConvTranspose2d(c[3], c[2],2,2); self.d3=nn.Sequential(_BNReLUConv(c[2]+c[2],c[2]),_ResUnit(c[2]))
        self.up2=nn.ConvTranspose2d(c[2], c[1],2,2); self.d2=nn.Sequential(_BNReLUConv(c[1]+c[1],c[1]),_ResUnit(c[1]))
        self.up1=nn.ConvTranspose2d(c[1], c[0],2,2); self.d1=nn.Sequential(_BNReLUConv(c[0]+c[0],c[0]),_ResUnit(c[0]))
        self.up0=nn.Upsample(scale_factor=2,mode='bilinear',align_corners=False)
        self.head=nn.Sequential(nn.Conv2d(c[0],1,1),nn.Sigmoid())
    def forward(self, b, e4, e3, e2, e1):
        d=self.d4(torch.cat([self.up4(b),e4],1)); d=self.d3(torch.cat([self.up3(d),e3],1))
        d=self.d2(torch.cat([self.up2(d),e2],1)); d=self.d1(torch.cat([self.up1(d),e1],1))
        return self.head(self.up0(d))

class _DANNLmkDecoder(nn.Module):
    def __init__(self, bot_c, enc_dims, n_lmk=N_LMK_J):
        super().__init__()
        c=enc_dims
        self.up4=nn.ConvTranspose2d(bot_c,c[3],2,2); self.d4=nn.Sequential(_BNReLUConv(c[3]+c[3],c[3]),_ResUnit(c[3]))
        self.up3=nn.ConvTranspose2d(c[3], c[2],2,2); self.d3=nn.Sequential(_BNReLUConv(c[2]+c[2],c[2]),_ResUnit(c[2]))
        self.hm=nn.Sequential(nn.AdaptiveAvgPool2d((HM_SZ_J,HM_SZ_J)),
                               nn.Conv2d(c[2],128,3,1,1,bias=False),nn.BatchNorm2d(128),nn.ReLU(inplace=True),
                               nn.Conv2d(128,n_lmk,1,bias=True))
        nn.init.normal_(self.hm[-1].weight,std=0.01); nn.init.constant_(self.hm[-1].bias,0.)
    def forward(self, b, e4, e3):
        d=self.d4(torch.cat([self.up4(b),e4],1)); d=self.d3(torch.cat([self.up3(d),e3],1))
        return self.hm(d)

class _DANNDomainClassifier(nn.Module):
    def __init__(self, bot_c, n_domains=3):
        super().__init__()
        self.net=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),
                               nn.Linear(bot_c,256),nn.ReLU(inplace=True),nn.Dropout(0.5),
                               nn.Linear(256,128),nn.ReLU(inplace=True),nn.Dropout(0.5),
                               nn.Linear(128,n_domains))
    def forward(self, feat, lam): return self.net(grad_reverse(feat,lam))

class DANN(nn.Module):
    def __init__(self, in_c=1, base=64, n_domains=3, n_lmk=N_LMK_J):
        super().__init__()
        self.encoder=DANNSharedEncoder(in_c=in_c,base=base)
        self.seg_dec=_DANNSegDecoder(self.encoder.bot_dim, self.encoder.dims)
        self.lmk_dec=_DANNLmkDecoder(self.encoder.bot_dim, self.encoder.dims, n_lmk=n_lmk)
        self.dom_cls=_DANNDomainClassifier(self.encoder.bot_dim, n_domains)

    def forward(self, x, domain_label=None, pixel_sizes=None, lam_grl=1.0):
        B=x.shape[0]
        e1,e2,e3,e4,b=self.encoder(x)
        mask=self.seg_dec(b,e4,e3,e2,e1)
        hm  =self.lmk_dec(b,e4,e3)
        dom =self.dom_cls(b,lam_grl)
        return {'mask':mask,'heatmaps_tp':hm,'aux1':None,'aux2':None,'domain_logits':dom}


def _dann_lam(epoch, total_epochs):
    p = float(epoch)/float(max(total_epochs,1))
    # original formula gives negative values near p=0 (epoch=0 → lam=-0,
    # early epochs → negative), which inverts the gradient reversal layer and actively
    # harms domain adaptation during warmup. Clamp to [0, 1].
    return max(0.0, 2.0/(1.0+math.exp(-10.0*p))-1.0)


def _joint_loss(out, batch, lmk_lam=1.0, dom_lam=0.05):
    return compute_loss_ablated(out, batch, lam_aux=0.3, lam_lmk=lmk_lam, lam_dom=dom_lam)


class HardShareMTL(nn.Module):
    """
    Hardest multi-task baseline: encoder weights are fully shared,
    then each task gets its own independent decoder with no
    feature exchange between tasks.  If your model does not
    outperform this, the cross-task interaction modules add no
    value.
    """
    def __init__(self, in_c: int = 1, base: int = 64,
                 n_lmk: int = N_LMK_J):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        # ── Shared encoder ────────────────────────────────────
        self.enc1 = nn.Sequential(
            _BNReLUConv(in_c, c[0]), _ResUnit(c[0]))
        self.enc2 = nn.Sequential(
            nn.MaxPool2d(2), _ResStage(c[0], c[1]))
        self.enc3 = nn.Sequential(
            nn.MaxPool2d(2), _ResStage(c[1], c[2]))
        self.enc4 = nn.Sequential(
            nn.MaxPool2d(2), _ResStage(c[2], c[3]))
        self.bot  = nn.Sequential(
            nn.MaxPool2d(2),
            _BNReLUConv(c[3], c[3] * 2), _ResUnit(c[3] * 2))
        # ── Seg decoder ───────────────────────────────────────
        self.s_up4  = nn.ConvTranspose2d(c[3]*2, c[3], 2, 2)
        self.s_dec4 = nn.Sequential(_BNReLUConv(c[3]*2, c[3]), _ResUnit(c[3]))
        self.s_up3  = nn.ConvTranspose2d(c[3], c[2], 2, 2)
        self.s_dec3 = nn.Sequential(_BNReLUConv(c[2]*2, c[2]), _ResUnit(c[2]))
        self.s_up2  = nn.ConvTranspose2d(c[2], c[1], 2, 2)
        self.s_dec2 = nn.Sequential(_BNReLUConv(c[1]*2, c[1]), _ResUnit(c[1]))
        self.s_up1  = nn.ConvTranspose2d(c[1], c[0], 2, 2)
        self.s_dec1 = nn.Sequential(_BNReLUConv(c[0]*2, c[0]), _ResUnit(c[0]))
        # (s_up0 removed: decoder output is already 256x256)
        self.seg_head = nn.Sequential(
            nn.Conv2d(c[0], 1, 1), nn.Sigmoid())
        # ── Landmark decoder ──────────────────────────────────
        self.l_up4  = nn.ConvTranspose2d(c[3]*2, c[3], 2, 2)
        self.l_dec4 = nn.Sequential(_BNReLUConv(c[3]*2, c[3]), _ResUnit(c[3]))
        self.l_up3  = nn.ConvTranspose2d(c[3], c[2], 2, 2)
        self.l_dec3 = nn.Sequential(_BNReLUConv(c[2]*2, c[2]), _ResUnit(c[2]))
        self.lmk_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((HM_SZ_J, HM_SZ_J)),
            nn.Conv2d(c[2], 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, n_lmk, 1, bias=True))
        nn.init.normal_(self.lmk_head[-1].weight, std=0.01)
        nn.init.zeros_(self.lmk_head[-1].bias)

    def forward(self, x, domain_label=None, pixel_sizes=None):
        B  = x.shape[0]
        e1 = self.enc1(x);    e2 = self.enc2(e1)
        e3 = self.enc3(e2);   e4 = self.enc4(e3)
        bt = self.bot(e4)
        # Seg path
        s = self.s_dec4(torch.cat([self.s_up4(bt), e4], 1))
        s = self.s_dec3(torch.cat([self.s_up3(s),  e3], 1))
        s = self.s_dec2(torch.cat([self.s_up2(s),  e2], 1))
        s = self.s_dec1(torch.cat([self.s_up1(s),  e1], 1))
        mask = self.seg_head(s)   # decoder already at 256x256; s_up0 removed
        # Lmk path (independent)
        l = self.l_dec4(torch.cat([self.l_up4(bt), e4], 1))
        l = self.l_dec3(torch.cat([self.l_up3(l),  e3], 1))
        hm = self.lmk_head(l)
        return {'mask': mask, 'heatmaps_tp': hm,
                'aux1': None, 'aux2': None,
                'domain_logits': torch.zeros(B, 3, device=x.device)}


class SwinMTNet(nn.Module):
    """
    Swin Transformer encoder (via SwinEncoder2D, embed=48, ws=8)
    shared across both tasks, followed by separate seg and landmark
    decoders. _DTIModule cross-task attention gates are applied at
    the two highest-resolution decoder stages to allow controlled
    feature exchange - the key design difference vs HardShareMTL.
    """
    def __init__(self, in_c: int = 1, embed: int = 48,
                 ws: int = 8, n_lmk: int = N_LMK_J):
        super().__init__()
        # Shared Swin encoder (already defined in C22)
        self.enc  = SwinEncoder2D(in_c, embed, ws)
        dims      = self.enc.dims                    # e.g. [48, 96, 192, 384]
        d0, d1, d2, d3 = dims
        # ── Seg decoder ───────────────────────────────────────
        self.s_dec3 = ResConvBlock(d3 + d2, d2)
        self.s_dec2 = ResConvBlock(d2 + d1, d1)
        self.s_dec1 = ResConvBlock(d1 + d0, d0)
        self.s_dec0 = ResConvBlock(d0 + in_c, d0)
        self.seg_head = nn.Sequential(
            nn.Conv2d(d0, 1, 1), nn.Sigmoid())
        # ── Landmark decoder ──────────────────────────────────
        self.l_dec3 = ResConvBlock(d3 + d2, d2)
        self.l_dec2 = ResConvBlock(d2 + d1, d1)
        self.lmk_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((HM_SZ_J, HM_SZ_J)),
            nn.Conv2d(d1, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, n_lmk, 1, bias=True))
        nn.init.normal_(self.lmk_head[-1].weight, std=0.01)
        nn.init.zeros_(self.lmk_head[-1].bias)
        # ── Cross-task interaction at two decoder stages ──────
        self.dti2 = _DTIModule(d2, d2, out_c=d2 // 2)
        self.dti1 = _DTIModule(d1, d1, out_c=d1 // 2)
        # stem skip for seg
        self.stem_skip = nn.Sequential(
            nn.Conv2d(in_c, in_c, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(in_c), nn.LeakyReLU(0.01, inplace=True))

    def forward(self, x, domain_label=None, pixel_sizes=None):
        B    = x.shape[0]
        outs = self.enc(x)                            # 4 scale features
        f0, f1, f2, f3 = outs[0], outs[1], outs[2], outs[3]
        # Stage 3 → shared top-down
        s3 = F.interpolate(f3, size=f2.shape[-2:],
                            mode='bilinear', align_corners=False)
        sd3 = self.s_dec3(torch.cat([s3, f2], 1))
        ld3 = self.l_dec3(torch.cat([s3, f2], 1))
        # Cross-task at stage 2
        sd3, ld3 = self.dti2(sd3, ld3)
        s2  = F.interpolate(sd3, size=f1.shape[-2:],
                             mode='bilinear', align_corners=False)
        l2  = F.interpolate(ld3, size=f1.shape[-2:],
                             mode='bilinear', align_corners=False)
        sd2 = self.s_dec2(torch.cat([s2, f1], 1))
        ld2 = self.l_dec2(torch.cat([l2, f1], 1))
        # Cross-task at stage 1
        sd2, ld2 = self.dti1(sd2, ld2)
        s1  = F.interpolate(sd2, size=f0.shape[-2:],
                             mode='bilinear', align_corners=False)
        sd1 = self.s_dec1(torch.cat([s1, f0], 1))
        # Final seg upsample to 256
        s0  = F.interpolate(sd1, size=(256, 256),
                             mode='bilinear', align_corners=False)
        mask = self.seg_head(
            self.s_dec0(torch.cat([s0, self.stem_skip(x)], 1)))
        hm = self.lmk_head(ld2)
        return {'mask': mask, 'heatmaps_tp': hm,
                'aux1': None, 'aux2': None,
                'domain_logits': torch.zeros(B, 3, device=x.device)}

@torch.no_grad()
def _joint_eval(m, te_ld, dann_mode=False):
    m.eval()
    dice_buf,iou_buf,hd95_buf,bf1_buf = [],[],[],[]
    mre_buf, sdr2_buf, sdr2p5_buf, sdr3_buf, sdr4_buf = [], [], [], [], []
    per_lmk_buf = [[] for _ in range(N_LMK_J)]

    for batch in te_ld:
        batch = move_batch(batch, DEVICE)
        img = batch['image']; dom = batch['domain']
        ps  = batch['pixel_size']
        kw  = {'domain_label': dom, 'pixel_sizes': ps}
        if dann_mode: kw['lam_grl'] = 0.0

        o1   = m(img, **kw)
        o2   = m(torch.flip(img,dims=[-1]), **kw)
        mask_tta = (o1['mask'] + torch.flip(o2['mask'],dims=[-1])) / 2.
        hm_single = o1['heatmaps_tp']
        out = {'mask': mask_tta, 'heatmaps_tp': hm_single}

        B = img.size(0)
        for b in range(B):
            if batch['has_seg'][b]:
                pm = out['mask'][b,0].cpu().numpy() > 0.5
                gm = batch['mask'][b,0].cpu().numpy() > 0.5
                sm = seg_metrics_full(pm, gm)
                dice_buf.append(sm['dice']); iou_buf.append(sm['iou'])
                hd95_buf.append(sm['hd95']); bf1_buf.append(sm['boundary_f1'])

            if batch['has_lmk_tp'][b]:
                hm_b  = out['heatmaps_tp'][b:b+1]
                gt_c  = batch['lmk_tp'][b].cpu().numpy()
                val   = batch['lmk_tp_valid'][b].cpu().numpy().astype(bool)
                pred_c= (soft_argmax(hm_b)[0]*(256./HM_SZ_J)).cpu().numpy()
                px_mm = float(batch['pixel_size'][b].item()) 
                for k in range(N_LMK_J):
                    if not val[k]: continue
                    err_mm = float(np.linalg.norm(pred_c[k]-gt_c[k])) * px_mm
                    mre_buf.append(err_mm)
                    sdr2_buf.append(err_mm <= 2.0)
                    sdr2p5_buf.append(err_mm <= 2.5)
                    sdr3_buf.append(err_mm <= 3.0)
                    sdr4_buf.append(err_mm <= 4.0)
                    per_lmk_buf[k].append(err_mm)

    return {
        'dice':        np.array(dice_buf),
        'iou':         np.array(iou_buf),
        'hd95':        np.array(hd95_buf),
        'bf1':         np.array(bf1_buf),
        'mre_mm':      np.array(mre_buf),
        'sdr_2mm':     np.array(sdr2_buf, dtype=float),
        'sdr_2p5mm': np.array(sdr2p5_buf, dtype=float),   
        'sdr_3mm':   np.array(sdr3_buf,   dtype=float),    
        'sdr_4mm':     np.array(sdr4_buf, dtype=float),
        'per_lmk_mre': [np.array(per_lmk_buf[k]) for k in range(N_LMK_J)],
    }


JOINT_SOTA_REGISTRY = [
    ('dtnet',       'DTNet-style (Lian MICCAI 2020)',         lambda: DTNet(),         False),
    ('skullengine', 'SkullEngine-style (Liu MLMI 2021)',  lambda: SkullEngine(),   False),
    ('dann',        'DANN (Ganin JMLR 2016)',          lambda: DANN(),          True),
    ('hardshare',   'Hard-sharing multi-task (Caruana 1997)',     lambda: HardShareMTL(),  False), 
    ('swinmt',      'Swin multi-task (Liu ICCV 2021)',    lambda: SwinMTNet(),     False), 
]


def _joint_train_eval(tag, label, model_fn, dann_mode, tr_ld, va_ld, te_ld):
    if torch.cuda.is_available():
        torch.cuda.empty_cache(); torch.cuda.synchronize()
    ckpt_path = os.path.join(JOINT_SOTA_DIR, f'{tag}_best.pth')
    print(f'\n{"─"*65}')
    print(f'  {tag.upper()}: {label}')
    n_params = sum(p.numel() for p in model_fn().parameters() if p.requires_grad)
    print(f'  Params: {n_params/1e6:.2f}M  | DANN={dann_mode}')
    print(f'{"─"*65}')

    if os.path.exists(ckpt_path) and os.path.exists(ckpt_path + '.trained'):
        print('  ✓ Cached - loading EMA weights for eval')
        m  = model_fn().to(DEVICE)
        ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        # loading EMA weights
        state = ck.get('ema', ck['model'])
        m.load_state_dict(state, strict=False)
        return _joint_eval(m, te_ld, dann_mode=dann_mode), ck.get('best_val', float('nan'))

    m     = model_fn().to(DEVICE)
    ema_m = copy.deepcopy(m)
    for p in ema_m.parameters(): p.requires_grad_(False)
    ema_m.eval()

    opt   = optim.AdamW(m.parameters(), lr=JOINT_LR, weight_decay=JOINT_WD)
    lam_f = lambda ep: (((ep+1)/JOINT_WARMUP) if ep < JOINT_WARMUP else
                        0.5*(1+math.cos(math.pi*(ep-JOINT_WARMUP)/
                                        max(JOINT_EPOCHS-JOINT_WARMUP,1))))
    sched     = optim.lr_scheduler.LambdaLR(opt, lr_lambda=lam_f)
    dom_lam   = 0.1 if dann_mode else 0.05
    best_val  = float('inf')
    no_improve= 0
    _last = ckpt_path.replace('_best.pth', '_last.pth'); _start = 1
    if os.path.exists(_last):   # continue an interrupted run (one Kaggle session is 12 hours)
        _lk = torch.load(_last, map_location=DEVICE, weights_only=False)
        m.load_state_dict(_lk['model'], strict=False)
        if _lk.get('ema') is not None: ema_m.load_state_dict(_lk['ema'], strict=False)
        if _lk.get('optimizer'): opt.load_state_dict(_lk['optimizer'])
        if _lk.get('scheduler'): sched.load_state_dict(_lk['scheduler'])
        _start = int(_lk.get('epoch', 0)) + 1
        best_val = float(_lk.get('best_val', best_val)); no_improve = int(_lk.get('no_improve', 0))
        print(f'  [resume] {tag}: from epoch {_start}')

    for epoch in range(1, JOINT_EPOCHS+1):
        lmk_lam = min(1.0, 0.1 + (epoch/20)*0.9)
        lam_grl = _dann_lam(epoch, JOINT_EPOCHS) if dann_mode else 0.0
        if epoch < _start:
            continue
        if no_improve >= JOINT_PATIENCE:   # stopped early before an interruption
            break

        m.train(); opt.zero_grad()
        for step, batch in enumerate(tr_ld):
            batch = move_batch(batch, DEVICE)
            kw = {'domain_label': batch['domain'], 'pixel_sizes': batch['pixel_size']}
            if dann_mode: kw['lam_grl'] = lam_grl
            out  = m(batch['image'], **kw)
            loss, _ = _joint_loss(out, batch, lmk_lam=lmk_lam, dom_lam=dom_lam)
            (loss / JOINT_ACCUM).backward()
            if (step+1) % JOINT_ACCUM == 0 or (step+1) == len(tr_ld):
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
                opt.step(); opt.zero_grad()
                with torch.no_grad():
                    for p, ep in zip(m.parameters(), ema_m.parameters()):
                        ep.data.mul_(JOINT_EMA_D).add_(p.data, alpha=1.-JOINT_EMA_D)
                    # also copy BatchNorm running stats; without this the EMA model was
                    # evaluated with its initial BN statistics (BN baselines collapsed)
                    if not SETTINGS.STALE_BN:
                        for b_, eb_ in zip(m.buffers(), ema_m.buffers()):
                            eb_.copy_(b_)
        sched.step()

        ema_m.eval()
        va_seg, va_mre_mm = [], []
        with torch.no_grad():
            for batch in va_ld:
                batch = move_batch(batch, DEVICE)
                kw = {'domain_label': batch['domain'], 'pixel_sizes': batch['pixel_size']}
                if dann_mode: kw['lam_grl'] = 0.0
                out = ema_m(batch['image'], **kw)
                if batch['has_seg'].bool().any():
                    _, ld = compute_loss_ablated(out, batch, lam_lmk=0., lam_dom=0.)
                    va_seg.append(ld['seg'])
                if batch['has_lmk_tp'].bool().any():
                    for b in range(batch['image'].size(0)):
                        if not batch['has_lmk_tp'][b]: continue
                        hm_b  = out['heatmaps_tp'][b:b+1]
                        gt_c  = batch['lmk_tp'][b].cpu().numpy()
                        val   = batch['lmk_tp_valid'][b].cpu().numpy().astype(bool)
                        pc    = (soft_argmax(hm_b)[0]*(256./HM_SZ_J)).cpu().numpy()
                        px_mm = float(batch['pixel_size'][b].item())
                        if val.any():
                            errs = np.linalg.norm(pc[val]-gt_c[val], axis=-1) * px_mm
                            va_mre_mm.append(errs.mean())

        va_s    = float(np.mean(va_seg))     if va_seg    else 0.
        va_m    = float(np.mean(va_mre_mm)/10.) if va_mre_mm else 0.
        n_terms = (1 if va_seg else 0) + (1 if va_mre_mm else 0)
        va_comb = (va_s + va_m) / max(n_terms, 1)

        if va_comb < best_val:
            best_val   = va_comb; no_improve = 0
            _atomic_save({'model': m.state_dict(), 'ema': ema_m.state_dict(),
                          'epoch': epoch, 'best_val': best_val}, ckpt_path)
        elif epoch > JOINT_WARMUP:
            no_improve += 1
        _atomic_save({'model': m.state_dict(), 'ema': ema_m.state_dict(), 'optimizer': opt.state_dict(),
                      'scheduler': sched.state_dict(), 'epoch': epoch, 'best_val': best_val,
                      'no_improve': no_improve}, _last)

        if epoch % 5 == 0:
            print(f'  Ep {epoch:02d}/{JOINT_EPOCHS}  va_seg={va_s:.4f}  '
                  f'va_mre={float(np.mean(va_mre_mm)) if va_mre_mm else float("nan"):.2f}mm  '
                  f'comb={va_comb:.4f}  λ_grl={lam_grl:.2f}  patience={no_improve}/{JOINT_PATIENCE}')
        if no_improve >= JOINT_PATIENCE:
            print(f'  Early stop ep {epoch}'); break

    open(ckpt_path + '.trained', 'w').write('ok')   # training finished -> safe to reuse as cache
    # loading EMA weights for final test eval
    ck    = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    state = ck.get('ema', ck['model'])
    ema_m.load_state_dict(state, strict=False)
    return _joint_eval(ema_m, te_ld, dann_mode=dann_mode), best_val


joint_sota_results = {}


# ==========================================================================
# REPO INTEGRATION LAYER (joint SOTA)
# ==========================================================================
import os as _os

# tag -> factory, built from the proven registry
JOINT_SOTA_MODELS = {t[0]: t[2] for t in JOINT_SOTA_REGISTRY}
JOINT_SOTA_LABELS = {t[0]: t[1] for t in JOINT_SOTA_REGISTRY}

def _set_joint_globals(cfg, save_dir):
    g = globals()
    g['JOINT_EPOCHS']=cfg['EPOCHS']; g['JOINT_WARMUP']=cfg['WARMUP']; g['JOINT_LR']=cfg['LR']
    g['JOINT_WD']=cfg['WD']; g['JOINT_ACCUM']=cfg['ACCUM']; g['JOINT_PATIENCE']=cfg['PATIENCE']
    g['JOINT_EMA']=cfg['EMA_DECAY']; g['JOINT_SOTA_DIR']=save_dir
    g['DEVICE']=_DEVICE; g['compute_loss_ablated']=_cla
    _os.makedirs(save_dir, exist_ok=True)

def train_sota_joint(tag, ctx, cfg, save_dir, resume=True):
    """Train one joint SOTA baseline on the canonical split; returns metrics."""
    _set_joint_globals(cfg, save_dir)
    tr, va, te = ctx['tr'], ctx['va'], ctx['te']
    filt = lambda S: list(S)
    tr_ld, va_ld, te_ld = _make_loaders(filt(tr), filt(va), filt(te), cfg['BATCH'])
    label = JOINT_SOTA_LABELS.get(tag, tag)
    fn = JOINT_SOTA_MODELS[tag]
    dann_mode = {t[0]: t[3] for t in JOINT_SOTA_REGISTRY}.get(tag, False)
    metrics, best_val = _joint_train_eval(tag, label, fn, dann_mode, tr_ld, va_ld, te_ld)
    out = {'tag': tag, 'best_val': float(best_val)}
    for k, v in (metrics.items() if isinstance(metrics, dict) else []):
        try:
            import numpy as _np
            arr=_np.asarray(v, dtype=float)
            out[k+'_mean']=float(arr.mean()) if arr.size else float('nan')
        except Exception: pass
    return out
