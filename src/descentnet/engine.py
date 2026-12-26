"""engine.py - training loop (run_ablation, resumable), ABLATIONS registry,
   eval helpers, and generalization (LODO, cross-spacing)."""
import os, math, copy, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from descentnet.config import CFG, DEVICE
from descentnet.models import *
from descentnet.losses import *
from descentnet.metrics import *
from descentnet.utils import move_batch, subset as _subset_util
from descentnet.data import DNDataset, make_loaders
from torch.utils.data import DataLoader

ABL_EPOCHS=CFG["EPOCHS"]; ABL_WARMUP=CFG["WARMUP"]; ABL_LR=CFG["LR"]
ABL_WD=CFG["WD"]; ABL_ACCUM=CFG["ACCUM"]; ABL_PATIENCE=CFG["PATIENCE"]
ABL_EMA_DECAY=CFG["EMA_DECAY"]; ABL_SAVE_DIR="./runs"; SMOKE_TEST=False
LODO_DIR="./runs/lodo"
LODO_EPOCHS=CFG["EPOCHS"];LODO_WARMUP=CFG["WARMUP"];LODO_LR=CFG["LR"]
LODO_WD=CFG["WD"];LODO_ACCUM=CFG["ACCUM"];LODO_PATIENCE=CFG["PATIENCE"];LODO_EMA=CFG["EMA_DECAY"]

ABL_EPOCHS=CFG['EPOCHS']; ABL_WARMUP=CFG['WARMUP']; ABL_LR=CFG['LR']
ABL_WD=CFG['WD']; ABL_ACCUM=CFG['ACCUM']; ABL_PATIENCE=CFG['PATIENCE']
ABL_EMA_DECAY=CFG['EMA_DECAY']
ABL_SAVE_DIR='./runs'
SMOKE_TEST=False

import copy, os, time, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.stats import wilcoxon, ttest_rel, shapiro
from tqdm import tqdm
import warnings

ABL_EPOCHS     = CFG['EPOCHS']
ABL_WARMUP     = CFG['WARMUP']
ABL_LR         = CFG['LR']
ABL_WD         = CFG['WD']
ABL_ACCUM      = CFG['ACCUM']
ABL_EMA_DECAY  = CFG['EMA_DECAY']
ABL_PATIENCE   = CFG['PATIENCE']


class PlainBottleneck(nn.Module):
    def __init__(self, in_c=320):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, in_c, 3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(in_c), nn.ReLU(inplace=True))
        self.dummy_logits = nn.Parameter(torch.zeros(1, 3), requires_grad=False)

    def forward(self, x, domain_label=None, pixel_sizes=None):
        out = self.conv(x)
        return out, self.dummy_logits.expand(x.shape[0], -1)


class DescentNet_NoCDFR(DescentNet):
    def __init__(self):
        super().__init__(use_ras=True)
        self.cdfr = PlainBottleneck(in_c=320)


class SimpleCatConv(nn.Module):
    def __init__(self, enc_c, dec_c, out_c):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(enc_c + dec_c, out_c, 3, 1, 1, bias=True),
            nn.InstanceNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, 1, 1, bias=True),
            nn.InstanceNorm2d(out_c), nn.ReLU(inplace=True))

    def forward(self, enc, dec):
        return self.proj(torch.cat([enc, dec], dim=1))


class SimpleSegDecBlock(nn.Module):
    def __init__(self, in_c, skip_c, out_c, use_aux=False):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.fuse = SimpleCatConv(skip_c, in_c, out_c)
        self.cnn  = CNNResidualSE(out_c, out_c)
        self.aux  = nn.Conv2d(out_c, 1, 1) if use_aux else None

    def forward(self, x, skip):
        out = self.fuse(skip, self.up(x))
        out = self.cnn(out)
        return out, (self.aux(out) if self.aux else None)


class DescentNet_NoDPAF(DescentNet):
    def __init__(self):
        super().__init__(use_ras=True)
        self.sd4 = SimpleSegDecBlock(320, 320, 256, use_aux=True)
        self.sd3 = SimpleSegDecBlock(256, 256, 128, use_aux=True)
        self.sd2 = SimpleSegDecBlock(128, 128,  64, use_aux=False)
        self.sd1 = SimpleSegDecBlock( 64,  64,  64, use_aux=False)


class DescentNet_UniMamba(DescentNet):
    """A3: one scan direction in every stage (the full model scans in four directions in stages 1 and 2)."""
    def __init__(self):
        super().__init__(use_ras=True, dynamic_ras=True)
        self.enc1 = DualPathBlock(32,  64,  n_dirs=1, drop_path=0.1, use_ras=True, dynamic_ras=True)
        self.enc2 = DualPathBlock(64,  128, n_dirs=1, drop_path=0.1, use_ras=True, dynamic_ras=True)


class DescentNet_All4Dir(DescentNet):
    """A3b: four scan directions in every stage. The full model uses four only in the
    high-resolution stages 1 and 2, this variant also in stages 3 and 4, at a higher cost."""
    def __init__(self):
        super().__init__(use_ras=True, dynamic_ras=True)
        self.enc3 = DualPathBlock(128, 256, n_dirs=4, drop_path=0.1, use_ras=True, dynamic_ras=True)
        self.enc4 = DualPathBlock(256, 320, n_dirs=4, drop_path=0.1, no_downsample=True, use_ras=True, dynamic_ras=True)


class CNNOnlyEncoderBlock(nn.Module):
    def __init__(self, in_c, out_c, no_downsample=False):
        super().__init__()
        self.cnn  = CNNResidualSE(in_c, out_c)
        self.cnn2 = CNNResidualSE(out_c, out_c)
        self.downsample = (None if no_downsample else
                           nn.Conv2d(out_c, out_c, 3, stride=2, padding=1, bias=False))

    def forward(self, x, pixel_sizes=None):
        h    = self.cnn2(self.cnn(x))
        down = self.downsample(h) if self.downsample is not None else None
        return h, down


class CNNOnlySegDecBlock(nn.Module):
    def __init__(self, in_c, skip_c, out_c, use_aux=False):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.fuse = SimpleCatConv(skip_c, in_c, out_c)
        self.cnn  = CNNResidualSE(out_c, out_c)
        self.aux  = nn.Conv2d(out_c, 1, 1) if use_aux else None

    def forward(self, x, skip):
        out = self.fuse(skip, self.up(x))
        out = self.cnn(out)
        return out, (self.aux(out) if self.aux else None)


class CNNOnlyLmkDecBlock(nn.Module):
    def __init__(self, in_c, skip_c, out_c, has_skip=True):
        super().__init__()
        self.up       = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.has_skip = has_skip
        in_ch = (in_c + skip_c) if has_skip else in_c
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, out_c, 1, bias=False),
            nn.InstanceNorm2d(out_c), nn.ReLU(inplace=True))
        self.cnn = CNNResidualSE(out_c, out_c)

    def forward(self, x, skip=None):
        x = self.up(x)
        if self.has_skip and skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.cnn(self.proj(x))


class DescentNet_NoCDFR_NoMamba(nn.Module):
    """A4, the plain convolutional network: no Mamba, D-RAS, CDFR or DPAF, and a second convolution block per encoder stage."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(32), nn.ReLU(inplace=True))
        self.enc1 = CNNOnlyEncoderBlock(32,  64)
        self.enc2 = CNNOnlyEncoderBlock(64,  128)
        self.enc3 = CNNOnlyEncoderBlock(128, 256)
        self.enc4 = CNNOnlyEncoderBlock(256, 320, no_downsample=True)
        self.bot  = PlainBottleneck(320)
        self.sd4  = CNNOnlySegDecBlock(320, 320, 256, use_aux=True)
        self.sd3  = CNNOnlySegDecBlock(256, 256, 128, use_aux=True)
        self.sd2  = CNNOnlySegDecBlock(128, 128,  64)
        self.sd1  = CNNOnlySegDecBlock( 64,  64,  64)
        self.seg_up        = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.seg_skip_proj = nn.Conv2d(32, 32, 1, bias=False)
        self.seg_refine    = nn.Sequential(
            nn.Conv2d(64+32, 32, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(32), nn.ReLU(inplace=True))
        self.seg_head = nn.Sequential(nn.Conv2d(32, 1, 1), nn.Sigmoid())
        self.ld4  = CNNOnlyLmkDecBlock(320, 320, 64, has_skip=True)
        self.ld3  = CNNOnlyLmkDecBlock( 64, 256, 64, has_skip=True)
        self.hm_tp = nn.Conv2d(64, 4, 1)

    def forward(self, x, domain_label=None, pixel_sizes=None):
        sf        = self.stem(x)
        s1, d1    = self.enc1(sf)
        s2, d2    = self.enc2(d1)
        s3, d3    = self.enc3(d2)
        s4, _     = self.enc4(d3)
        bot, dl   = self.bot(s4)
        fd4, aux1 = self.sd4(bot, s4)
        fd3, aux2 = self.sd3(fd4, s3)
        fd2, _    = self.sd2(fd3, s2)
        fd1, _    = self.sd1(fd2, s1)
        up256 = self.seg_up(fd1)
        sk    = F.interpolate(self.seg_skip_proj(sf), size=up256.shape[-2:],
                              mode='bilinear', align_corners=False)
        mask  = self.seg_head(self.seg_refine(torch.cat([up256, sk], 1)))
        ld4   = self.ld4(bot, s4)
        ld3   = self.ld3(ld4, s3)
        hm    = self.hm_tp(ld3)
        return {'mask': mask, 'heatmaps_tp': hm, 'aux1': aux1, 'aux2': aux2,
                'domain_logits': dl}


class CNNResidualNoSE(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(out_c))
        self.skip = nn.Conv2d(in_c, out_c, 1, bias=False) if in_c != out_c else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x): return self.relu(self.conv(x) + self.skip(x))


class DualPathBlock_NoSE(DualPathBlock):
    def __init__(self, in_c, out_c, n_dirs=4, drop_path=0.1, no_downsample=False, use_ras=True):
        super().__init__(in_c, out_c, n_dirs, drop_path, no_downsample, use_ras)
        self.cnn = CNNResidualNoSE(in_c, out_c)


class DescentNet_NoSE(DescentNet):
    def __init__(self):
        super().__init__(use_ras=True)
        self.enc1 = DualPathBlock_NoSE(32,  64,  n_dirs=4, drop_path=0.1, use_ras=True)
        self.enc2 = DualPathBlock_NoSE(64,  128, n_dirs=4, drop_path=0.1, use_ras=True)
        self.enc3 = DualPathBlock_NoSE(128, 256, n_dirs=1, drop_path=0.1, use_ras=True)
        self.enc4 = DualPathBlock_NoSE(256, 320, n_dirs=1, drop_path=0.1,
                                       no_downsample=True, use_ras=True)


class DescentNet_NoAux(DescentNet):
    def __init__(self):
        super().__init__(use_ras=True)
        self.sd4 = SegDecBlock(320, 320, 256, use_aux=False)
        self.sd3 = SegDecBlock(256, 256, 128, use_aux=False)


class DescentNet_SharedDecoder(DescentNet):
    def __init__(self):
        super().__init__(use_ras=True)
        self.hm_from_seg = nn.Sequential(
            nn.Conv2d(128, 64, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 4, 1))
        for p in (list(self.ld4.parameters()) +
                  list(self.ld3.parameters()) +
                  list(self.hm_tp.parameters())):
            p.requires_grad_(False)

    def forward(self, x, domain_label=None, pixel_sizes=None):
        sf = self.stem(x)
        s1, d1 = self.enc1(sf, pixel_sizes=pixel_sizes)   # ← pass pixel_sizes
        s2, d2 = self.enc2(d1, pixel_sizes=pixel_sizes)
        s3, d3 = self.enc3(d2, pixel_sizes=pixel_sizes)
        s4, _  = self.enc4(d3, pixel_sizes=pixel_sizes)
        bot, dom_logits = self.cdfr(s4, domain_label)
        fd4, aux1 = self.sd4(bot, s4)
        fd3, aux2 = self.sd3(fd4, s3)
        fd2, _    = self.sd2(fd3, s2)
        fd1, _    = self.sd1(fd2, s1)
        up256 = self.seg_up(fd1)
        sk    = F.interpolate(self.seg_skip_proj(sf), size=up256.shape[-2:],
                               mode='bilinear', align_corners=False)
        mask  = self.seg_head(self.seg_refine(torch.cat([up256, sk], 1)))
        hm_tp = self.hm_from_seg(fd3)
        return {'mask': mask, 'heatmaps_tp': hm_tp,
                'aux1': aux1, 'aux2': aux2, 'domain_logits': dom_logits}


class DescentNet_NoRAS(DescentNet):
    def __init__(self):
        super().__init__(use_ras=False)


class DescentNet_StaticRAS(DescentNet):
    def __init__(self):
        super().__init__(use_ras=True, dynamic_ras=False)


def _atomic_save(obj, path):
    """torch.save to a temporary file, then rename it, so that a run stopped while saving leaves no broken file"""
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _all(s): return s

ABLATIONS = [
    # Architecture ─
    ('A1', 'w/o CDFR (plain bottleneck)',
        DescentNet_NoCDFR,        dict(lam_dom=0.0), {}, _all),

    ('A2', 'w/o DPAF and mask-decoder Mamba (plain skip-concat)',
        DescentNet_NoDPAF,        {}, {}, _all),

    ('A3', 'Uni-dir Mamba (1-dir all stages)',
        DescentNet_UniMamba,      {}, {}, _all),

    ('A3b', '4-dir Mamba (all stages)',
        DescentNet_All4Dir,       {}, {}, _all),

    ('A4', 'Plain CNN (no Mamba, D-RAS, CDFR or DPAF)',
        DescentNet_NoCDFR_NoMamba, dict(lam_dom=0.0), {}, _all),

    ('A5', 'w/o SE in encoder, static D-RAS',         # DualPathBlock_NoSE uses the spacing-only D-RAS
        DescentNet_NoSE,          {}, {}, _all),

    ('A6', 'w/o auxiliary heads',
        DescentNet_NoAux,         dict(lam_aux=0.0), {}, _all),

    ('A7', 'Shared decoder (lmk from seg)',
        DescentNet_SharedDecoder, {}, {}, _all),
    
    # the difference between the full model and A8 is the effect of D-RAS
    ('A8', 'w/o RAS (no resolution-aware scan)',
        DescentNet_NoRAS,         {}, {}, _all),

    ('A8b', 'Static RAS (spacing-only, no dynamic)',
        DescentNet_StaticRAS,     {}, {}, _all),

    # Loss functions 
    ('B1', 'w/o wing loss (MSE-only heatmap)',
        None, {'no_wing': True}, {}, _all),

    ('B2', 'Dice-only seg loss (no focal/boundary)',
        None, {'dice_only': True}, {}, _all),

    ('B3', 'w/o domain classification loss',
        None, dict(lam_dom=0.0), {}, _all),

    ('B4', 'w/o auxiliary segmentation loss',
        None, dict(lam_aux=0.0), {}, _all),

    # Training strategy -
    ('C1', 'w/o EMA (raw model at test)',
        None, {}, {'no_ema': True}, _all),

    # C2 changes only the final test of this script. The scores of the paper come from scripts/evaluate.py, so C2 is a
    # repeat run of the full model with the same seed there.
    ('C2', 'repeat run (w/o TTA in the test of this script)',
        None, {}, {'no_tta': True}, _all),

    ('C3', 'Fixed λ_lmk=1.0 (no curriculum)',
        None, {}, {'fixed_lmk_lam': True}, _all),

    ('C4', 'w/o data augmentation',
        None, {}, {'no_aug': True}, _all),

    # Data / domain 
    ('D1', 'Single domain: PSFHS+JNU only',
        None, dict(lam_dom=0.0), {},
        lambda s: [x for x in s if x['dataset'] in ('PSFHS','JNU-IFM')]),

    ('D2', 'w/o IUGC domain',
        None, {}, {},
        lambda s: [x for x in s if x['dataset'] != 'IUGC2024']),

    ('D3', 'w/o MF-Video domain',
        None, {}, {},
        lambda s: [x for x in s if x['dataset'] != 'MF-Video']),
]


def dice_only_loss(pred, target, eps=1e-5):
    pred   = pred.float().clamp(eps, 1. - eps)
    target = target.float()
    inter  = (pred * target).sum(dim=(2, 3))
    denom  = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    return (1 - (2*inter + eps) / (denom + eps)).mean()


def compute_loss_ablated(out, batch, lam_aux=0.3, lam_lmk=1.0, lam_dom=0.05,
                         no_wing=False, dice_only=False):
    device    = out['mask'].device
    loss_dict = {}
    # SAFETY: sanitise mask so BCE never sees NaN / out-of-[0,1]
    # (a single NaN here would fire a CUDA device-side assert and
    #  poison the context for every subsequent model).
    out = dict(out)
    out['mask'] = torch.nan_to_num(out['mask'], nan=0.5, posinf=1.0, neginf=0.0
                                   ).clamp(1e-6, 1.0 - 1e-6)

    has_seg = batch['has_seg'].bool()
    L_seg = L_aux = torch.tensor(0.0, device=device)
    if has_seg.any():
        gt256 = F.interpolate(batch['mask'][has_seg], size=(256, 256), mode='nearest')
        if dice_only:
            L_seg = dice_only_loss(out['mask'][has_seg], gt256)
        else:
            L_seg = boundary_focal_dice_loss(out['mask'][has_seg], gt256)
        if lam_aux > 0 and out['aux1'] is not None:
            gt16  = F.interpolate(batch['mask'][has_seg], size=(16, 16), mode='nearest')
            gt32  = F.interpolate(batch['mask'][has_seg], size=(32, 32), mode='nearest')
            seg_fn = dice_only_loss if dice_only else boundary_focal_dice_loss
            L_aux  = (seg_fn(torch.sigmoid(out['aux1'][has_seg]), gt16) +
                      seg_fn(torch.sigmoid(out['aux2'][has_seg]), gt32)) * lam_aux
    loss_dict.update(seg=L_seg.item(), aux=L_aux.item())

    has_tp   = batch['has_lmk_tp'].bool()
    L_lmk_tp = torch.tensor(0.0, device=device)
    if has_tp.any():
        gt_tp  = batch['lmk_tp'][has_tp]
        hm_tp  = out['heatmaps_tp'][has_tp]
        valid  = batch['lmk_tp_valid'][has_tp]

        N_lmk      = hm_tp.shape[0]
        hm_tp_prob = F.softmax(hm_tp.reshape(N_lmk, 4, -1), dim=-1).reshape_as(hm_tp)
        hm_gt      = make_heatmap(gt_tp, H=32, W=32, sigma=1.5)
        hm_gt_flat = hm_gt.reshape(N_lmk, 4, -1)
        hm_gt      = (hm_gt_flat / hm_gt_flat.sum(dim=-1, keepdim=True).clamp(min=1e-8)).reshape_as(hm_gt)
        pred_c     = soft_argmax(hm_tp) * (256.0 / 32.0)

        _, _, H_hm, W_hm = hm_tp.shape
        v_spatial   = valid.unsqueeze(-1).unsqueeze(-1)
        n_valid     = (v_spatial.sum() * H_hm * W_hm).clamp(min=1e-5)
        hm_mse      = (F.mse_loss(hm_tp_prob, hm_gt, reduction='none')
                       * v_spatial).sum() / n_valid

        if no_wing:
            L_lmk_tp = hm_mse
        else:
            wl_raw         = wing_loss(pred_c, gt_tp)
            v_coord        = valid.unsqueeze(-1)
            n_valid_coords = v_coord.sum().clamp(min=1e-5) * 2
            wing           = (wl_raw * v_coord).sum() / n_valid_coords
            L_lmk_tp       = hm_mse + 0.1 * wing
    loss_dict['lmk_tp'] = L_lmk_tp.item()

    L_dom = torch.tensor(0.0, device=device)
    if lam_dom > 0:
        L_dom = domain_ce(out['domain_logits'], batch['domain']) * lam_dom
    loss_dict['domain'] = L_dom.item()

    total = L_seg + L_aux + lam_lmk * L_lmk_tp + L_dom
    loss_dict['total'] = total.item()
    return total, loss_dict


def _filter_split(samples, data_filter):
    """Apply a dataset-level filter to an already-split sample list."""
    return data_filter(samples) if data_filter is not None else list(samples)


def _mk_loaders(data_filter=None, no_aug=False, smoke=False):
    """
    Build train/val/test loaders by filtering the shared split
    (tr_samples / va_samples / te_samples). This guarantees the test set
    is identical to the main model's and never leaks into training.

    data_filter : callable(list)->list  (dataset-level, e.g. drop IUGC) or None
    """
    tr_s = _filter_split(tr_samples, data_filter)
    va_s = _filter_split(va_samples, data_filter)
    te_s = _filter_split(te_samples, data_filter)
    if smoke:
        tr_s = _subset(tr_s, SMOKE_MAX_TRAIN)
        va_s = _subset(va_s, SMOKE_MAX_EVAL)
        te_s = _subset(te_s, SMOKE_MAX_EVAL)

    kw = dict(batch_size=CFG['BATCH'], num_workers=int(os.environ.get('DN_WORKERS', 0)),
              pin_memory=torch.cuda.is_available())
    tr_ld = DataLoader(DNDataset(tr_s, augment=(not no_aug)),
                       shuffle=True,  drop_last=True,  **kw)
    va_ld = DataLoader(DNDataset(va_s, augment=False),
                       shuffle=False, drop_last=False, **kw)
    te_ld = DataLoader(DNDataset(te_s, augment=False),
                       shuffle=False, drop_last=False, **kw)
    return tr_ld, va_ld, te_ld


@torch.no_grad()
def _eval_model(eval_model, te_loader, use_tta=True, domain_aware=True):
    """
    Return (dice_array, mre_array) - per-sample arrays for statistical comparison.
    """
    eval_model.eval()
    dice_buf = []
    mre_buf  = []

    for batch in te_loader:
        batch = move_batch(batch, DEVICE)
        dom   = batch['domain'] if domain_aware else None
        ps    = batch['pixel_size'] 

        if use_tta:
            img     = batch['image']
            out_orig = eval_model(img, dom, ps)
            out_flip = eval_model(torch.flip(img, dims=[-1]), dom, ps)

            # seg uses flip-TTA averaging (valid for binary masks)
            mask_avg = (out_orig['mask'] +
                        torch.flip(out_flip['mask'], dims=[-1])) / 2.0

            # landmarks - single forward pass only, NO heatmap averaging
            # (averaging mirrored heatmaps broadens the peak and inflates MRE)
            hm_lmk = out_orig['heatmaps_tp']

            out = {'mask': mask_avg, 'heatmaps_tp': hm_lmk}
        else:
            # pass pixel_sizes for RAS even in non-TTA path
            out = eval_model(batch['image'], dom, ps)

        B = batch['image'].size(0)
        for b in range(B):
            if batch['has_seg'][b]:
                pm = out['mask'][b, 0].cpu().numpy() > 0.5
                gm = batch['mask'][b, 0].cpu().numpy() > 0.5
                sm = seg_metrics_full(pm, gm)
                dice_buf.append(sm['dice'])

            if batch['has_lmk_tp'][b]:
                hm  = out['heatmaps_tp'][b].unsqueeze(0)
                gc  = batch['lmk_tp'][b].cpu().numpy()
                gv  = batch['lmk_tp_valid'][b].cpu().numpy().astype(bool)
                pc  = (soft_argmax(hm)[0] * (256./32.)).cpu().numpy()
                px_mm = float(batch['pixel_size'][b].item()) 
                if gv.any():
                    d_mm = np.linalg.norm(pc[gv] - gc[gv], axis=-1) * px_mm
                    mre_buf.append(float(d_mm.mean()))

    return np.array(dice_buf), np.array(mre_buf)


def run_ablation(tag, label, model_factory, loss_kw, train_kw, data_filter,
                 base_samples):
    ckpt_path = os.path.join(ABL_SAVE_DIR, f'{tag}_best.pth')
    print(f'\n{"─"*65}')
    print(f'  Running ablation {tag}: {label}')
    print(f'{"─"*65}')

    no_aug   = train_kw.get('no_aug', False)
    tr_ld, va_ld, te_ld = _mk_loaders(data_filter=data_filter,
                                      no_aug=no_aug, smoke=SMOKE_TEST)
    print(f'  Data: train={len(tr_ld.dataset)}  val={len(va_ld.dataset)}  '
          f'test={len(te_ld.dataset)}')

    # Load from cache if checkpoint exists 
    if ckpt_path and os.path.exists(ckpt_path) and os.path.exists(ckpt_path + '.trained'):
        print(f'  Found cached checkpoint - skipping training')
        m  = (model_factory() if model_factory else DescentNet(use_ras=True)).to(DEVICE)
        ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        state = ck['model'] if train_kw.get('no_ema', False) else ck.get('ema', ck['model'])   # C1: EMA is never updated when no_ema
        m.load_state_dict(state, strict=False)
        use_tta = not train_kw.get('no_tta', False)
        dice_arr, mre_arr = _eval_model(m, te_ld, use_tta=use_tta)
        print(f'  Cached → Dice={dice_arr.mean():.4f}±{dice_arr.std(ddof=1):.4f}  '
              f'MRE={mre_arr.mean():.2f}±{mre_arr.std(ddof=1):.2f}mm  '
              f'(N_seg={len(dice_arr)} N_lmk={len(mre_arr)})')
        return dice_arr, mre_arr, ck.get('best_val', float('nan'))


    if model_factory is None:
        m = DescentNet(num_domains=3, use_ras=True).to(DEVICE)
    else:
        m = model_factory().to(DEVICE)

    ema_m = copy.deepcopy(m)
    for p in ema_m.parameters(): p.requires_grad_(False)
    ema_m.eval()

    opt    = optim.AdamW(m.parameters(), lr=ABL_LR, weight_decay=ABL_WD)
    lam_fn = lambda ep: (((ep+1)/ABL_WARMUP) if ep < ABL_WARMUP else
                         0.5*(1+math.cos(math.pi*(ep-ABL_WARMUP)/
                                         max(ABL_EPOCHS-ABL_WARMUP,1))))
    sched  = optim.lr_scheduler.LambdaLR(opt, lr_lambda=lam_fn)

    best_val   = float('inf')
    no_improve = 0
    no_ema     = train_kw.get('no_ema', False)
    fixed_lam  = train_kw.get('fixed_lmk_lam', False)

    c_kw = {k: v for k, v in loss_kw.items()
            if k in ('lam_aux','lam_lmk','lam_dom','no_wing','dice_only')}

    last_path = ckpt_path.replace('_best.pth', '_last.pth')
    start_epoch = 1
    _sched_loaded = False
    if last_path and os.path.exists(last_path):
        _lk = torch.load(last_path, map_location=DEVICE, weights_only=False)
        m.load_state_dict(_lk['model'], strict=False)
        if _lk.get('ema') is not None: ema_m.load_state_dict(_lk['ema'], strict=False)
        if _lk.get('optimizer'): opt.load_state_dict(_lk['optimizer'])
        if _lk.get('scheduler'): sched.load_state_dict(_lk['scheduler'])
        start_epoch = int(_lk.get('epoch', 0)) + 1
        best_val = float(_lk.get('best_val', best_val))
        no_improve = int(_lk.get('no_improve', 0))
        _sched_loaded = bool(_lk.get('scheduler'))
        print(f'  [resume] {tag}: from epoch {start_epoch}')

    for epoch in range(1, ABL_EPOCHS + 1):
        lmk_lam = 1.0 if fixed_lam else (
            0.1 + (epoch/20)*(1.0-0.1) if epoch <= 20 else 1.0)
        if epoch < start_epoch:
            if not _sched_loaded:   # the loaded scheduler state already holds these steps
                sched.step()
            continue
        if no_improve >= ABL_PATIENCE:   # stopped early before an interruption
            break

        # Train 
        m.train()
        opt.zero_grad()
        for step, batch in enumerate(tr_ld):
            batch = move_batch(batch, DEVICE)
            # pass pixel_sizes for RAS; domain for CDFR
            out   = m(batch['image'], batch['domain'], batch['pixel_size'])
            kw_ep = {**c_kw, 'lam_lmk': lmk_lam}
            loss, _ = compute_loss_ablated(out, batch, **kw_ep)
            (loss / ABL_ACCUM).backward()
            if (step+1) % ABL_ACCUM == 0 or (step+1) == len(tr_ld):
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step(); opt.zero_grad()
                if not no_ema:
                    with torch.no_grad():
                        for p, ep_ in zip(m.parameters(), ema_m.parameters()):
                            ep_.data.mul_(ABL_EMA_DECAY).add_(p.data, alpha=1.-ABL_EMA_DECAY)

        sched.step()

        # Val 
        eval_m = m if no_ema else ema_m
        eval_m.eval()
        va_loss_buf = []
        with torch.no_grad():
            for batch in va_ld:
                batch = move_batch(batch, DEVICE)
                out   = eval_m(batch['image'], batch['domain'], batch['pixel_size'])
                kw_ep = {**c_kw, 'lam_lmk': 1.0}
                _, ld = compute_loss_ablated(out, batch, **kw_ep)
                va_loss_buf.append(ld)   # store full dict, not just ld['total']

        def _mk(lst, k): return float(np.mean([d[k] for d in lst])) if lst else float('nan')
        va_t = (_mk(va_loss_buf, 'seg')
                + 0.3  * _mk(va_loss_buf, 'aux')
                + 1.0  * _mk(va_loss_buf, 'lmk_tp')
                + 0.05 * _mk(va_loss_buf, 'domain'))
        if va_t < best_val:
            best_val   = va_t
            no_improve = 0
            _ck = {'model': m.state_dict(), 'ema': ema_m.state_dict(),
                   'epoch': epoch, 'best_val': best_val}
            _atomic_save(_ck, ckpt_path)
        elif epoch > ABL_WARMUP:
            no_improve += 1

        _atomic_save({'model': m.state_dict(), 'ema': ema_m.state_dict(),
                      'optimizer': opt.state_dict(), 'scheduler': sched.state_dict(),
                      'epoch': epoch, 'best_val': best_val, 'no_improve': no_improve}, last_path)
        if epoch % 5 == 0:
            print(f'  Ep {epoch:02d}/{ABL_EPOCHS}  va={va_t:.4f}  '
                  f'best={best_val:.4f}  patience={no_improve}/{ABL_PATIENCE}')
        if no_improve >= ABL_PATIENCE:
            print(f'  Early stop at epoch {epoch}')
            break

    open(ckpt_path + '.trained', 'w').write('ok')   # training finished -> safe to reuse as cache
    # Test eval 
    if not os.path.exists(ckpt_path):
        print(f'  ⚠ No checkpoint saved for {tag} (val set empty?) - returning empty')
        return np.array([]), np.array([]), float('nan')
    ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    state = ck['model'] if train_kw.get('no_ema', False) else ck.get('ema', ck['model'])   # C1: EMA is never updated when no_ema
    m.load_state_dict(state, strict=False)
    use_tta  = not train_kw.get('no_tta', False)
    dice_arr, mre_arr = _eval_model(m, te_ld, use_tta=use_tta)

    # print mean±std
    print(f'  FINAL → Dice={dice_arr.mean():.4f}±{dice_arr.std(ddof=1):.4f}  '
          f'MRE={mre_arr.mean():.2f}±{mre_arr.std(ddof=1):.2f}mm  '
          f'(N_seg={len(dice_arr)} N_lmk={len(mre_arr)})')
    return dice_arr, mre_arr, best_val


model_full = DescentNet(num_domains=3, use_ras=True).to(DEVICE)
ema_full   = copy.deepcopy(model_full)


abl_results = {}   # tag → (label, dice_arr, mre_arr, best_val)


# ========================= REPO INTEGRATION LAYER =========================
tr_samples = va_samples = te_samples = None
SMOKE_MAX_TRAIN = 64
SMOKE_MAX_EVAL  = 32

def _subset(samples, n):
    if n is None or len(samples) <= n: return samples
    import random as _r
    g=_r.Random(42); idx=list(range(len(samples))); g.shuffle(idx)
    return [samples[i] for i in sorted(idx[:n])]

def configure(ctx, cfg, save_dir, smoke=False):
    global tr_samples, va_samples, te_samples, SMOKE_TEST
    global ABL_EPOCHS, ABL_WARMUP, ABL_LR, ABL_WD, ABL_ACCUM, ABL_PATIENCE, ABL_EMA_DECAY, ABL_SAVE_DIR
    tr_samples, va_samples, te_samples = ctx['tr'], ctx['va'], ctx['te']
    SMOKE_TEST = bool(smoke)
    ABL_EPOCHS=cfg['EPOCHS']; ABL_WARMUP=cfg['WARMUP']; ABL_LR=cfg['LR']
    ABL_WD=cfg['WD']; ABL_ACCUM=cfg['ACCUM']; ABL_PATIENCE=cfg['PATIENCE']
    ABL_EMA_DECAY=cfg['EMA_DECAY']; ABL_SAVE_DIR=save_dir
    os.makedirs(save_dir, exist_ok=True)

def train_and_eval(model, ctx, cfg, save_dir, tag='main', data_filter=None, resume=True, loss_kw=None, **train_kw):
    configure(ctx, cfg, save_dir, smoke=ctx.get('smoke', False))
    df = data_filter if data_filter is not None else _all
    dice, mre, best_val = run_ablation(tag=tag, label=tag, model_factory=(lambda: model),
                                       loss_kw=(loss_kw or {}), train_kw=train_kw, data_filter=df,
                                       base_samples=ctx['tr'])
    return {'tag': tag,
            'test_dice_mean': float(np.mean(dice)) if len(dice) else float('nan'),
            'test_dice_std':  float(np.std(dice, ddof=1)) if len(dice)>1 else 0.0,
            'test_mre_mean':  float(np.mean(mre)) if len(mre) else float('nan'),
            'test_mre_std':   float(np.std(mre, ddof=1)) if len(mre)>1 else 0.0,
            'best_val': float(best_val), 'n_seg': int(len(dice)), 'n_lmk': int(len(mre))}


# ===================== generalization (LODO + cross-spacing) =====================
LODO_DIR='./runs/lodo'
LODO_EPOCHS=100;LODO_WARMUP=10;LODO_LR=1e-4;LODO_WD=1e-4;LODO_ACCUM=2;LODO_PATIENCE=15;LODO_EMA=0.999


DATASETS = ["PSFHS", "JNU-IFM", "IUGC2024", "MF-Video"]

LODO_EPOCHS  = CFG['EPOCHS']   # shorter than full training (no early-stop needed for ablation)
LODO_WARMUP  = CFG['WARMUP']
LODO_LR      = CFG['LR']
LODO_WD      = CFG['WD']
LODO_ACCUM   = CFG['ACCUM']
LODO_EMA     = CFG['EMA_DECAY']
LODO_PATIENCE = CFG['PATIENCE']


def _run_lodo(held_out_ds, all_samples_lodo):
    """
    Train on 3 datasets, test on held-out dataset.
    Returns (dice_arr, mre_arr) for the held-out test set.
    """
    tag       = f"lodo_{held_out_ds.replace('-','_').lower()}"
    ckpt_path = os.path.join(LODO_DIR, f"{tag}_best.pth")

    train_ds  = [s for s in all_samples_lodo
                 if s.get("dataset") != held_out_ds]
    test_ds   = [s for s in all_samples_lodo
                 if s.get("dataset") == held_out_ds]
    if SMOKE_TEST:
        test_ds = _subset(test_ds, SMOKE_MAX_EVAL)

    print(f"{'─'*60}")
    print(f"  LODO: hold out={held_out_ds}")
    print(f"  Train: {len(train_ds)} samples from "f"{set(s['dataset'] for s in train_ds)}")
    print(f"  Test:  {len(test_ds)} samples from {held_out_ds}")

    if len(test_ds) == 0:
        print("  ERROR: no test samples for this dataset. Skipping.")
        return np.array([]), np.array([])

    kw = dict(batch_size=8, num_workers=0,
              pin_memory=torch.cuda.is_available())
    te_ld_lodo = torch.utils.data.DataLoader(
        DNDataset(test_ds, augment=False), shuffle=False, **kw)

    if os.path.exists(ckpt_path) and os.path.exists(ckpt_path + '.trained'):
        print("  Cached - loading")
        m = DescentNet(use_ras=True).to(DEVICE)
        ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        state = ck.get('ema', ck['model'])
        m.load_state_dict(state, strict=False)
        # same evaluation as the freshly-trained path below
        dice_a, mre_a = _eval_model(m, te_ld_lodo, use_tta=True, domain_aware=True)
        print(f"  Dice={dice_a.mean():.4f}±{dice_a.std(ddof=1):.4f}  "f"MRE={mre_a.mean():.2f}±{mre_a.std(ddof=1):.2f}mm  "f"(N_seg={len(dice_a)} N_lmk={len(mre_a)})")
        return dice_a, mre_a

    # Build train/val from the canonical split, holding out this dataset
    # (filter -> no leakage; held-out test set built separately below)
    tr_ld_l, va_ld_l, _ = _mk_loaders(
        data_filter=lambda S: [s for s in S if s.get('dataset') != held_out_ds],
        no_aug=False, smoke=SMOKE_TEST)
    print(f"  Train batches: {len(tr_ld_l)}  Val batches: {len(va_ld_l)}")

    m     = DescentNet(use_ras=True).to(DEVICE)
    ema_m = copy.deepcopy(m)
    for p in ema_m.parameters(): p.requires_grad_(False)
    ema_m.eval()

    opt   = optim.AdamW(m.parameters(), lr=LODO_LR, weight_decay=LODO_WD)
    lam_f = lambda ep: (
        (ep + 1) / LODO_WARMUP if ep < LODO_WARMUP else
        0.5 * (1 + math.cos(math.pi * (ep - LODO_WARMUP) /
                              max(LODO_EPOCHS - LODO_WARMUP, 1))))
    sched = optim.lr_scheduler.LambdaLR(opt, lr_lambda=lam_f)

    best_val = float("inf"); no_impr = 0
    for epoch in range(1, LODO_EPOCHS + 1):
        lmk_lam = 0.1 + min(1, epoch / 20) * 0.9

        m.train(); opt.zero_grad()
        for step, batch in enumerate(tr_ld_l):
            batch = move_batch(batch, DEVICE)
            out   = m(batch["image"], batch["domain"], batch["pixel_size"])
            loss, _ = compute_loss_ablated(out, batch, lam_lmk=lmk_lam)
            (loss / LODO_ACCUM).backward()
            if (step+1) % LODO_ACCUM == 0 or (step+1) == len(tr_ld_l):
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
                opt.step(); opt.zero_grad()
                with torch.no_grad():
                    for p_, ep_ in zip(m.parameters(), ema_m.parameters()):
                        ep_.data.mul_(LODO_EMA).add_(p_.data, alpha=1.-LODO_EMA)

        sched.step()

        ema_m.eval()
        va_l = []
        with torch.no_grad():
            for batch in va_ld_l:
                batch = move_batch(batch, DEVICE)
                out   = ema_m(batch["image"], batch["domain"], batch["pixel_size"])
                _, ld = compute_loss_ablated(out, batch, lam_lmk=1.0)
                va_l.append(ld["total"])

        va_t = float(np.mean(va_l)) if va_l else float("inf")
        if va_t < best_val:
            best_val = va_t; no_impr = 0
            torch.save({"model": m.state_dict(), "ema": ema_m.state_dict(),"epoch": epoch, "best_val": best_val}, ckpt_path)
        elif epoch > LODO_WARMUP:
            no_impr += 1

        if epoch % 20 == 0:
            print(f"    Ep {epoch:03d}  va={va_t:.4f}  "f"best={best_val:.4f}  pat={no_impr}/{LODO_PATIENCE}")

        if no_impr >= LODO_PATIENCE:
            print(f" Early stop ep {epoch}"); break

    open(ckpt_path + '.trained', 'w').write('ok')   # training finished -> safe to reuse as cache
    ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    state = ck.get("ema", ck["model"])
    ema_m.load_state_dict(state, strict=False)

    dice_a, mre_a = _eval_model(ema_m, te_ld_lodo, use_tta=True, domain_aware=True)
    print(f"  FINAL Dice={dice_a.mean():.4f}±{dice_a.std(ddof=1):.4f}  "f"MRE={mre_a.mean():.2f}±{mre_a.std(ddof=1):.2f}mm  "f"(N_seg={len(dice_a)} N_lmk={len(mre_a)})")
    return dice_a, mre_a


lodo_results = {}


import os, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr


def _find_clinical_csv(base_path):
    """Search for CSV files containing clinical measurements."""
    candidate_names = [
        "clinical", "measurement", "biometry",
        "hc", "ga", "ground_truth", "label",
        "annotation", "metadata", "info",
    ]
    search_dirs = [base_path]
    if os.path.isdir(base_path):
        search_dirs += [os.path.join(base_path, d)
                        for d in os.listdir(base_path)
                        if os.path.isdir(os.path.join(base_path, d))]
    for d in search_dirs:
        if not os.path.isdir(d): continue
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith(".csv"): continue
            fl = f.lower()
            if any(k in fl for k in candidate_names):
                return os.path.join(d, f)
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(".csv"):
                return os.path.join(d, f)
    return None


df_clinical = None


# ==========================================================================
# REPO INTEGRATION LAYER (LODO + cross-spacing)
# ==========================================================================
import os as _os, numpy as _np

def _set_lodo_globals(cfg, save_dir, ctx):
    g = globals()
    g['LODO_EPOCHS']=cfg['EPOCHS']; g['LODO_WARMUP']=cfg['WARMUP']; g['LODO_LR']=cfg['LR']
    g['LODO_WD']=cfg['WD']; g['LODO_ACCUM']=cfg['ACCUM']; g['LODO_PATIENCE']=cfg['PATIENCE']
    g['LODO_EMA']=cfg['EMA_DECAY']; g['LODO_DIR']=save_dir
    g['DEVICE']=DEVICE; g['DescentNet']=DescentNet
    g['_mk_loaders']=_mk_loaders; g['_eval_model']=_eval_model
    g['_subset']=_subset; g['move_batch']=move_batch
    g['SMOKE_TEST']=bool(ctx.get('smoke', False))
    _os.makedirs(save_dir, exist_ok=True)

def run_lodo(held_out, ctx, cfg, save_dir, resume=True):
    # engine.configure wires tr/va/te into _mk_loaders (used by _run_lodo)
    configure(ctx, cfg, save_dir, smoke=ctx.get('smoke', False))
    _set_lodo_globals(cfg, save_dir, ctx)
    dice, mre = _run_lodo(held_out, ctx['all_samples'])
    sd = lambda x: float(_np.std(x, ddof=1)) if len(x) > 1 else float('nan')
    return {'held_out': held_out,
            'test_dice_mean': float(_np.mean(dice)) if len(dice) else float('nan'), 'test_dice_std': sd(dice),
            'test_mre_mean':  float(_np.mean(mre)) if len(mre) else float('nan'), 'test_mre_std': sd(mre),
            'n_seg': int(len(dice)), 'n_lmk': int(len(mre))}

