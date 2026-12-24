"""metrics.py - Dice/IoU/HD95, MRE, AoP, clinical operating points.

HD95 uses the standard boundary-to-boundary definition (see seg_metrics_full).
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr
try:
    from thop import profile as _thop_profile
    _HAS_THOP = True
except Exception:
    _HAS_THOP = False
from scipy.ndimage import distance_transform_edt, binary_dilation, binary_erosion
from scipy.optimize import brentq
from descentnet.config import DEVICE
from descentnet.utils import move_batch
from descentnet.losses import soft_argmax
from descentnet.data import (compute_ellipse_features, extract_ellipse_from_mask,
                              PIXEL_MM_DEFAULT)

PIXEL_MM        = 0.5
IMAGE_DIAG_PX   = np.sqrt(256.0**2 + 256.0**2)
LMK_NAMES       = ['PS1', 'PS2', 'FH1', 'FH2']
PCK_ALPHA       = 0.05
EST_HEAD_W_PX   = 128.0
BF_THRESH_PX    = 2
N_VIS           = 16
ECE_BINS        = 10
TTA_LMK_SWAP = [0, 1, 2, 3]


@torch.no_grad()
def tta_forward(model, image, domain_label=None, pixel_sizes=None):
    out_orig  = model(image, domain_label, pixel_sizes)      
    mask_orig = out_orig['mask']
    hm_orig   = out_orig['heatmaps_tp']

    img_flip = torch.flip(image, dims=[-1])
    out_flip  = model(img_flip, domain_label, pixel_sizes)    

    mask_flip = torch.flip(out_flip['mask'], dims=[-1])

    return {
        'mask':          (mask_orig + mask_flip) / 2.0,
        'heatmaps_tp':   hm_orig,
        'aux1':          out_orig['aux1'],
        'aux2':          out_orig['aux2'],
        'domain_logits': out_orig['domain_logits'],
    }
    


def _boundary_pixels(mask_b, k=3):
    struct = np.ones((k, k), dtype=bool)
    return mask_b & ~binary_erosion(mask_b, structure=struct, border_value=0)


def _surface(mask_b):
    """Outline pixels of a binary mask (4-connected erosion, as MedPy uses)."""
    from scipy.ndimage import generate_binary_structure
    return mask_b & ~binary_erosion(mask_b, structure=generate_binary_structure(2, 1), border_value=0)


def seg_metrics_full(pred_b, gt_b, eps=1e-5):
    inter  = int((pred_b & gt_b).sum())
    p_sum  = int(pred_b.sum()); g_sum = int(gt_b.sum())
    total  = pred_b.size
    tp, fp = inter, p_sum - inter
    fn, tn = g_sum - inter, total - p_sum - g_sum + inter

    dice = (2*inter + eps) / (p_sum + g_sum + eps)
    iou  = (inter + eps) / (int((pred_b | gt_b).sum()) + eps)
    sens = (tp + eps) / (tp + fn + eps)
    spec = (tn + eps) / (tn + fp + eps)

    if p_sum == 0 and g_sum == 0:
        hd95 = hd95_all = 0.0
    elif p_sum == 0 or g_sum == 0:
        hd95 = hd95_all = float(max(pred_b.shape))
    else:
        # HD95 as in MedPy's hd95: the 95th percentile of the symmetric distances between the two mask
        # outlines. Distances from every pixel inside the masks, as some code computes them, are mostly 0
        # and give values several times too small.
        sp      = _surface(pred_b); sg = _surface(gt_b)
        d_p2g   = distance_transform_edt(~sg)[sp]
        d_g2p   = distance_transform_edt(~sp)[sg]
        hd95    = float(np.percentile(np.concatenate([d_p2g, d_g2p]), 95))
        # the other definition of Finding 6, from every pixel inside the masks, kept only to show the difference
        hd95_all = float(np.percentile(np.concatenate([distance_transform_edt(~gt_b)[pred_b],
                                                       distance_transform_edt(~pred_b)[gt_b]]), 95))

    pb = _boundary_pixels(pred_b); gb = _boundary_pixels(gt_b)
    if pb.sum() == 0 and gb.sum() == 0:
        bf1 = 1.0
    elif pb.sum() == 0 or gb.sum() == 0:
        bf1 = 0.0
    else:
        dt_gb = distance_transform_edt(~gb)
        dt_pb = distance_transform_edt(~pb)
        prec  = float((dt_gb[pb] <= BF_THRESH_PX).mean())
        rec   = float((dt_pb[gb] <= BF_THRESH_PX).mean())
        bf1   = 2*prec*rec / (prec + rec + eps)

    d      = max(1, int(min(pred_b.shape) * 0.02))
    s_d    = np.ones((2*d+1, 2*d+1), dtype=bool)
    bnd_r  = binary_dilation(pb, s_d) | binary_dilation(gb, s_d)
    bnd_i  = int((pred_b & gt_b & bnd_r).sum())
    bnd_u  = int(((pred_b | gt_b) & bnd_r).sum())
    biou   = (bnd_i + eps) / (bnd_u + eps) if bnd_u > 0 else 1.0

    return dict(dice=float(dice), iou=float(iou), hd95=float(hd95), hd95_all_pixels=hd95_all,
                sensitivity=float(sens), specificity=float(spec),
                boundary_f1=float(bf1), boundary_iou=float(biou))


def lmk_metrics_full(pred_xy, gt_xy, valid_mask, pixel_mm=PIXEL_MM,
                     head_w_px=EST_HEAD_W_PX):
    nan_ret = dict(mre=np.nan, std_mre=np.nan, sdr2=np.nan,
                   sdr3=np.nan, sdr4=np.nan, nme=np.nan, pck=np.nan,
                   per_lmk_mre={n: np.nan for n in LMK_NAMES})
    if valid_mask.sum() == 0:
        return nan_ret
    d_px = np.linalg.norm(pred_xy[valid_mask] - gt_xy[valid_mask], axis=-1)
    d_mm = d_px * pixel_mm
    per  = {n: float(np.linalg.norm(pred_xy[i]-gt_xy[i])*pixel_mm)
            if valid_mask[i] else np.nan for i, n in enumerate(LMK_NAMES)}
    return dict(
        mre         = float(d_mm.mean()),
        std_mre     = float(d_mm.std(ddof=1)),
        sdr2        = float((d_mm < 2.0).mean()),
        sdr3        = float((d_mm < 3.0).mean()),
        sdr4        = float((d_mm < 4.0).mean()),
        nme         = float(d_px.mean() / IMAGE_DIAG_PX),
        pck         = float((d_px < PCK_ALPHA * head_w_px).mean()),
        per_lmk_mre = per,
    )


def _hc_bpd_ofd(mask_b, pixel_mm=PIXEL_MM):
    ell, ok = extract_ellipse_from_mask(mask_b.astype(np.uint8))
    if not ok:
        return np.nan, np.nan, np.nan
    return compute_ellipse_features(ell['a'], ell['b'], pixel_mm)


def _psfh_dist(xy_4x2, valid_4, pixel_mm=PIXEL_MM):
    if not (valid_4[0] and valid_4[1] and valid_4[2]):
        return np.nan
    ps = (xy_4x2[0] + xy_4x2[1]) / 2.0
    fh = (xy_4x2[2] + xy_4x2[3]) / 2.0 if valid_4[3] else xy_4x2[2]
    return float(np.linalg.norm(ps - fh) * pixel_mm)


def _hadlock_ga(hc_mm):
    hc_cm = hc_mm / 10.0
    f = lambda ga: -0.00122*ga**2 + 0.2446*ga - 2.555 - hc_cm
    try:
        return float(brentq(f, 10.0, 50.0))
    except Exception:
        return np.nan


def _ece(confs, accs, n_bins=ECE_BINS):
    bins = np.linspace(0, 1, n_bins + 1)
    ece  = 0.0; n = len(confs)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (confs >= lo) & (confs < hi)
        if m.sum() == 0: continue
        ece += m.sum() / n * abs(accs[m].mean() - confs[m].mean())
    return float(ece)


def _agg(lst, key):
    vals = [d[key] for d in lst if not np.isnan(d.get(key, np.nan))]
    return float(np.mean(vals)) if vals else np.nan

def _agg_std(lst, key):
    vals = [d[key] for d in lst if not np.isnan(d.get(key, np.nan))]
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else float('nan')
    

seg_res         = []
lmk_tp_res      = []
consist_res     = []
calib_conf      = []
calib_acc       = []
vis_seg_samples = []
vis_lmk_samples = []


def _pv(label, val, fmt='.4f', unit='', std=None):
    if np.isnan(val):
        s = 'N/A'
    elif std is not None and not np.isnan(std):
        s = f"{val:{fmt}} ± {std:{fmt}}{unit}"
    else:
        s = f"{val:{fmt}}{unit}"
    print(f"  {label:<32s} {s}")


def _icc21_numpy(pred_arr, gt_arr):
    n = len(pred_arr)
    if n < 3: return float('nan')
    k     = 2
    data  = np.stack([gt_arr, pred_arr], axis=1)
    grand = data.mean()
    row_m = data.mean(axis=1); col_m = data.mean(axis=0)
    SSb   = k * np.sum((row_m - grand) ** 2)
    SSr   = n * np.sum((col_m - grand) ** 2)
    SSt   = np.sum((data - grand) ** 2)
    SSe   = SSt - SSb - SSr
    MSb   = SSb / (n - 1)
    MSe   = SSe / max((n - 1) * (k - 1), 1e-12)
    MSr   = SSr / (k - 1)
    denom = MSb + (k - 1) * MSe + k * (MSr - MSe) / n
    if abs(denom) < 1e-12: return float('nan')
    return float(np.clip((MSb - MSe) / denom, -1.0, 1.0))


def _clinical_block(label, pred_list, gt_list):
    if len(pred_list) < 3:
        print(f'  {label}: N={len(pred_list)} (need ≥3)'); return
    pred    = np.array(pred_list); gt = np.array(gt_list)
    err     = np.abs(pred - gt);   diff = pred - gt
    mae     = err.mean()
    ba_bias = diff.mean(); ba_std = diff.std(ddof=1)
    loa_lo  = ba_bias - 1.96 * ba_std
    loa_hi  = ba_bias + 1.96 * ba_std
    r, _    = pearsonr(gt, pred)
    car2    = (err <= 2.0).mean() * 100
    car4    = (err <= 4.0).mean() * 100
    icc21   = _icc21_numpy(pred, gt)
    print(f'\n  {label}  (N={len(pred)})')
    print(f'    MAE           : {mae:.2f} mm')
    print(f'    Bland-Altman  : bias={ba_bias:+.2f} mm  LoA=[{loa_lo:.2f}, {loa_hi:.2f}] mm')
    print(f'    ICC(2,1)      : {icc21:.4f}')
    print(f'    Pearson r     : {r:.4f}')
    print(f'    Accept ≤2mm   : {car2:.1f}%   ≤4mm : {car4:.1f}%')


import numpy as np, torch, math
import torch.nn.functional as F

NATIVE_BY_DATASET = {'IUGC-2025': 512, 'IUGC': 512, 'IUGC-2024': 512}
WORK_SIZE = 256   # model working resolution

def _lmk_px_orig(pred_xy_256, dataset):
    """Scale a landmark coord from 256-space to the dataset's native px space."""
    native = NATIVE_BY_DATASET.get(dataset, WORK_SIZE)
    return pred_xy_256 * (native / float(WORK_SIZE))

def _aop_from_points(ps1, ps2, fh):
    """
    Angle of Progression (degrees): angle at the inferior symphysis apex
    between the pubic-symphysis long axis (PS1->PS2) and the line from the
    symphysis to the fetal-head tangent point (PS2->FH).
    ps1, ps2, fh : (x, y) in the SAME coordinate space (angle is scale-free).
    """
    v1 = np.array(ps1, float) - np.array(ps2, float)   # symphysis axis
    v2 = np.array(fh,  float) - np.array(ps2, float)    # to head tangent
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    cosang = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cosang))

@torch.no_grad()
def evaluate_comparable(model, loader, use_ema_tta=True):
    """Collect per-landmark MRE (px-orig + mm) and AoP error (deg)."""
    model.eval()
    # per-landmark radial errors, keyed by channel name, split by dataset scale
    per_lmk_px  = {k: [] for k in ['PS1', 'PS2', 'FH1', 'FH2']}
    per_lmk_mm  = {k: [] for k in ['PS1', 'PS2', 'FH1', 'FH2']}
    aop_pred, aop_gt = [], []

    for batch in loader:
        imgs = batch['image'].to(DEVICE)
        dom  = batch['domain'].to(DEVICE) if 'domain' in batch else None
        ps   = batch['pixel_size']
        out  = model(imgs, dom, ps.to(DEVICE) if torch.is_tensor(ps) else None)
        hm   = out['heatmaps_tp'] if 'heatmaps_tp' in out else out['heatmaps']
        pred = (soft_argmax(hm) * (WORK_SIZE / hm.shape[-1])).cpu().numpy()  # (B,4,2) in 256-space
        gt   = batch['lmk_tp'].numpy()            # (B,4,2) 256-space
        val  = batch['lmk_tp_valid'].numpy()      # (B,4)
        pxmm = ps.numpy() if torch.is_tensor(ps) else np.full(len(imgs), PIXEL_MM_DEFAULT)
        doms = batch['domain'].numpy() if 'domain' in batch else np.zeros(len(imgs), int)

        # dataset tag per sample (for native-px scaling); default -> work size
        dsets = batch.get('dataset_name', None)

        for b in range(pred.shape[0]):
            ds = None
            # infer IUGC by domain if dataset name not carried in batch
            # (domain 2 is IUGC 2025 in DOMAIN_MAP)
            if doms[b] == 2:
                ds = 'IUGC-2025'
            native = NATIVE_BY_DATASET.get(ds, WORK_SIZE)
            scale_px = native / float(WORK_SIZE)
            for i, key in enumerate(['PS1', 'PS2', 'FH1', 'FH2']):
                if val[b, i] > 0:
                    err256 = float(np.linalg.norm(pred[b, i] - gt[b, i]))  # px in 256-space
                    per_lmk_px[key].append(err256 * scale_px)              # -> native px
                    per_lmk_mm[key].append(err256 * float(pxmm[b]))        # -> mm
            # AoP: needs PS1, PS2, and a head-tangent point (FH1 train / FH2 val)
            fh_idx = 2 if val[b, 2] > 0 else (3 if val[b, 3] > 0 else None)
            if val[b, 0] > 0 and val[b, 1] > 0 and fh_idx is not None:
                a_pred = _aop_from_points(pred[b, 0], pred[b, 1], pred[b, fh_idx])
                a_gt_l = _aop_from_points(gt[b, 0],  gt[b, 1],  gt[b, fh_idx])
                if a_pred is not None and a_gt_l is not None:
                    aop_pred.append(a_pred); aop_gt.append(a_gt_l)
    return per_lmk_px, per_lmk_mm, np.array(aop_pred), np.array(aop_gt)


import numpy as np, torch

@torch.no_grad()
def eval_domain_mode(model, loader, mode='oracle'):
    """mode in {'oracle','predicted','blind'} -> (dice_arr, mre_arr)."""
    model.eval()
    dice_buf, mre_buf = [], []
    for batch in loader:
        batch = move_batch(batch, DEVICE)
        img   = batch['image']; ps = batch['pixel_size']
        if mode == 'oracle':
            dom = batch['domain']
        elif mode == 'blind':
            dom = None
        elif mode == 'predicted':
            # domain_logits are computed from the shared embedding and do NOT
            # depend on the gate choice, so a single blind pass yields them.
            probe = model(img, None, ps)
            dom   = probe['domain_logits'].argmax(dim=1)
        else:
            raise ValueError(mode)
        out = model(img, dom, ps)
        B = img.size(0)
        for b in range(B):
            if batch['has_seg'][b]:
                pm = out['mask'][b, 0].cpu().numpy() > 0.5
                gm = batch['mask'][b, 0].cpu().numpy() > 0.5
                dice_buf.append(seg_metrics_full(pm, gm)['dice'])
            if batch['has_lmk_tp'][b]:
                hm = out['heatmaps_tp'][b].unsqueeze(0)
                gc = batch['lmk_tp'][b].cpu().numpy()
                gv = batch['lmk_tp_valid'][b].cpu().numpy().astype(bool)
                pc = (soft_argmax(hm)[0] * (256. / 32.)).cpu().numpy()
                pxmm = float(batch['pixel_size'][b].item())
                if gv.any():
                    d = np.linalg.norm(pc[gv] - gc[gv], axis=-1) * pxmm
                    mre_buf.append(float(d.mean()))
    return np.array(dice_buf), np.array(mre_buf)


import numpy as np, torch, time


@torch.no_grad()
def bench_model(model, name, in_size=256, n_warmup=10, n_iter=50):
    model.eval().to(DEVICE)
    x  = torch.randn(1, 1, in_size, in_size, device=DEVICE)
    d  = torch.zeros(1, dtype=torch.long, device=DEVICE)
    ps = torch.full((1,), 0.5, device=DEVICE)

    # forward signature differs across baselines; try (x,d,ps) then (x)
    def _fwd():
        try:    return model(x, d, ps)
        except TypeError:
            try: return model(x, d)
            except TypeError: return model(x)

    params = sum(p.numel() for p in model.parameters()) / 1e6
    gflops = float('nan')
    if _HAS_THOP:
        try:
            macs, _ = _thop_profile(model, inputs=(x, d, ps), verbose=False)
            gflops = macs / 1e9
        except Exception:
            try:
                macs, _ = _thop_profile(model, inputs=(x,), verbose=False)
                gflops = macs / 1e9
            except Exception:
                pass
    # warmup
    for _ in range(n_warmup): _fwd()
    if torch.cuda.is_available(): torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter): _fwd()
    if torch.cuda.is_available(): torch.cuda.synchronize()
    ms  = (time.perf_counter() - t0) / n_iter * 1000.0
    fps = 1000.0 / ms if ms > 0 else float('nan')
    return dict(name=name, params_M=params, gflops=gflops, ms=ms, fps=fps)


eff_rows = []


import numpy as np, torch

_NBINS = 512
@torch.no_grad()
def seg_operating_points(model, loader):
    pos = np.zeros(_NBINS, dtype=np.float64)   # foreground prob histogram
    neg = np.zeros(_NBINS, dtype=np.float64)   # background prob histogram
    edges = np.linspace(0.0, 1.0, _NBINS + 1)
    model.eval()
    for batch in loader:
        batch = move_batch(batch, DEVICE)
        out = model(batch['image'], batch['domain'], batch['pixel_size'])
        B = batch['image'].size(0)
        for b in range(B):
            if not batch['has_seg'][b]:
                continue
            p = out['mask'][b, 0].detach().cpu().numpy().ravel()
            g = (batch['mask'][b, 0].detach().cpu().numpy().ravel() > 0.5)
            pos += np.histogram(p[g],  bins=edges)[0]
            neg += np.histogram(p[~g], bins=edges)[0]
    P, N = pos.sum(), neg.sum()
    if P == 0 or N == 0:
        return None
    # sweep threshold high->low; cumulative from the top bin
    tp = np.cumsum(pos[::-1])[::-1]      # predicted-positive-and-actual-positive
    fp = np.cumsum(neg[::-1])[::-1]
    tpr = tp / P                         # sensitivity
    fpr = fp / N
    spec = 1.0 - fpr
    # AUROC via trapezoid on (fpr, tpr) ordered by increasing fpr
    order = np.argsort(fpr)
    _trapz = getattr(np, 'trapezoid', getattr(np, 'trapz'))  # NumPy 2.x safe
    auroc = float(_trapz(tpr[order], fpr[order]))
    # Sensitivity at >=99% specificity
    ok = spec >= 0.99
    sens_at_99spec = float(tpr[ok].max()) if ok.any() else float('nan')
    # Specificity at >=99% sensitivity
    ok2 = tpr >= 0.99
    spec_at_99sens = float(spec[ok2].max()) if ok2.any() else float('nan')
    return dict(auroc=auroc, sens_at_99spec=sens_at_99spec,
                spec_at_99sens=spec_at_99sens, fpr=fpr, tpr=tpr)

def _aop3(ps1, ps2, fh):
    import math
    v1 = np.array(ps1, float) - np.array(ps2, float)
    v2 = np.array(fh,  float) - np.array(ps2, float)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6: return None
    return math.degrees(math.acos(float(np.clip(np.dot(v1, v2)/(n1*n2), -1, 1))))

@torch.no_grad()
def landmark_clinical(model, loader):
    err_mm, err_px = [], []
    aop_p, aop_g = [], []
    model.eval()
    for batch in loader:
        batch = move_batch(batch, DEVICE)
        out = model(batch['image'], batch['domain'], batch['pixel_size'])
        B = batch['image'].size(0)
        for b in range(B):
            if not batch['has_lmk_tp'][b]:
                continue
            hm = out['heatmaps_tp'][b].unsqueeze(0)
            pc = (soft_argmax(hm)[0] * (256./32.)).cpu().numpy()
            gc = batch['lmk_tp'][b].cpu().numpy()
            gv = batch['lmk_tp_valid'][b].cpu().numpy().astype(bool)
            pxmm = float(batch['pixel_size'][b].item())
            dom  = int(batch['domain'][b].item())
            scale_px = 2.0 if dom == 2 else 1.0   # IUGC 256->512 native px
            for i in range(4):
                if gv[i]:
                    e256 = float(np.linalg.norm(pc[i] - gc[i]))
                    err_px.append(e256 * scale_px)
                    err_mm.append(e256 * pxmm)
            fh_idx = 3 if gv[3] else None   # AoP uses the tangent point (FH2) in every dataset
            if gv[0] and gv[1] and fh_idx is not None:
                ap = _aop3(pc[0], pc[1], pc[fh_idx]); ag = _aop3(gc[0], gc[1], gc[fh_idx])
                if ap is not None and ag is not None:
                    aop_p.append(ap); aop_g.append(ag)
    return (np.array(err_mm), np.array(err_px),
            np.array(aop_p), np.array(aop_g))


CLINICAL_RESULTS = {}


