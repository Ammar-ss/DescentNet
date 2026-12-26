"""losses.py - segmentation/landmark losses, soft-argmax, ablation loss."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def boundary_focal_dice_loss(pred, target, alpha=0.5, gamma=2.0, eps=1e-5):
    pred   = pred.float().clamp(min=eps, max=1.0 - eps)
    target = target.float()
    pt    = pred * target + (1 - pred) * (1 - target)
    focal = -((1 - pt) ** gamma) * torch.log(pt.clamp(min=eps))
    focal = focal.mean()
    inter = (pred * target).sum(dim=(2, 3))
    denom = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice  = 1 - (2 * inter + eps) / (denom + eps)
    dice  = dice.mean()
    # eroded here is the dilated background mask (not an erosion of the foreground).
    eroded   = F.max_pool2d(1 - target, 3, stride=1, padding=1)
    boundary = (target * eroded).clamp(0, 1)
    bce_w    = F.binary_cross_entropy(pred, target,
                                       weight=1 + 3 * boundary, reduction='mean')
    return alpha * focal + (1 - alpha) * dice + 0.1 * bce_w


def wing_loss(pred_coords, gt_coords, w=10.0, eps_w=2.0):
    C    = w - w * math.log(1 + w / eps_w)
    diff = torch.abs(pred_coords - gt_coords)
    return torch.where(diff < w, w * torch.log(1 + diff / eps_w), diff - C)


def soft_argmax(heatmaps):
    """Differentiable argmax via expectation under softmax distribution.
    heatmaps: (B, N, H, W) - raw logits. Probabilities would pass a second softmax here, which flattens the maps
    (the earlier error of SimCC-style and TokenPose-style).
    Returns: (B, N, 2) as [x, y] = [col, row] in heatmap pixel units.
    """
    B, N, H, W = heatmaps.shape
    hm = F.softmax(heatmaps.reshape(B, N, -1), dim=-1).reshape(B, N, H, W)
    ys = torch.arange(H, device=heatmaps.device, dtype=torch.float32)
    xs = torch.arange(W, device=heatmaps.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing='ij')
    cx = (hm * gx).sum(dim=(2, 3))
    cy = (hm * gy).sum(dim=(2, 3))
    return torch.stack([cx, cy], dim=-1)


def make_heatmap(coords_xy, H=32, W=32, sigma=1.5):
    """
    coords_xy : (B, N, 2)  [x, y] coordinates in 256-px image space
    Returns   : (B, N, H, W)  Gaussian heatmaps in [0, 1]
    """
    B, N, _ = coords_xy.shape
    # Scale GT coordinates from image space to heatmap space
    cx = coords_xy[..., 0] * (W / 256.0)   # x → column in heatmap
    cy = coords_xy[..., 1] * (H / 256.0)   # y → row in heatmap
    ys = torch.arange(H, device=coords_xy.device, dtype=torch.float32)
    xs = torch.arange(W, device=coords_xy.device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing='ij')
    gx = gx.unsqueeze(0).unsqueeze(0)   # (1, 1, H, W)
    gy = gy.unsqueeze(0).unsqueeze(0)
    dx = gx - cx.unsqueeze(-1).unsqueeze(-1)   # broadcast (B, N, H, W)
    dy = gy - cy.unsqueeze(-1).unsqueeze(-1)
    return torch.exp(-(dx ** 2 + dy ** 2) / (2 * sigma ** 2))


domain_ce = nn.CrossEntropyLoss(label_smoothing=0.1)


def compute_loss(out, batch, lam_aux=0.3, lam_lmk=1.0, lam_dom=0.05):
    device    = out['mask'].device
    loss_dict = {}
    out = dict(out)
    out['mask'] = torch.nan_to_num(out['mask'], nan=0.5, posinf=1.0, neginf=0.0
                                   ).clamp(1e-6, 1.0 - 1e-6)

    # Segmentation loss ─
    has_seg = batch['has_seg'].bool()
    L_seg = L_aux = torch.tensor(0.0, device=device)
    if has_seg.any():
        gt256 = F.interpolate(batch['mask'][has_seg], size=(256, 256), mode='nearest')
        L_seg = boundary_focal_dice_loss(out['mask'][has_seg], gt256)
        if out['aux1'] is not None:
            gt16  = F.interpolate(batch['mask'][has_seg], size=(16, 16), mode='nearest')
            gt32  = F.interpolate(batch['mask'][has_seg], size=(32, 32), mode='nearest')
            L_aux = (
                boundary_focal_dice_loss(torch.sigmoid(out['aux1'][has_seg]), gt16) +
                boundary_focal_dice_loss(torch.sigmoid(out['aux2'][has_seg]), gt32)
            ) * lam_aux
    loss_dict.update(seg=L_seg.item(), aux=L_aux.item())

    # Landmark loss 
    has_tp   = batch['has_lmk_tp'].bool()
    L_lmk_tp = torch.tensor(0.0, device=device)
    if has_tp.any():
        gt_tp  = batch['lmk_tp'][has_tp]                    # (N, 4, 2) image-space coords
        hm_tp  = out['heatmaps_tp'][has_tp]                 # (N, 4, 32, 32) raw logits
        valid  = batch['lmk_tp_valid'][has_tp]              # (N, 4) float mask

        # softmax brings hm_tp into [0,1] probability space before
        # computing MSE against the [0,1] Gaussian GT. Previously MSE(logits,
        # Gaussian) produced an extremely flat loss surface - gradient ≈ 0 and
        # the landmark decoder stopped learning after a few hundred steps.
        N_lmk          = hm_tp.shape[0]
        hm_tp_prob     = F.softmax(hm_tp.reshape(N_lmk, 4, -1), dim=-1).reshape_as(hm_tp)

        # sigma=1.5 (default in make_heatmap)
        hm_gt      = make_heatmap(gt_tp, H=32, W=32)   # sigma=1.5 via default
        # Normalize to sum=1 over spatial dims to match softmax(hm_tp) space.
        # Raw Gaussian sums to ~14 (2π·σ²) which creates a ~14× scale mismatch.
        hm_gt_flat = hm_gt.reshape(N_lmk, 4, -1)
        hm_gt      = (hm_gt_flat / hm_gt_flat.sum(dim=-1, keepdim=True).clamp(min=1e-8)).reshape_as(hm_gt) 
        # soft_argmax on raw logits
        pred_c = soft_argmax(hm_tp) * (256.0 / 32.0)   # scale to image space

        _, _, H_hm, W_hm = hm_tp.shape
        v_spatial      = valid.unsqueeze(-1).unsqueeze(-1)          # (N, 4, 1, 1)
        n_valid        = (v_spatial.sum() * H_hm * W_hm).clamp(min=1e-5)
        hm_mse         = (F.mse_loss(hm_tp_prob, hm_gt, reduction='none')
                          * v_spatial).sum() / n_valid

        wl_raw         = wing_loss(pred_c, gt_tp)
        v_coord        = valid.unsqueeze(-1)                         # (N, 4, 1)
        n_valid_coords = v_coord.sum().clamp(min=1e-5) * 2
        wing           = (wl_raw * v_coord).sum() / n_valid_coords

        L_lmk_tp = hm_mse + 0.1 * wing
    loss_dict['lmk_tp'] = L_lmk_tp.item()

    # Domain classification loss 
    L_dom = domain_ce(out['domain_logits'], batch['domain']) * lam_dom
    loss_dict['domain'] = L_dom.item()

    total = L_seg + L_aux + lam_lmk * L_lmk_tp + L_dom
    loss_dict['total'] = total.item()
    return total, loss_dict

