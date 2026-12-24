#!/usr/bin/env python
"""Explainability (XAI) analysis of a trained model.

    python scripts/explain.py                         # main model, seed 42
    python scripts/explain.py --name abl_A1 --n 3     # any finished run (3 images per dataset)

Writes runs/xai/<name>[@seed]/:
  figs/<id>.png        per image: prediction, Grad-CAM (mask, landmarks), occlusion (AoP, mask),
                       Integrated Gradients (mask, AoP), SHAP (mask, AoP), and that image's deletion test
  overview.png         a few images side by side, for a paper figure
  faithfulness.csv     deletion test per image and method: delete the 10% most important regions according
                       to each map and measure how much the prediction changes (higher = more faithful map)
  pointing.csv         do the maps point at the right anatomy?  (pointing game / mass inside the mask)
  sanity.csv           model-randomisation sanity check (Adebayo et al. 2018): a trustworthy map
                       changes when the weights are randomised (low Spearman rho)
  domain_label.csv     reliance on the dataset label: whole test set with the true label, no label,
                       the model's own predicted label, and a deliberately wrong label
  dras.csv             D-RAS per block: how strongly it modulates and whether that varies per image
  cdfr.csv             CDFR: its own dataset prediction and how different the per-dataset gates are
  uncertainty.csv      landmark heatmap spread (mm) vs actual error (mm)
  summary.md           all of the above in short tables

Methods
  Grad-CAM: gradients of a target w.r.t. a decoder layer (mask: sum of predicted foreground probability,
            layer --seg-layer; landmark k: max of heatmap k, layer --lmk-layer).
  Occlusion: a --patch px square (filled with the image mean) slides with stride patch/2; the map is the
            change in predicted AoP (degrees) and in the mask (1 - Dice vs the unoccluded mask).
  Integrated Gradients (Sundararajan et al. 2017): path integral of input gradients from a blurred copy of
            the image (--ig-blur px; Sturmfels et al. 2020), --ig-steps steps. A black baseline is not used:
            the stem's InstanceNorm makes the model blind to overall brightness, so IG from black collapses; targets: predicted-foreground mask probability and the predicted AoP
            (differentiable through the soft-argmax landmarks). Completeness error is reported.
  SHAP: Kernel SHAP (Lundberg & Lee 2017) on a --shap-grid x --shap-grid grid of image regions, regions
            "removed" by filling with the image mean, --shap-samples coalitions; targets: AoP and Dice vs
            the unperturbed mask. Shapley values satisfy efficiency exactly (they sum to the total change).
  Deletion test: each map is pooled to 8x8-px blocks; the top --del-frac blocks are filled with the image
            mean; compared with random block selection. Occlusion and SHAP use the same kind of perturbation
            as the test, which favours them slightly; Grad-CAM and IG do not.
  Not included: LRP (no established relevance rules for Mamba selective-scan layers; it would need a
            MambaLRP-style re-implementation of the blocks) and attention maps (the model has no attention
            layers; Mamba's implicit attention is inside the fused CUDA kernel).
  Landmark uncertainty: spatial standard deviation of each softmax heatmap, in mm.
"""
import argparse, csv, math, os, random, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
LMK = ['PS1', 'PS2', 'FH1', 'FH2']
CHUNK = 32          # images per forward pass for occlusion / SHAP / deletion (set by --chunk)


# ------------------------------------------------------------------ helpers
def resolve(mod, dotted):
    for part in dotted.split('.'):
        if not hasattr(mod, part): return None
        mod = getattr(mod, part)
    return mod


def aop_deg(ps1, ps2, fh):
    v1 = np.asarray(ps1, float) - np.asarray(ps2, float); v2 = np.asarray(fh, float) - np.asarray(ps2, float)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6: return float('nan')
    return math.degrees(math.acos(float(np.clip(v1 @ v2 / (n1 * n2), -1, 1))))


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


def norm01(x):
    x = np.asarray(x, float); lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def spearman(a, b):
    from scipy.stats import spearmanr
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
    if a.std() == 0 or b.std() == 0: return float('nan')
    return float(spearmanr(a, b).correlation)


def write_csv(path, rows):
    if not rows: return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)


# ------------------------------------------------------------------ model I/O
class Runner:
    def __init__(self, m, device, fwd_kw):
        self.m, self.device, self.kw = m, device, fwd_kw

    def __call__(self, img, dom, ps):
        return self.m(img, dom, ps, **self.kw)

    def predict(self, img, dom, ps):
        """img (B,1,H,W) -> mask prob (B,H,W), landmark xy in 256 px (B,4,2), heatmap probs (B,4,h,w)."""
        import torch
        from descentnet.losses import soft_argmax
        with torch.no_grad():
            o = self(img, dom, ps)
            hm = o['heatmaps_tp']
            xy = soft_argmax(hm) * (256.0 / hm.shape[-1])
            prob = torch.softmax(hm.flatten(2), -1).view_as(hm)
        return o['mask'][:, 0].cpu().numpy(), xy.cpu().numpy(), prob.cpu().numpy(), o


def gradcam(runner, layer, img, dom, ps, target_fn):
    """Grad-CAM of a scalar target(out) w.r.t. `layer`'s output; returns a 256x256 map in [0,1]."""
    import torch, torch.nn.functional as F
    store = {}
    def hook(_m, _i, out):
        out = out[0] if isinstance(out, (tuple, list)) else out
        out.retain_grad(); store['a'] = out
    h = layer.register_forward_hook(hook)
    try:
        runner.m.zero_grad(set_to_none=True)
        with torch.enable_grad():
            out = runner(img, dom, ps)
            t = target_fn(out)
            t.backward()
        a, g = store['a'], store['a'].grad
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=img.shape[-2:], mode='bilinear', align_corners=False)[0, 0]
        return norm01(cam.detach().cpu().numpy())
    finally:
        h.remove()


def occlusion(runner, img, dom, ps, base_mask, base_xy, patch, chunk=None):
    """Maps of |delta AoP| (deg) and 1-Dice vs the unoccluded prediction, 256x256."""
    import torch
    chunk = chunk or CHUNK; H, W = img.shape[-2:]; stride = max(1, patch // 2)
    fill = float(img.mean())
    ys = list(range(0, H - patch + 1, stride)); xs = list(range(0, W - patch + 1, stride))
    if ys[-1] != H - patch: ys.append(H - patch)          # cover the image border too
    if xs[-1] != W - patch: xs.append(W - patch)
    pos = [(y, x) for y in ys for x in xs]
    base_aop = aop_deg(base_xy[0], base_xy[1], base_xy[3])
    bm = base_mask > 0.5
    d_aop = np.zeros((H, W)); d_seg = np.zeros((H, W)); cnt = np.zeros((H, W))
    for i in range(0, len(pos), chunk):
        p = pos[i:i + chunk]
        batch = img.repeat(len(p), 1, 1, 1).clone()
        for j, (y, x) in enumerate(p): batch[j, :, y:y + patch, x:x + patch] = fill
        m, xy, _, _ = runner.predict(batch, dom.repeat(len(p)) if dom is not None else None, ps.repeat(len(p)))
        for j, (y, x) in enumerate(p):
            da = abs(aop_deg(xy[j, 0], xy[j, 1], xy[j, 3]) - base_aop)
            ds = 1.0 - dice(m[j] > 0.5, bm)
            d_aop[y:y + patch, x:x + patch] += 0.0 if da != da else da
            d_seg[y:y + patch, x:x + patch] += ds
            cnt[y:y + patch, x:x + patch] += 1
    cnt[cnt == 0] = 1
    return d_aop / cnt, d_seg / cnt


def _targets(o, fg):
    """Differentiable per-sample targets: foreground mask probability and predicted AoP (deg)."""
    import torch
    from descentnet.losses import soft_argmax
    hm = o['heatmaps_tp']; xy = soft_argmax(hm) * (256.0 / hm.shape[-1])
    v1 = xy[:, 0] - xy[:, 1]; v2 = xy[:, 3] - xy[:, 1]
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]; dot = (v1 * v2).sum(-1)
    return {'mask': (o['mask'][:, 0] * fg).sum((1, 2)), 'aop': torch.rad2deg(torch.atan2(cross.abs(), dot))}


def integrated_gradients(runner, img, dom, ps, fg, steps=50, chunk=None, baseline='blur', blur=10.0):
    """IG for the mask and AoP targets. Returns (maps, completeness errors).
    baseline 'blur' (default): the image blurred with a Gaussian of sigma `blur` px. A black (or any constant)
    baseline does not work for this model: the stem's InstanceNorm makes the output invariant to image
    brightness/contrast, so every point on the black->image path gives the same prediction and IG collapses."""
    import torch, cv2
    chunk = chunk or min(8, CHUNK)
    if baseline == 'black':
        base = torch.zeros_like(img)
    else:
        b = cv2.GaussianBlur(img[0, 0].detach().cpu().numpy().astype(np.float32), (0, 0), blur)
        base = torch.as_tensor(b, device=img.device, dtype=img.dtype)[None, None]
    alphas = (torch.arange(steps, device=img.device, dtype=img.dtype) + 0.5) / steps   # midpoint rule
    g = {'mask': torch.zeros_like(img), 'aop': torch.zeros_like(img)}
    for i in range(0, steps, chunk):
        a = alphas[i:i + chunk].view(-1, 1, 1, 1); n = a.shape[0]
        x = (base + a * (img - base)).detach().requires_grad_(True)
        with torch.enable_grad():
            t = _targets(runner(x, dom.repeat(n) if dom is not None else None, ps.repeat(n)), fg)
            gm, = torch.autograd.grad(t['mask'].sum(), x, retain_graph=True)
            ga, = torch.autograd.grad(t['aop'].sum(), x)
        g['mask'] += gm.sum(0, keepdim=True).detach(); g['aop'] += ga.sum(0, keepdim=True).detach()
    attr = {k: ((img - base) * v / steps)[0, 0].cpu().numpy() for k, v in g.items()}
    with torch.no_grad():
        f1 = _targets(runner(img, dom, ps), fg); f0 = _targets(runner(base, dom, ps), fg)
    err = {}
    for k in attr:
        tot = float(f1[k][0] - f0[k][0])
        err[k] = abs(float(attr[k].sum()) - tot) / (abs(tot) + 1e-8)
    return attr, err


def _perturb_eval(runner, img, dom, ps, masks, base_mask, base_xy, chunk=None):
    """masks: list of (H,W) bool arrays, True = replace by the image mean.
    Returns arrays of predicted AoP and Dice vs the unperturbed mask, one value per perturbation."""
    chunk = chunk or CHUNK; fill = float(img.mean()); bm = base_mask > 0.5; aops, dices = [], []
    import torch
    for i in range(0, len(masks), chunk):
        mm = masks[i:i + chunk]
        batch = img.repeat(len(mm), 1, 1, 1).clone()
        sel = torch.as_tensor(np.stack(mm), device=img.device)[:, None]
        batch = torch.where(sel, torch.full_like(batch, fill), batch)
        m, xy, _, _ = runner.predict(batch, dom.repeat(len(mm)) if dom is not None else None, ps.repeat(len(mm)))
        for j in range(len(mm)):
            aops.append(aop_deg(xy[j, 0], xy[j, 1], xy[j, 3])); dices.append(dice(m[j] > 0.5, bm))
    return np.array(aops, float), np.array(dices, float)


def kernel_shap(runner, img, dom, ps, base_mask, base_xy, grid=8, nsamples=400, seed=0):
    """Kernel SHAP over a grid of regions. Returns {'aop': map, 'dice': map} (signed Shapley values)."""
    H, W = img.shape[-2:]; M = grid * grid; ch, cw = H // grid, W // grid
    rng = np.random.default_rng(seed)
    ks = np.arange(1, M); pk = (M - 1) / (ks * (M - ks)); pk = pk / pk.sum()   # Shapley kernel over sizes
    Z = np.zeros((nsamples, M), bool)
    for r in range(nsamples):
        Z[r, rng.choice(M, rng.choice(ks, p=pk), replace=False)] = True
    Z = np.vstack([np.ones(M, bool), np.zeros(M, bool), Z])                    # full, empty, samples
    def to_mask(z):
        off = np.zeros((H, W), bool)
        for c in np.where(~z)[0]:
            r, q = divmod(c, grid); off[r * ch:(r + 1) * ch, q * cw:(q + 1) * cw] = True
        return off
    aops, dices = _perturb_eval(runner, img, dom, ps, [to_mask(z) for z in Z], base_mask, base_xy)
    base_aop = aop_deg(base_xy[0], base_xy[1], base_xy[3])
    aops = np.where(np.isnan(aops), base_aop, aops)
    out = {}
    for key, y in (('aop', aops), ('dice', dices)):
        full, empty = y[0], y[1]; tot = full - empty; Zs = Z[2:].astype(float); v = y[2:] - empty
        # efficiency constraint: phi_M = tot - sum(phi_1..M-1)
        A = Zs[:, :-1] - Zs[:, -1:]; b = v - Zs[:, -1] * tot
        phi = np.linalg.solve(A.T @ A + 1e-6 * np.eye(M - 1), A.T @ b)
        phi = np.append(phi, tot - phi.sum())
        out[key] = np.kron(phi.reshape(grid, grid), np.ones((ch, cw)))
    return out


def deletion_test(runner, img, dom, ps, base_mask, base_xy, maps, frac=0.1, block=8, n_random=5, seed=0):
    """maps: {method: (target, importance map)} with target 'aop' or 'dice'.
    Returns {method: change} (|AoP change| in deg, or 1 - Dice), plus 'random_aop'/'random_dice'."""
    H, W = img.shape[-2:]; gh, gw = H // block, W // block; k = max(1, int(round(frac * gh * gw)))
    def blocks_to_mask(idx):
        z = np.zeros(gh * gw, bool); z[idx] = True
        return np.kron(z.reshape(gh, gw), np.ones((block, block), bool)).astype(bool)
    names, masks = [], []
    for name, (target, mp) in maps.items():
        pooled = np.abs(np.asarray(mp, float))[:gh * block, :gw * block].reshape(gh, block, gw, block).mean((1, 3))
        names.append((name, target)); masks.append(blocks_to_mask(np.argsort(pooled.ravel())[::-1][:k]))
    rng = np.random.default_rng(seed)
    for r in range(n_random):
        masks.append(blocks_to_mask(rng.permutation(gh * gw)[:k])); names.append(('random', None))
    aops, dices = _perturb_eval(runner, img, dom, ps, masks, base_mask, base_xy)
    base_aop = aop_deg(base_xy[0], base_xy[1], base_xy[3])
    res, ra, rd = {}, [], []
    for (name, target), a, d in zip(names, aops, dices):
        da = abs(a - base_aop) if a == a else float('nan')
        if name == 'random': ra.append(da); rd.append(1 - d)
        else: res[name] = da if target == 'aop' else 1 - d
    res['random_aop'] = float(np.nanmean(ra)); res['random_dice'] = float(np.mean(rd))
    return res


def randomised_copy(m):
    """Model-randomisation test: same architecture, re-initialised weights."""
    import copy, torch
    r = copy.deepcopy(m)
    torch.manual_seed(0)
    for mod in r.modules():
        if hasattr(mod, 'reset_parameters') and mod is not r:
            try: mod.reset_parameters()
            except Exception: pass
    with torch.no_grad():   # parameters without reset_parameters (e.g. inside Mamba): small noise
        for p in r.parameters():
            if p.dim() > 1: p.add_(torch.randn_like(p) * p.std().clamp(min=1e-3))
    return r


# ------------------------------------------------------------------ module inspection
def inspect_dras(model, loader, device, max_batches):
    """Relative modulation ||mod-seq||/||seq|| and direction gates per D-RAS module, per image."""
    import torch
    from descentnet.models import DynamicRAS
    mods = [(n, m) for n, m in model.named_modules() if isinstance(m, DynamicRAS)]
    if not mods: return [], []
    rec = {n: [] for n, _ in mods}; hooks = []
    def mk(name):
        def h(_m, inp, out):
            seq = inp[0]; mod, gates = out
            rel = ((mod - seq).flatten(1).norm(dim=1) / seq.flatten(1).norm(dim=1).clamp(min=1e-8))
            for b in range(seq.shape[0]):
                rec[name].append((float(rel[b]), gates[b].detach().cpu().numpy().tolist()))
        return h
    for n, m in mods: hooks.append(m.register_forward_hook(mk(n)))
    dsets = []
    try:
        with torch.no_grad():
            for i, batch in enumerate(loader):
                if i >= max_batches: break
                model(batch['image'].to(device), batch['domain'].to(device), batch['pixel_size'].to(device))
                dsets += batch['_dataset']
    finally:
        for h in hooks: h.remove()
    rows, per_image = [], []
    for n, vals in rec.items():
        rel = np.array([v[0] for v in vals]); g = np.array([v[1] for v in vals])
        row = {'module': n, 'images': len(rel), 'rel_mod_mean': rel.mean(), 'rel_mod_std_across_images': rel.std()}
        for k, dn in enumerate(['right', 'left', 'up', 'down']):
            row[f'gate_{dn}_mean'] = g[:, k].mean(); row[f'gate_{dn}_std'] = g[:, k].std()
        for ds in sorted(set(dsets)):
            idx = [i for i, d in enumerate(dsets[:len(rel)]) if d == ds]
            if idx: row[f'rel_mod_{ds}'] = rel[idx].mean()
        rows.append(row)
    return rows, dsets


def inspect_cdfr(model, loader, device, max_batches):
    """CDFR's own dataset prediction and how different the per-dataset channel gates are."""
    import torch
    cd = getattr(model, 'cdfr', None)
    if cd is None or not hasattr(cd, 'gates'): return []
    store = []
    def h(_m, inp, out):
        x = inp[0]
        with torch.no_grad():
            e = cd.shared_mlp(cd.refine(x))
            g = torch.stack([gk(e) for gk in cd.gates], 1)          # (B, D, C)
            store.append((out[1].softmax(-1).cpu().numpy(), g.cpu().numpy()))
    hk = cd.register_forward_hook(h)
    doms, dsets = [], []
    try:
        with torch.no_grad():
            for i, batch in enumerate(loader):
                if i >= max_batches: break
                model(batch['image'].to(device), batch['domain'].to(device), batch['pixel_size'].to(device))
                doms += batch['domain'].tolist(); dsets += batch['_dataset']
    finally:
        hk.remove()
    probs = np.concatenate([s[0] for s in store]); gates = np.concatenate([s[1] for s in store])
    D = gates.shape[1]; rows = []
    for ds in sorted(set(dsets)):
        idx = [i for i, d in enumerate(dsets) if d == ds]
        true = doms[idx[0]]
        row = {'dataset': ds, 'images': len(idx), 'domain_index': true,
               'cdfr_predicts_correct_domain': float((probs[idx].argmax(1) == true).mean())}
        for a in range(D):
            for b in range(a + 1, D):
                row[f'gate_diff_d{a}_vs_d{b}'] = float(np.abs(gates[idx, a] - gates[idx, b]).mean())
        row['gate_mean_own_domain'] = float(gates[idx, true].mean())
        rows.append(row)
    return rows


def domain_label_reliance(runner, loader, device, n_domains=3):
    """Whole test set evaluated with true / no / predicted / wrong dataset label."""
    import torch
    from descentnet.metrics import seg_metrics_full
    modes = ['true', 'none', 'predicted', 'wrong']
    res = {m: {'dice': [], 'mre': [], 'aop_err': []} for m in modes}
    with torch.no_grad():
        for batch in loader:
            img = batch['image'].to(device); ps = batch['pixel_size'].to(device); dom = batch['domain'].to(device)
            pred_dom = runner(img, None, ps)['domain_logits'].argmax(-1)
            labels = {'true': dom, 'none': None, 'predicted': pred_dom, 'wrong': (dom + 1) % n_domains}
            for mode, lab in labels.items():
                m, xy, _, _ = runner.predict(img, lab, ps)
                for b in range(img.shape[0]):
                    if bool(batch['has_seg'][b]):
                        res[mode]['dice'].append(seg_metrics_full(m[b] > 0.5, batch['mask'][b, 0].numpy() > 0.5)['dice'])
                    if bool(batch['has_lmk_tp'][b]):
                        gt = batch['lmk_tp'][b].numpy(); v = batch['lmk_tp_valid'][b].numpy() > 0
                        pxmm = float(batch['pixel_size'][b])
                        e = [np.linalg.norm(xy[b, k] - gt[k]) * pxmm for k in range(4) if v[k]]
                        if e: res[mode]['mre'].append(np.mean(e))
                        if v[0] and v[1] and v[3]:
                            res[mode]['aop_err'].append(abs(aop_deg(xy[b, 0], xy[b, 1], xy[b, 3]) - aop_deg(gt[0], gt[1], gt[3])))
    out = []
    for mode in modes:
        r = res[mode]
        out.append({'label_given': mode, 'n_seg': len(r['dice']), 'dice_mean': float(np.mean(r['dice'])) if r['dice'] else float('nan'),
                    'n_lmk': len(r['mre']), 'mre_mm_mean': float(np.mean(r['mre'])) if r['mre'] else float('nan'),
                    'aop_abs_err_deg_mean': float(np.nanmean(r['aop_err'])) if r['aop_err'] else float('nan')})
    return out


def landmark_uncertainty(runner, loader, device):
    import torch
    rows = []
    with torch.no_grad():
        for batch in loader:
            if not bool(batch['has_lmk_tp'].any()): continue
            img = batch['image'].to(device); ps = batch['pixel_size'].to(device); dom = batch['domain'].to(device)
            _, xy, prob, _ = runner.predict(img, dom, ps)
            h, w = prob.shape[-2:]; sc = 256.0 / w
            gy, gx = np.mgrid[0:h, 0:w]
            for b in range(img.shape[0]):
                if not bool(batch['has_lmk_tp'][b]): continue
                gt = batch['lmk_tp'][b].numpy(); v = batch['lmk_tp_valid'][b].numpy() > 0; pxmm = float(batch['pixel_size'][b])
                for k in range(4):
                    if not v[k]: continue
                    p = prob[b, k]; mx = (p * gx).sum(); my = (p * gy).sum()
                    spread = math.sqrt(max((p * ((gx - mx) ** 2 + (gy - my) ** 2)).sum(), 0)) * sc * pxmm
                    rows.append({'dataset': batch['_dataset'][b], 'landmark': LMK[k], 'spread_mm': spread,
                                 'error_mm': float(np.linalg.norm(xy[b, k] - gt[k]) * pxmm)})
    return rows


# ------------------------------------------------------------------ figures
def figure(path, img, gt_mask, mask, gt_xy, gt_v, xy, cam_seg, cams_lmk, occ_aop, occ_seg, title,
           extra=None, note=None):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cols = ['red', 'orange', 'deepskyblue', 'cyan']
    panels = [('Prediction', None), ('Grad-CAM: mask', cam_seg), ('Grad-CAM: landmarks', cams_lmk),
              ('Occlusion: AoP change (deg)', occ_aop), ('Occlusion: mask change (1-Dice)', occ_seg)]
    extra = extra or []
    rows = 2 if (extra or note) else 1
    fig, axes = plt.subplots(rows, len(panels), figsize=(3.3 * len(panels), 3.6 * rows), squeeze=False)
    for j, (t, m) in enumerate(extra[:len(panels)]):
        ax = axes[1][j]; ax.imshow(img, cmap='gray', vmin=0, vmax=1); ax.axis('off'); ax.set_title(t, fontsize=8)
        if m is not None: ax.imshow(m, cmap='jet', alpha=0.45)
        if 'AoP' in t:
            for k in (0, 1, 3):
                if gt_v[k]: ax.plot(*gt_xy[k], 'o', mfc='none', mec=cols[k], ms=8, mew=1.4)
    if rows == 2:
        for j in range(len(extra), len(panels)): axes[1][j].axis('off')
        if note and len(extra) < len(panels):
            axes[1][-1].text(0.0, 0.95, note, fontsize=7, va='top', family='monospace', transform=axes[1][-1].transAxes)
    for ax, (t, m) in zip(axes[0], panels):
        ax.imshow(img, cmap='gray', vmin=0, vmax=1); ax.axis('off'); ax.set_title(t, fontsize=8)
        if m is not None:
            im = ax.imshow(m, cmap='jet', alpha=0.45)
            if 'Occlusion' in t: fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)
        if t == 'Prediction':
            if gt_mask is not None and gt_mask.any(): ax.contour(gt_mask, levels=[0.5], colors='lime', linewidths=0.8)
            ax.contour(mask, levels=[0.5], colors='yellow', linewidths=0.8, linestyles='dashed')
        if t in ('Prediction', 'Grad-CAM: landmarks', 'Occlusion: AoP change (deg)'):
            for k in range(4):
                if gt_v[k]: ax.plot(*gt_xy[k], 'o', mfc='none', mec=cols[k], ms=8, mew=1.4)
                if gt_v[k] or t == 'Prediction': ax.plot(*xy[k], 'x', color=cols[k], ms=6, mew=1.6)
    fig.suptitle(title + '   (rings = ground truth, x = prediction; green = true mask, yellow dashed = predicted)', fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93 if rows == 1 else 0.965)); fig.savefig(path, dpi=120); plt.close(fig)


# ------------------------------------------------------------------ main
def main(argv=None, setup_fn=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='main'); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--n', type=int, default=3, help='images per dataset for maps/figures')
    ap.add_argument('--patch', type=int, default=24, help='occlusion patch size (px of the 256x256 image)')
    ap.add_argument('--seg-layer', default='sd2'); ap.add_argument('--lmk-layer', default='ld3')
    ap.add_argument('--radius', type=float, default=12.0, help='pointing-game radius (px)')
    ap.add_argument('--max-batches', type=int, default=10**9, help='limit for whole-test-set analyses')
    ap.add_argument('--save-root', default=None)
    ap.add_argument('--ig-steps', type=int, default=50);
    ap.add_argument('--ig-baseline', choices=['blur', 'black'], default='blur'); ap.add_argument('--ig-blur', type=float, default=10.0)
    ap.add_argument('--no-ig', action='store_true')
    ap.add_argument('--shap-grid', type=int, default=8); ap.add_argument('--shap-samples', type=int, default=400)
    ap.add_argument('--chunk', type=int, default=None, help='images per pass (default 32 on a GPU, 1 on a CPU); lower it if the memory runs out')
    ap.add_argument('--no-shap', action='store_true'); ap.add_argument('--del-frac', type=float, default=0.1)
    a = ap.parse_args(argv)

    import torch, cv2
    global CHUNK
    CHUNK = a.chunk or (32 if torch.cuda.is_available() else 1)
    from torch.utils.data import DataLoader
    from descentnet import config as C
    from descentnet.data import DNDataset, setup
    from evaluate import build, load_weights
    if a.name.startswith(('seg_', 'lmk_')):
        raise SystemExit('explain.py needs a model that predicts both the mask and the landmarks '
                         '(main, abl_*, joint_*); seg_/lmk_ baselines only do one task.')
    save_root = a.save_root or C.SAVE_ROOT; device = C.DEVICE
    run_dir = os.path.join(save_root, f'seed{a.seed}', a.name)
    m, tag, key, fwd_kw = build(a.name)
    ck = os.path.join(run_dir, f'{tag}_best.pth')
    if not os.path.exists(ck): raise SystemExit(f'no checkpoint at {ck}')
    miss, unexp = load_weights(m, ck, key, device)
    if miss or unexp: print(f'WARNING: {miss} missing / {unexp} unexpected weight keys')
    m.eval().to(device); runner = Runner(m, device, fwd_kw)
    label = a.name if a.seed == 42 else f'{a.name}@{a.seed}'
    out = os.path.join(save_root, 'xai', label); os.makedirs(os.path.join(out, 'figs'), exist_ok=True)
    for f in os.listdir(os.path.join(out, 'figs')):          # remove figures from an earlier run
        if f.endswith('.png'): os.remove(os.path.join(out, 'figs', f))

    split_seed = C.CFG.get('SPLIT_SEED'); split_seed = 42 if split_seed is None else int(split_seed)
    te = (setup_fn or setup)(seed=split_seed, smoke=False)['te']
    ds_names = [s.get('dataset', '?') for s in te]

    class Tagged(DNDataset):           # carry the dataset name through the loader
        def __getitem__(self, i):
            d = super().__getitem__(i); d['_dataset'] = ds_names[i]; return d
    loader = DataLoader(Tagged(te, augment=False), batch_size=8, shuffle=False, num_workers=0)
    print(f'{label}: {len(te)} test images')

    # ---- whole-test-set analyses
    rel = domain_label_reliance(runner, loader, device); write_csv(os.path.join(out, 'domain_label.csv'), rel)
    print('domain label reliance done')
    unc = landmark_uncertainty(runner, loader, device); write_csv(os.path.join(out, 'uncertainty.csv'), unc)
    dras, _ = inspect_dras(m, loader, device, a.max_batches); write_csv(os.path.join(out, 'dras.csv'), dras)
    cdfr = inspect_cdfr(m, loader, device, a.max_batches); write_csv(os.path.join(out, 'cdfr.csv'), cdfr)
    print('module inspection done')

    # ---- per-image maps on a few images per dataset
    rng = random.Random(0); picks = []
    for ds in sorted(set(ds_names)):
        idx = [i for i, d in enumerate(ds_names) if d == ds]
        lab = [i for i in idx if te[i].get('task', {}).get('has_landmarks')
               or te[i].get('task', {}).get('has_segmentation')
               or any(v is not None for v in (te[i].get('landmarks') or {}).values())]
        idx = lab or idx                 # prefer images that have ground truth to score against
        picks += rng.sample(idx, min(a.n, len(idx)))
    seg_layer = resolve(m, a.seg_layer); lmk_layer = resolve(m, a.lmk_layer)
    if seg_layer is None or lmk_layer is None:
        print(f'Grad-CAM skipped: layer "{a.seg_layer}" or "{a.lmk_layer}" not found in this model (use --seg-layer/--lmk-layer)')
    rand = randomised_copy(m).eval().to(device) if seg_layer is not None else None
    rrunner = Runner(rand, device, fwd_kw) if rand is not None else None
    fd = Tagged(te, augment=False); point_rows, sanity_rows, overview = [], [], []
    faith_rows, ig_err_rows = [], []
    for i in picks:
        it = fd[i]; s = te[i]
        img = it['image'][None].to(device); ps = it['pixel_size'][None].to(device); dom = it['domain'][None].to(device)
        mask, xy, _, _ = runner.predict(img, dom, ps); mask, xy = mask[0], xy[0]
        gt_mask = it['mask'][0].numpy() > 0.5 if bool(it['has_seg']) else None
        gt_xy = it['lmk_tp'].numpy(); gt_v = (it['lmk_tp_valid'].numpy() > 0) & bool(it['has_lmk_tp'])
        cam_seg = cams = None; cam_k = {}
        if seg_layer is not None:
            fg = torch.tensor(mask > 0.5, device=device)
            seg_t = lambda o: (o['mask'][0, 0] * fg).sum() if fg.any() else o['mask'][0, 0].sum()
            cam_seg = gradcam(runner, seg_layer, img, dom, ps, seg_t)
            for k in range(4):
                cam_k[k] = gradcam(runner, lmk_layer, img, dom, ps, lambda o, k=k: o['heatmaps_tp'][0, k].max())
            shown = [k for k in range(4) if gt_v[k]] or list(range(4))
            cams = np.max([cam_k[k] for k in shown], axis=0)
            # sanity check: same maps for the randomised model
            r_seg = gradcam(rrunner, resolve(rand, a.seg_layer), img, dom, ps,
                            lambda o: o['mask'][0, 0].sum())
            r_l = gradcam(rrunner, resolve(rand, a.lmk_layer), img, dom, ps, lambda o: o['heatmaps_tp'][0, 3].max())
            sanity_rows.append({'image': s.get('id'), 'dataset': ds_names[i],
                                'rho_mask_cam_trained_vs_random': spearman(cv2.resize(cam_seg, (64, 64)), cv2.resize(r_seg, (64, 64))),
                                'rho_fh2_cam_trained_vs_random': spearman(cv2.resize(cam_k[3], (64, 64)), cv2.resize(r_l, (64, 64)))})
        occ_aop, occ_seg = occlusion(runner, img, dom, ps, mask, xy, a.patch)
        fgt = torch.tensor(mask > 0.5, device=device, dtype=img.dtype)
        if not bool(fgt.any()): fgt = torch.ones_like(fgt)
        extra, dmaps, ig, sh = [], {}, None, None
        if not a.no_ig:
            ig, ig_err = integrated_gradients(runner, img, dom, ps, fgt, steps=a.ig_steps,
                                              baseline=a.ig_baseline, blur=a.ig_blur)
            ig_err_rows.append({'image': s.get('id'), 'dataset': ds_names[i],
                                'ig_completeness_err_mask': ig_err['mask'], 'ig_completeness_err_aop': ig_err['aop']})
            sm = lambda x: norm01(cv2.GaussianBlur(np.abs(x).astype(np.float32), (0, 0), 3))
            if rrunner is not None and sanity_rows:      # sanity check for IG too
                r_ig, _ = integrated_gradients(rrunner, img, dom, ps, fgt, steps=max(8, a.ig_steps // 2),
                                               baseline=a.ig_baseline, blur=a.ig_blur)
                sanity_rows[-1]['rho_mask_ig_trained_vs_random'] = spearman(cv2.resize(sm(ig['mask']), (64, 64)),
                                                                            cv2.resize(sm(r_ig['mask']), (64, 64)))
            extra += [('Integrated Gradients: mask', sm(ig['mask'])), ('Integrated Gradients: AoP', sm(ig['aop']))]
            dmaps['ig_mask'] = ('dice', ig['mask']); dmaps['ig_aop'] = ('aop', ig['aop'])
        if not a.no_shap:
            sh = kernel_shap(runner, img, dom, ps, mask, xy, grid=a.shap_grid, nsamples=a.shap_samples)
            extra += [('SHAP: mask (|value|)', norm01(np.abs(sh['dice']))), ('SHAP: AoP (|value|, deg)', np.abs(sh['aop']))]
            dmaps['shap_mask'] = ('dice', sh['dice']); dmaps['shap_aop'] = ('aop', sh['aop'])
        if cam_seg is not None:
            dmaps['gradcam_mask'] = ('dice', cam_seg)
            dmaps['gradcam_aop'] = ('aop', np.max([cam_k[0], cam_k[1], cam_k[3]], axis=0))
        dmaps['occlusion_mask'] = ('dice', occ_seg); dmaps['occlusion_aop'] = ('aop', occ_aop)
        dres = deletion_test(runner, img, dom, ps, mask, xy, dmaps, frac=a.del_frac)
        faith_rows.append({'image': s.get('id'), 'dataset': ds_names[i], **dres})
        note = (f'Deletion test (top {a.del_frac:.0%} removed)\n\n|AoP change| (deg):\n' +
                ''.join(f'  {n[:-4]:<13s}{dres[n]:6.2f}\n' for n in dmaps if n.endswith('_aop')) +
                f"  {'random':<13s}{dres['random_aop']:6.2f}\n\nmask change (1-Dice):\n" +
                ''.join(f'  {n[:-5]:<13s}{dres[n]:6.3f}\n' for n in dmaps if n.endswith('_mask')) +
                f"  {'random':<13s}{dres['random_dice']:6.3f}")
        # pointing game / mass inside the mask
        row = {'image': s.get('id'), 'dataset': ds_names[i]}
        for k in range(4):
            if not gt_v[k] or not cam_k: continue
            yy, xx = np.unravel_index(np.argmax(cam_k[k]), cam_k[k].shape)
            row[f'gradcam_hit_{LMK[k]}'] = int(np.hypot(xx - gt_xy[k][0], yy - gt_xy[k][1]) <= a.radius)
        if gt_v[0] and gt_v[1] and gt_v[3]:
            peaks = [('occlusion', occ_aop, a.radius + a.patch / 2)]
            if ig is not None: peaks.append(('ig', cv2.GaussianBlur(np.abs(ig['aop']).astype(np.float32), (0, 0), 3), a.radius))
            if sh is not None: peaks.append(('shap', np.abs(sh['aop']), a.radius + 256 / a.shap_grid / 2))
            for nm, mp, rad in peaks:
                if mp.max() <= 0: continue
                yy, xx = np.unravel_index(np.argmax(mp), mp.shape)
                d = min(np.hypot(xx - gt_xy[k][0], yy - gt_xy[k][1]) for k in (0, 1, 3))
                row[f'{nm}_aop_peak_near_PS_or_FH2'] = int(d <= rad)
        if gt_mask is not None and gt_mask.any():
            roi = cv2.dilate(gt_mask.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
            if cam_seg is not None: row['gradcam_mask_mass_in_roi'] = float(cam_seg[roi].sum() / max(cam_seg.sum(), 1e-8))
            row['occlusion_mask_mass_in_roi'] = float(occ_seg[roi].sum() / max(occ_seg.sum(), 1e-8))
            if ig is not None:
                v = np.abs(ig['mask']); row['ig_mask_mass_in_roi'] = float(v[roi].sum() / max(v.sum(), 1e-8))
            if sh is not None:
                v = np.abs(sh['dice']); row['shap_mask_mass_in_roi'] = float(v[roi].sum() / max(v.sum(), 1e-8))
            row['roi_area_fraction'] = float(roi.mean())
        point_rows.append(row)
        title = f"{ds_names[i]} | {s.get('id')}"
        p = os.path.join(out, 'figs', f"{ds_names[i]}_{str(s.get('id')).replace('/', '_')}.png")
        figure(p, it['image'][0].numpy(), gt_mask, mask, gt_xy, gt_v, xy, cam_seg, cams, occ_aop, occ_seg, title,
               extra=extra, note=note)
        overview.append(p); print(f'  map {len(overview)}/{len(picks)}: {title}', flush=True)
    write_csv(os.path.join(out, 'pointing.csv'), point_rows); write_csv(os.path.join(out, 'sanity.csv'), sanity_rows)
    write_csv(os.path.join(out, 'faithfulness.csv'), faith_rows); write_csv(os.path.join(out, 'ig_completeness.csv'), ig_err_rows)

    # overview figure: first image of each dataset stacked
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.image as mpimg
        firsts, seen = [], set()
        for p in overview:
            ds = os.path.basename(p).split('_')[0]
            if ds not in seen: seen.add(ds); firsts.append(p)
        ims = [mpimg.imread(p) for p in firsts]
        fig, axs = plt.subplots(len(ims), 1, figsize=(16, sum(16 * im.shape[0] / im.shape[1] for im in ims)))
        for ax, im in zip(np.atleast_1d(axs), ims): ax.imshow(im); ax.axis('off')
        fig.tight_layout(); fig.savefig(os.path.join(out, 'overview.png'), dpi=110); plt.close(fig)
    except Exception as e:
        print('overview figure skipped:', e)

    # ---- summary
    from scipy.stats import spearmanr
    L = [f'# XAI summary: {label}', '']
    L += ['## Reliance on the dataset label (whole test set)', '',
          '| Label given to the model | Dice | Landmark MRE (mm) | AoP error (deg) |', '|---|---|---|---|']
    for r in rel:
        L.append(f"| {r['label_given']} | {r['dice_mean']:.4f} | {r['mre_mm_mean']:.2f} | {r['aop_abs_err_deg_mean']:.2f} |")
    L += ['', 'A large drop from "true" to "none"/"predicted" means the model depends on being told the dataset.', '']
    if point_rows:
        L += ['## Do the maps point at the right anatomy?', '', '| Measure | Mean | n |', '|---|---|---|']
        for k in sorted({k for r in point_rows for k in r if k not in ('image', 'dataset')}):
            v = [r[k] for r in point_rows if k in r]
            L.append(f'| {k} | {np.mean(v):.3f} | {len(v)} |')
        L += ['', 'Hit rates: fraction of images whose map peak lies within the radius of the true landmark. '
              'Mass in ROI: share of the map inside the true mask dilated by 10 px (compare with roi_area_fraction, the share a uniform map would get).', '']
    if faith_rows:
        L += [f'## Faithfulness: deletion test (top {a.del_frac:.0%} of each map removed, n={len(faith_rows)} images)', '',
              '| Map | AoP change (deg) | x random | Mask change (1-Dice) | x random |', '|---|---|---|---|---|']
        ra = np.nanmean([r['random_aop'] for r in faith_rows]); rd = np.mean([r['random_dice'] for r in faith_rows])
        for meth in ('gradcam', 'ig', 'shap', 'occlusion'):
            ka, kd = f'{meth}_aop', f'{meth}_mask'
            if ka not in faith_rows[0]: continue
            va = np.nanmean([r[ka] for r in faith_rows]); vd = np.mean([r[kd] for r in faith_rows])
            L.append(f'| {meth} | {va:.2f} | {va / max(ra, 1e-8):.1f} | {vd:.4f} | {vd / max(rd, 1e-8):.1f} |')
        L.append(f'| random | {ra:.2f} | 1.0 | {rd:.4f} | 1.0 |')
        L += ['', 'A faithful map identifies regions the prediction really depends on, so removing them changes the '
              'prediction much more than removing random regions (x random well above 1). Occlusion and SHAP are '
              'computed with the same kind of perturbation as this test, which favours them slightly.', '']
        if ig_err_rows:
            em = np.median([r['ig_completeness_err_mask'] for r in ig_err_rows]); ea = np.median([r['ig_completeness_err_aop'] for r in ig_err_rows])
            L += [f'IG completeness error (median relative): mask {em:.3f}, AoP {ea:.3f}. Below ~0.1 means the attributions '
                  'add up to the prediction change; a larger value means the target changes abruptly along the path from '
                  'the blurred image, so treat that IG map as qualitative, or raise --ig-steps.', '']
    if sanity_rows:
        L += ['## Sanity check (randomised weights)', '']
        for k in ('rho_mask_cam_trained_vs_random', 'rho_fh2_cam_trained_vs_random', 'rho_mask_ig_trained_vs_random'):
            v = [r[k] for r in sanity_rows if k in r and r[k] == r[k]]
            if v:
                rho = float(np.mean(v))
                verdict = ('passes: the map depends on the learned weights' if abs(rho) < 0.3 else
                           'FAILS: the map looks similar for a random model, so it mostly reflects the input image, not what the model learned')
                L.append(f'- {k}: mean Spearman rho = {rho:.2f} (n={len(v)}); {verdict}.')
        L.append('')
    if dras:
        L += ['## D-RAS', '', '| Block | Relative modulation (mean) | Its spread across images | Direction gates (mean right/left/up/down) |', '|---|---|---|---|']
        for r in dras:
            gates = '/'.join(f"{r.get(f'gate_{d}_mean', float('nan')):.3f}" for d in ('right', 'left', 'up', 'down'))
            L.append(f"| {r['module']} | {r['rel_mod_mean']:.2e} | {r['rel_mod_std_across_images']:.2e} | {gates} |")
        L += ['', 'Relative modulation = ||D-RAS output - input|| / ||input||. A spread near 0 across images means D-RAS applies '
              'almost the same modulation to every image, i.e. it behaves like a static module. '
              'enc3/enc4 scan in one direction only, so only their first gate is used.', '']
    if cdfr:
        L += ['## CDFR', '']
        for r in cdfr:
            diffs = ', '.join(f"{k.replace('gate_diff_', '')}={v:.3f}" for k, v in r.items() if k.startswith('gate_diff'))
            L.append(f"- {r['dataset']}: predicts its own dataset correctly for {100*r['cdfr_predicts_correct_domain']:.0f}% of images; mean |gate difference| between datasets: {diffs}")
        L.append('')
    if unc:
        sp = np.array([r['spread_mm'] for r in unc]); er = np.array([r['error_mm'] for r in unc])
        rho = spearmanr(sp, er).correlation if len(unc) > 2 else float('nan')
        L += ['## Landmark uncertainty', '',
              f'Spearman rho between heatmap spread and actual error: {rho:.2f} (n={len(unc)} landmarks). '
              'A clearly positive value means the spread can flag unreliable predictions.', '']
    open(os.path.join(out, 'summary.md'), 'w').write('\n'.join(L))
    print(f'\nDone. Results in {out}/ (summary.md, overview.png, figs/, CSVs)')


if __name__ == '__main__':
    main()
