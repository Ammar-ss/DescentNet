#!/usr/bin/env python
"""Evaluate every finished model on the SAME test images with ONE protocol, and
compare each against the reference model with paired Wilcoxon tests.

    python scripts/evaluate.py                    # all finished models (seed42 + extra seeds)
    python scripts/evaluate.py --only main,seg_nnunet
    python scripts/evaluate.py --no-tta           # no flip test-time augmentation

Protocol (identical for every model)
  * test set  : the canonical test split (split_seed from configs/config.yaml)
  * weights   : EMA weights of the best-validation checkpoint (raw weights for abl_C1)
  * TTA       : segmentation mask averaged with its horizontal flip (default; --no-tta
                turns it off). Landmarks: single forward pass, no TTA.
  * seg       : Dice, IoU, HD95 (pixels of the 256x256 image and mm), boundary-F1,
                on every test image that has a mask
  * landmarks : per-image MRE (mean error of the image's valid landmarks, mm) and
                SDR@2/2.5/3/4 mm over all valid landmarks
  * stats     : paired two-sided Wilcoxon signed-rank test per model vs the reference
                (default: main seed 42) on per-image Dice and per-image MRE, using only
                images both models were scored on; Holm correction across models.

Outputs (runs/eval/)
  per_image.csv, per_landmark.csv, summary.csv, summary_per_dataset.csv, report.md
"""
import argparse, csv, glob, os, sys, time, math
import numpy as np


# ----------------------------------------------------------------- model lookup
def find_models(save_root, seeds, only):
    """Finished runs: runs/seed*/<name>/DONE with a *_best.pth next to it."""
    found = []
    for d in sorted(glob.glob(os.path.join(save_root, 'seed*', '*'))):
        name = os.path.basename(d); seed = int(os.path.basename(os.path.dirname(d))[4:])
        if seeds and seed not in seeds: continue
        if only and name not in only: continue
        if name.startswith('lodo_'): continue   # different test sets
        if not os.path.exists(os.path.join(d, 'DONE')): continue
        found.append((name, seed, d))
    return found


def build(name):
    """Return (model, ckpt_tag, weight_key, extra_forward_kwargs)."""
    from descentnet import engine, sota
    from descentnet.models import DescentNet
    if name == 'abl_A4_scale':                      # the A4 network, trained with scale augmentation
        m, _, key, kw = build('abl_A4')
        return m, 'abl_A4', key, kw
    if name == 'main':
        return DescentNet(num_domains=3, use_ras=True, dynamic_ras=True), 'main', 'ema', {}
    if name.startswith('abl_'):
        tag = name[4:]
        entry = next(e for e in engine.ABLATIONS if e[0] == tag)
        fn = entry[2]
        m = fn() if fn else DescentNet(num_domains=3, use_ras=True, dynamic_ras=True)
        key = 'model' if (entry[4] or {}).get('no_ema') else 'ema'
        return m, name, key, {}
    kind, tag = name.split('_', 1)
    if kind == 'seg':
        return sota.SEG_SOTA_MODELS[tag](), tag, 'ema', {}
    if kind == 'lmk':
        return sota.LMK_SOTA_MODELS[tag](), tag, 'ema', {}
    if kind == 'joint':
        reg = {t[0]: t for t in sota.JOINT_SOTA_REGISTRY}
        dann = bool(reg[tag][3])
        return sota.JOINT_SOTA_MODELS[tag](), tag, 'ema', ({'lam_grl': 0.0} if dann else {})
    raise KeyError(name)


def load_weights(m, path, key, device):
    import torch
    ck = torch.load(path, map_location=device, weights_only=False)
    state = ck.get(key) if ck.get(key) is not None else ck['model']
    res = m.load_state_dict(state, strict=False)
    return len(res.missing_keys), len(res.unexpected_keys)


# ----------------------------------------------------------------- evaluation
def evaluate_model(m, loader, samples, device, tta, fwd_kw, seg_metrics_full, soft_argmax,
                   do_seg=True, do_lmk=True):
    import torch
    m.eval().to(device)
    rows, lrows = [], []
    idx = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            img, dom, ps = batch['image'], batch['domain'], batch['pixel_size']
            o1 = m(img, dom, ps, **fwd_kw)
            mask = o1['mask']
            if tta:
                o2 = m(torch.flip(img, dims=[-1]), dom, ps, **fwd_kw)
                mask = (mask + torch.flip(o2['mask'], dims=[-1])) / 2.0
            hm = o1['heatmaps_tp']
            pred = (soft_argmax(hm) * (256.0 / hm.shape[-1])).cpu().numpy()
            for b in range(img.shape[0]):
                s = samples[idx]
                r = dict(idx=idx, id=str(s.get('id', s.get('image_path', idx))),
                         dataset=s.get('dataset', '?'),
                         pixel_size=float(ps[b].item()),
                         has_seg=int(bool(batch['has_seg'][b])),
                         has_lmk=int(bool(batch['has_lmk_tp'][b])))
                if r['has_seg'] and do_seg:
                    pm = mask[b, 0].cpu().numpy() > 0.5
                    gm = batch['mask'][b, 0].cpu().numpy() > 0.5
                    sm = seg_metrics_full(pm, gm)
                    r.update(dice=sm['dice'], iou=sm['iou'], hd95_px=sm['hd95'],
                             hd95_mm=sm['hd95'] * r['pixel_size'], bf1=sm['boundary_f1'],
                             hd95_all_px=sm['hd95_all_pixels'])      # from all mask pixels, for Finding 6 only
                if r['has_lmk'] and do_lmk:
                    gt = batch['lmk_tp'][b].cpu().numpy()
                    gv = batch['lmk_tp_valid'][b].cpu().numpy().astype(bool)
                    errs = []
                    for k in range(gt.shape[0]):
                        if not gv[k]: continue
                        e = float(np.linalg.norm(pred[b, k] - gt[k])) * r['pixel_size']
                        errs.append(e); lrows.append(dict(idx=idx, dataset=r['dataset'], lmk=k, err_mm=e))
                    if errs: r.update(mre_mm=float(np.mean(errs)), n_lmk_valid=len(errs))
                rows.append(r); idx += 1
    return rows, lrows


# ----------------------------------------------------------------- statistics
def wilcoxon_p(a, b):
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b); a, b = a[ok], b[ok]
    if len(a) < 5: return float('nan'), len(a)
    if np.allclose(a, b): return 1.0, len(a)
    try: return float(wilcoxon(a, b).pvalue), len(a)
    except ValueError: return float('nan'), len(a)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (NaN kept as NaN)."""
    idx = [i for i, p in enumerate(pvals) if p == p]
    order = sorted(idx, key=lambda i: pvals[i]); m = len(order)
    adj = [float('nan')] * len(pvals); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i])); adj[i] = running
    return adj


def summarise(rows, lrows):
    seg = [r for r in rows if r.get('has_seg') and 'dice' in r]
    lmk = [r for r in rows if r.get('has_lmk') and 'mre_mm' in r]
    errs = np.array([l['err_mm'] for l in lrows], float)
    f = lambda xs: (float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0) if len(xs) else (float('nan'), float('nan'))
    out = {'n_seg': len(seg), 'n_lmk_img': len(lmk), 'n_lmk_pts': len(errs)}
    for k in ('dice', 'iou', 'hd95_px', 'hd95_mm', 'bf1', 'hd95_all_px'):
        out[k + '_mean'], out[k + '_std'] = f([r[k] for r in seg])
    out['mre_mm_mean'], out['mre_mm_std'] = f([r['mre_mm'] for r in lmk])
    out['mre_mm_median'] = float(np.median([r['mre_mm'] for r in lmk])) if lmk else float('nan')
    for t in (2.0, 2.5, 3.0, 4.0):
        out[f'sdr_{t:g}mm'] = float((errs <= t).mean()) if len(errs) else float('nan')
    return out


# ----------------------------------------------------------------- report
def fmt(m, s, d=4):
    return 'n/a' if m != m else (f'{m:.{d}f} ± {s:.{d}f}' if s == s else f'{m:.{d}f}')


def write_report(path, summ, ref, tta, split_seed):
    L = [f'# Evaluation report', '',
         f'Same test images for every model (split seed {split_seed}); TTA (mask flip): '
         f'{"on" if tta else "off"}; landmarks without TTA. Reference for the tests: `{ref}`.',
         'p-values: paired two-sided Wilcoxon signed-rank on per-image values, Holm-corrected '
         'across all models in this table. ✓ = significantly different from the reference '
         '(adjusted p < 0.05).', '']
    def block(title, keys):
        sel = [r for r in summ if any(r['model'].startswith(k) for k in keys)]
        if not sel: return
        L.extend([f'## {title}', '',
                  '| Model | Dice | HD95 (px) | IoU | MRE (mm) | SDR@2mm | SDR@4mm | p Dice | p MRE |',
                  '|---|---|---|---|---|---|---|---|---|'])
        for r in sel:
            def p(k):
                v = r.get(k)
                return '' if v is None or v != v else (f'{v:.2g}' + (' ✓' if v < 0.05 else ''))
            L.append(f"| {r['model']} | {fmt(r['dice_mean'], r['dice_std'])} | {fmt(r['hd95_px_mean'], r['hd95_px_std'], 2)} "
                     f"| {fmt(r['iou_mean'], r['iou_std'])} | {fmt(r['mre_mm_mean'], r['mre_mm_std'], 2)} "
                     f"| {r['sdr_2mm']:.3f} | {r['sdr_4mm']:.3f} | {p('p_dice_holm')} | {p('p_mre_holm')} |")
        L.append('')
    block('Test network', ['main'])
    block('Ablations', ['abl_'])
    block('Segmentation baselines', ['seg_'])
    block('Landmark baselines', ['lmk_'])
    block('Joint baselines', ['joint_'])
    open(path, 'w').write('\n'.join(L))


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)


# ----------------------------------------------------------------- main
def main(argv=None, setup_fn=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None, help='comma-separated run names')
    ap.add_argument('--seeds', default=None, help='comma-separated training seeds (default: all)')
    ap.add_argument('--reference', default='main@42', help='name@seed of the reference model')
    ap.add_argument('--no-tta', action='store_true')
    ap.add_argument('--save-root', default=None)
    ap.add_argument('--batch', type=int, default=8)
    a = ap.parse_args(argv)

    import torch
    from torch.utils.data import DataLoader
    from descentnet import config as C
    from descentnet.data import DNDataset, setup
    from descentnet.metrics import seg_metrics_full
    from descentnet.losses import soft_argmax
    save_root = a.save_root or C.SAVE_ROOT
    tta = not a.no_tta
    device = C.DEVICE
    split_seed = C.CFG.get('SPLIT_SEED')
    if split_seed is None:
        print('WARNING: split_seed is null in configs/config.yaml, so each training seed was tested '
              'on a different split. Evaluating everything on the seed-42 split.')
        split_seed = 42

    only = set(a.only.split(',')) if a.only else None
    seeds = {int(s) for s in a.seeds.split(',')} if a.seeds else None
    models = find_models(save_root, seeds, only)
    if not models: raise SystemExit(f'no finished runs found under {save_root}/seed*/')
    print(f'{len(models)} finished runs to evaluate; TTA={"on" if tta else "off"}')

    ctx = (setup_fn or setup)(seed=int(split_seed), smoke=False)
    te = ctx['te']
    loader = DataLoader(DNDataset(te, augment=False), batch_size=a.batch, shuffle=False,
                        num_workers=int(os.environ.get('DN_WORKERS', 2)),
                        pin_memory=torch.cuda.is_available())
    print(f'test images: {len(te)}')

    out_dir = os.path.join(save_root, 'eval'); os.makedirs(out_dir, exist_ok=True)
    all_rows, all_lrows, per_model, warn = [], [], {}, []
    for name, seed, d in models:
        label = name if seed == 42 else f'{name}@{seed}'
        t0 = time.time()
        try:
            m, tag, key, fwd_kw = build(name)
            ck = os.path.join(d, f'{tag}_best.pth')
            if not os.path.exists(ck):
                cand = glob.glob(os.path.join(d, '*_best.pth'))
                if not cand: print(f'  [skip] {label}: no checkpoint'); continue
                ck = cand[0]
            miss, unexp = load_weights(m, ck, key, device)
            if miss or unexp:
                warn.append(f'{label}: {miss} missing / {unexp} unexpected weight keys')
            # segmentation-only baselines predict no landmarks and landmark-only baselines
            # predict no mask: do not score outputs a model does not produce
            rows, lrows = evaluate_model(m, loader, te, device, tta, fwd_kw, seg_metrics_full, soft_argmax,
                                         do_seg=not name.startswith('lmk_'),
                                         do_lmk=not name.startswith('seg_'))
        except Exception as e:
            print(f'  [FAIL] {label}: {e!r}'); warn.append(f'{label}: FAILED ({e!r})'); continue
        for r in rows:  r.update(model=label, seed=seed)
        for r in lrows: r.update(model=label, seed=seed)
        all_rows += rows; all_lrows += lrows
        per_model[label] = (rows, lrows)
        s = summarise(rows, lrows)
        print(f'  {label:22s} Dice={s["dice_mean"]:.4f}  HD95={s["hd95_px_mean"]:.2f}px  '
              f'MRE={s["mre_mm_mean"]:.2f}mm  ({time.time()-t0:.0f}s)', flush=True)
        del m
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    # ---- summaries + paired tests vs reference
    ref_name, ref_seed = (a.reference.split('@') + ['42'])[:2]
    ref = ref_name if int(ref_seed) == 42 else f'{ref_name}@{ref_seed}'
    if ref not in per_model:
        raise SystemExit(f'reference {ref} was not evaluated')
    rd = {r['idx']: r for r in per_model[ref][0]}
    summ = []
    for label, (rows, lrows) in per_model.items():
        s = {'model': label, **summarise(rows, lrows)}
        if label != ref:
            cur = {r['idx']: r for r in rows}
            common_seg = [i for i in cur if 'dice' in cur[i] and 'dice' in rd.get(i, {})]
            common_lmk = [i for i in cur if 'mre_mm' in cur[i] and 'mre_mm' in rd.get(i, {})]
            s['p_dice'], s['n_pair_seg'] = wilcoxon_p([cur[i]['dice'] for i in common_seg], [rd[i]['dice'] for i in common_seg])
            s['p_mre'], s['n_pair_lmk'] = wilcoxon_p([cur[i]['mre_mm'] for i in common_lmk], [rd[i]['mre_mm'] for i in common_lmk])
        summ.append(s)
    for k in ('p_dice', 'p_mre'):
        adj = holm([s.get(k, float('nan')) for s in summ])
        for s, v in zip(summ, adj): s[k + '_holm'] = v

    # main over seeds (mean ± std of the per-seed means)
    seeds_main = [s for s in summ if s['model'] == 'main' or s['model'].startswith('main@')]
    if len(seeds_main) > 1:
        agg = {'model': f'main ({len(seeds_main)} seeds, mean ± std over seeds)'}
        for k in ('dice', 'iou', 'hd95_px', 'hd95_mm', 'bf1', 'mre_mm', 'hd95_all_px'):
            v = [s[k + '_mean'] for s in seeds_main]
            agg[k + '_mean'] = float(np.mean(v)); agg[k + '_std'] = float(np.std(v, ddof=1))
        for t in ('2', '2.5', '3', '4'):
            agg[f'sdr_{t}mm'] = float(np.mean([s[f'sdr_{t}mm'] for s in seeds_main]))
        summ.insert(0, agg)

    # per dataset
    per_ds = []
    for label, (rows, lrows) in per_model.items():
        for ds in sorted({r['dataset'] for r in rows}):
            rr = [r for r in rows if r['dataset'] == ds]; ll = [l for l in lrows if l['dataset'] == ds]
            per_ds.append({'model': label, 'dataset': ds, **summarise(rr, ll)})

    write_csv(os.path.join(out_dir, 'per_image.csv'), all_rows)
    write_csv(os.path.join(out_dir, 'per_landmark.csv'), all_lrows)
    write_csv(os.path.join(out_dir, 'summary.csv'), summ)
    write_csv(os.path.join(out_dir, 'summary_per_dataset.csv'), per_ds)
    write_report(os.path.join(out_dir, 'report.md'), summ, ref, tta, split_seed)
    if warn:
        print('\nWARNINGS:'); [print('  ' + w) for w in warn]
    print(f'\nDone. Results in {out_dir}/ (report.md, summary.csv, summary_per_dataset.csv, per_image.csv)')


if __name__ == '__main__':
    main()
