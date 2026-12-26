"""Per-dataset tables for the 25 compared networks and the 21 ablations (+ extra seeds) from the stored evaluation files. No new inference.

Usage: python3 -I per_dataset.py RESULTS_DIR HD95_TABLE OUT_DIR
  RESULTS_DIR : the folder that holds runs/, e.g. release (runs/eval, runs/eval_iugc_test, runs/seed42/lodo_*)
  HD95_TABLE  : tables_out/hd95_by_dataset.csv (outline HD95 per model and dataset)
Writes CSVs, PER_DATASET.md and tables.tex (LaTeX tables ready to \\input).
Units: px of the 256x256 grid. Landmark mm in the stored files = px x 0.5 (fallback spacing), so px = mm / 0.5.
"""
import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES, HDT, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
B = 5000

NAMES = {
    'main': 'DescentNet', 'seg_unet': 'U-Net', 'seg_attn_unet': 'Attention U-Net', 'seg_nnunet': 'nnU-Net-style',
    'seg_transunet': 'TransUNet-style', 'seg_swinunet': 'Swin-Unet-style', 'seg_swinunetr': 'Swin UNETR-style', 'seg_segformer': 'SegFormer-B0',
    'seg_uctransnet': 'UCTransNet-style', 'seg_vmunet': 'VM-UNet-style', 'seg_hvmunet': 'H-vmunet-style', 'seg_mcssm': 'MC-SSM-style',
    'seg_psfhsnet': 'SegFormer-B2 + boundary', 'joint_dann': 'DANN', 'joint_dtnet': 'DTNet', 'joint_skullengine': 'SkullEngine',
    'joint_hardshare': 'HardShare MTL', 'joint_swinmt': 'SwinMT', 'lmk_hrnet_w32': 'HRNet-style', 'lmk_simcc': 'SimCC-style',
    'lmk_tokenpose': 'TokenPose-style', 'lmk_vitpose': 'ViTPose-style', 'lmk_phdnet': 'PHD-Net-style', 'lmk_lunet_lmk': 'Separable U-Net + prior',
    'lmk_unet_hm': 'U-Net heatmap',
}
ABL = {'A1': 'no CDFR', 'A2': 'no DPAF or mask-decoder Mamba', 'A3': 'one-direction scans', 'A3b': 'four-direction scans everywhere',
       'A4': 'fully CNN (no Mamba, no CDFR, no D-RAS)', 'A5': 'no SE, static D-RAS', 'A6': 'no auxiliary heads', 'A7': 'shared decoder',
       'A8': 'no D-RAS', 'A8b': 'static spacing-only RAS', 'B1': 'no Wing loss', 'B2': 'Dice-only mask loss',
       'B3': 'no domain loss', 'B4': 'no auxiliary loss', 'C1': 'no EMA', 'C2': 'repeat run',
       'C3': 'no landmark-weight ramp', 'C4': 'no augmentation', 'D1': 'PSFHS + JNU-IFM only', 'D2': 'without IUGC',
       'D3': 'without MF-Video'}


def disp(m):
    base, _, seed = m.partition('@')
    nm = NAMES.get(base) or (f'{base[4:]} ({ABL.get(base[4:], "")})' if base.startswith('abl_') else base)
    return nm + (f' [seed {seed}]' if seed else '')


def group(m):
    b = m.split('@')[0]
    return ('DescentNet' if b == 'main' else 'ablation' if b.startswith('abl_') else 'segmentation' if b.startswith('seg_')
            else 'joint' if b.startswith('joint_') else 'landmark')


def order_key(m):
    g = ['DescentNet', 'segmentation', 'joint', 'landmark', 'ablation'].index(group(m))
    return (g, m.split('@')[0], m)


def boot(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    m = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    idx = [i for i in range(len(p)) if np.isfinite(p[i])]
    order = sorted(idx, key=lambda i: p[i])
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(order) - r) * p[i]))
        out[i] = run
    return out


def paired_p(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 6 or np.allclose(a[ok], b[ok]):
        return np.nan
    return float(wilcoxon(a[ok], b[ok]).pvalue)


pi = pd.read_csv(f'{RES}/runs/eval/per_image.csv')
ho = pd.read_csv(f'{RES}/runs/eval_iugc_test/per_image.csv')
hd = pd.read_csv(HDT).set_index('model')
for d in (pi, ho):
    d['mre_px'] = d['mre_mm'] / d['pixel_size']

# ---------------------------------------------------------------- segmentation per dataset
seg = pi[pi.has_seg == 1].copy()
rows = []
for (m, ds), g in seg.groupby(['model', 'dataset']):
    lo, hi = boot(g.dice)
    h = hd.loc[m, f'{ds}_hd95_px'] if (m in hd.index and f'{ds}_hd95_px' in hd.columns) else np.nan
    rows.append(dict(model=m, name=disp(m), group=group(m), dataset=ds, n=len(g), dice=g.dice.mean(), dice_sd=g.dice.std(),
                     dice_lo=lo, dice_hi=hi, iou=g.iou.mean(), bf1=g.bf1.mean(), hd95_outline_px=h))
S = pd.DataFrame(rows)
# paired test vs DescentNet (seed 42) per dataset, Holm within dataset
ref = seg[seg.model == 'main'].set_index('id')
S['p_vs_dn_holm'] = np.nan
for ds in S.dataset.unique():
    sub = S[(S.dataset == ds) & (S.model != 'main')]
    ps = []
    for m in sub.model:
        g = seg[(seg.model == m) & (seg.dataset == ds)].set_index('id')
        common = g.index.intersection(ref.index)
        ps.append(paired_p(g.loc[common, 'dice'].values, ref.loc[common, 'dice'].values))
    S.loc[sub.index, 'p_vs_dn_holm'] = holm(ps)
S['rank_in_dataset'] = S.groupby('dataset').dice.rank(ascending=False, method='min')
S = S.sort_values(['dataset', 'model'], key=lambda c: c.map(order_key) if c.name == 'model' else c)
S.to_csv(f'{OUT}/seg_per_dataset.csv', index=False)

# ---------------------------------------------------------------- landmarks per dataset (in-split) + held out
lm = pi[pi.has_lmk == 1].dropna(subset=['mre_px'])
hl = ho[ho.has_lmk == 1].dropna(subset=['mre_px'])
L = []
for m in sorted(set(lm.model) | set(hl.model), key=order_key):
    r = dict(model=m, name=disp(m), group=group(m))
    for key, d in [('IUGC_in', lm[lm.dataset == 'IUGC2024']), ('MFV_in', lm[lm.dataset == 'MF-Video']), ('IUGC_held', hl)]:
        g = d[d.model == m]
        if len(g):
            lo, hi = boot(g.mre_px)
            r.update({f'{key}_n': len(g), f'{key}_px': g.mre_px.mean(), f'{key}_sd': g.mre_px.std(),
                      f'{key}_median': g.mre_px.median(), f'{key}_lo': lo, f'{key}_hi': hi})
    L.append(r)
L = pd.DataFrame(L)
for key, d in [('IUGC_in', lm[lm.dataset == 'IUGC2024']), ('MFV_in', lm[lm.dataset == 'MF-Video']), ('IUGC_held', hl)]:
    refd = d[d.model == 'main'].set_index('id')
    ps, idxs = [], []
    for i, m in zip(L.index, L.model):
        if m == 'main' or f'{key}_px' not in L or not np.isfinite(L.loc[i, f'{key}_px']):
            continue
        g = d[d.model == m].set_index('id')
        common = g.index.intersection(refd.index)
        ps.append(paired_p(g.loc[common, 'mre_px'].values, refd.loc[common, 'mre_px'].values)); idxs.append(i)
    L[f'{key}_p_vs_dn_holm'] = np.nan
    L.loc[idxs, f'{key}_p_vs_dn_holm'] = holm(ps)
L.to_csv(f'{OUT}/lmk_per_dataset.csv', index=False)

# success rates on held-out landmarks (per landmark point), thresholds in px
pl = pd.read_csv(f'{RES}/runs/eval_iugc_test/per_landmark.csv')
pl['err_px'] = pl.err_mm / 0.5
SDR = pl.groupby('model').err_px.agg(sdr4=lambda e: (e <= 4).mean(), sdr6=lambda e: (e <= 6).mean(),
                                       sdr8=lambda e: (e <= 8).mean(), n_points='size').reset_index()
SDR['name'] = SDR.model.map(disp)
SDR.sort_values('model', key=lambda c: c.map(order_key)).to_csv(f'{OUT}/lmk_heldout_success.csv', index=False)

# ---------------------------------------------------------------- leave-one-dataset-out
lodo = []
for ds in ['PSFHS', 'JNU-IFM', 'MF-Video', 'IUGC2024']:
    p = f'{RES}/runs/seed42/lodo_{ds}/metrics.json'
    if os.path.exists(p):
        j = json.load(open(p))
        lodo.append(dict(held_out=ds, n_seg=j.get('n_seg'), dice=j.get('test_dice_mean'), n_lmk=j.get('n_lmk'),
                         mre_px=(j.get('test_mre_mean') or np.nan) / 0.5 if j.get('test_mre_mean') == j.get('test_mre_mean') else np.nan))
LO = pd.DataFrame(lodo)
LO.to_csv(f'{OUT}/lodo.csv', index=False)

# ---------------------------------------------------------------- report
def f(x, d=4):
    return '' if not np.isfinite(x) else f'{x:.{d}f}'


def fp(p):
    return '' if not np.isfinite(p) else ('<0.001' if p < 0.001 else f'{p:.3f}')


md = ['# Per-dataset results for every model (from the stored evaluation files)', '',
      'Segmentation: in-split test images with masks (JNU-IFM 596, PSFHS 127, MF-Video 40). Dice mean with 95% bootstrap interval '
      '(5,000 resamples), IoU, boundary F1, outline HD95 (px). p: paired Wilcoxon against DescentNet (seed 42) on the same images, '
      'Holm-corrected within each dataset. Landmarks: mean radial error in px of the 256 grid; in-split IUGC (37 images), '
      'in-split MF-Video (40), held-out IUGC 2025 test (501).', '']
for ds in ['JNU-IFM', 'PSFHS', 'MF-Video']:
    sub = S[S.dataset == ds]
    md += [f'## Segmentation, {ds} (n = {int(sub.n.max())})', '',
           '| model | group | Dice [95% CI] | IoU | BF1 | HD95 outline px | rank | p vs DescentNet |', '|---|---|---|---|---|---|---|---|']
    for _, r in sub.iterrows():
        md.append(f'| {r["name"]} | {r.group} | {f(r.dice)} [{f(r.dice_lo)}, {f(r.dice_hi)}] | {f(r.iou)} | {f(r.bf1)} | '
                  f'{f(r.hd95_outline_px, 2)} | {'' if not np.isfinite(r.rank_in_dataset) else int(r.rank_in_dataset)} | {fp(r.p_vs_dn_holm)} |')
    md.append('')
md += ['## Landmarks per dataset', '',
       '| model | group | IUGC in-split px (n) | p | MF-Video in-split px (n) | p | IUGC held-out px [95% CI] | p |', '|---|---|---|---|---|---|---|---|']
for _, r in L.iterrows():
    def cell(k):
        return f'{f(r.get(f"{k}_px", np.nan), 2)} ({int(r[f"{k}_n"])})' if np.isfinite(r.get(f'{k}_px', np.nan)) else ''
    held = (f'{f(r.get("IUGC_held_px", np.nan), 2)} [{f(r.get("IUGC_held_lo", np.nan), 2)}, {f(r.get("IUGC_held_hi", np.nan), 2)}]'
            if np.isfinite(r.get('IUGC_held_px', np.nan)) else '')
    md.append(f'| {r["name"]} | {r.group} | {cell("IUGC_in")} | {fp(r.get("IUGC_in_p_vs_dn_holm", np.nan))} | {cell("MFV_in")} | '
              f'{fp(r.get("MFV_in_p_vs_dn_holm", np.nan))} | {held} | {fp(r.get("IUGC_held_p_vs_dn_holm", np.nan))} |')
md += ['', '## Held-out landmark success rates (share of landmark points within 4, 6 and 8 px)', '',
       '| model | within 4 px | within 6 px | within 8 px | points |', '|---|---|---|---|---|']
for _, r in SDR.sort_values('model', key=lambda c: c.map(order_key)).iterrows():
    md.append(f'| {r["name"]} | {r.sdr4:.3f} | {r.sdr6:.3f} | {r.sdr8:.3f} | {int(r.n_points)} |')
md += ['', '## Leave-one-dataset-out (DescentNet trained without one dataset, tested on all of it)', '',
       '| held-out dataset | images with masks | Dice | images with landmarks | landmark px |', '|---|---|---|---|---|']
for _, r in LO.iterrows():
    md.append(f'| {r.held_out} | {r.n_seg} | {f(r.dice)} | {r.n_lmk} | {f(r.mre_px, 2)} |')
open(f'{OUT}/PER_DATASET.md', 'w').write('\n'.join(md) + '\n')

# ---------------------------------------------------------------- LaTeX: one long segmentation table + one landmark table
def tex(s):
    return str(s).replace('&', '\\&').replace('_', '\\_').replace('%', '\\%')


piv = S.pivot_table(index='model', columns='dataset', values=['dice', 'hd95_outline_px'])
best = {ds: S[S.dataset == ds].dice.max() for ds in ['JNU-IFM', 'PSFHS', 'MF-Video']}
lines = []
for m in sorted(piv.index, key=order_key):
    cells = []
    for ds in ['JNU-IFM', 'PSFHS', 'MF-Video']:
        dv = piv.loc[m, ('dice', ds)]
        hv = piv.loc[m, ('hd95_outline_px', ds)]
        ds_txt = f'{dv:.4f}' if np.isfinite(dv) else '--'
        if np.isfinite(dv) and abs(dv - best[ds]) < 1e-12:
            ds_txt = '\\textbf{' + ds_txt + '}'
        cells += [ds_txt, f'{hv:.2f}' if np.isfinite(hv) else '--']
    lines.append(f'{tex(disp(m))} & ' + ' & '.join(cells) + ' \\\\')
seg_tex = ('\\begin{table*}[p]\n\\centering\\scriptsize\n\\caption{\\textbf{Segmentation per dataset.} Mean Dice and outline HD95 (px) '
           'on the in-split test images of each dataset (JNU-IFM 596, PSFHS 127, MF-Video 40). Bold: best Dice in the column.}\n'
           '\\label{tab:seg_per_dataset}\n\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n'
           '& \\multicolumn{2}{c}{JNU-IFM} & \\multicolumn{2}{c}{PSFHS} & \\multicolumn{2}{c}{MF-Video} \\\\\n'
           '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\nModel & Dice & HD95 & Dice & HD95 & Dice & HD95 \\\\\n\\midrule\n'
           + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n')
ll = []
for _, r in L.iterrows():
    def c(k, d=2):
        v = r.get(f'{k}_px', np.nan)
        return f'{v:.{d}f}' if np.isfinite(v) else '--'
    ll.append(f'{tex(r["name"])} & {c("IUGC_in")} & {c("MFV_in")} & {c("IUGC_held")} \\\\')
lmk_tex = ('\\begin{table}[t]\n\\centering\\scriptsize\n\\caption{\\textbf{Landmark error per dataset} (px of the 256 grid): in-split IUGC 2025 '
           '(37 images), in-split MF-Video (40) and the held-out IUGC 2025 test set (501).}\n\\label{tab:lmk_per_dataset}\n'
           '\\begin{tabular}{@{}lrrr@{}}\n\\toprule\nModel & IUGC in & MF-Video in & IUGC held out \\\\\n\\midrule\n'
           + '\n'.join(ll) + '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
open(f'{OUT}/tables.tex', 'w').write(seg_tex + '\n' + lmk_tex)
print('seg rows', len(S), '| models with seg', S.model.nunique(), '| lmk models', len(L), '| lodo', len(LO))
