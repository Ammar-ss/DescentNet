#!/usr/bin/env python3
r"""Extra analyses from the stored per-image results (no images, no models, no GPU).

Usage: python3 -I extra_analyses.py <plot_data dir> <out dir>

Writes to <out dir>:
  aop_agreement.csv        held-out AoP agreement of the four models with stored predictions: MAE, bias,
                           95% limits of agreement (Bland-Altman), ICC(A,1), share within 5 and 10 degrees,
                           failures > 20 degrees, proportional bias (slope of difference on mean)
  aop_by_range.csv         MAE by thirds of the true AoP
  aop_threshold.csv        agreement on AoP >= T for T in 110, 120, 130 degrees: images whose category flips
  aop_attribution.csv      AoP error when only one landmark is predicted and the others are true
  aop_shared_failures.csv  how many images fail (> 10 and > 20 degrees) for 1, 2, 3 or 4 models
  equivalence.csv          paired held-out landmark error of every ablation and seed against DescentNet: mean difference,
                           95% and 90% CIs, Wilcoxon p, minimum detectable difference at 80% power, TOST at 0.5 px
  equivalence_aop.csv      the same for the AoP of A4, DTNet-style and PHD-Net-style against DescentNet (margin 1 degree)
  rank_bootstrap.csv       bootstrap rank distribution (2,000 resamples of images) for held-out landmark error
                           and for clean in-split Dice
  twin_threshold.csv       share of in-split test images with a twin and the median twin Dice gain over 39 models,
                           for thresholds from 0.90 to 0.999
"""
import os
import sys
import math

import numpy as np
import pandas as pd

PD, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(0)
Z975, Z80 = 1.959964, 0.841621

MAIN_LMK = ['main', 'joint_dann', 'joint_dtnet', 'joint_skullengine', 'joint_hardshare', 'joint_swinmt', 'lmk_hrnet_w32',
            'lmk_simcc', 'lmk_tokenpose', 'lmk_vitpose', 'lmk_phdnet', 'lmk_lunet_lmk', 'lmk_unet_hm']
MAIN_SEG = ['main', 'seg_unet', 'seg_attn_unet', 'seg_nnunet', 'seg_transunet', 'seg_swinunet', 'seg_swinunetr',
            'seg_segformer', 'seg_uctransnet', 'seg_vmunet', 'seg_hvmunet', 'seg_mcssm', 'seg_psfhsnet', 'joint_dann',
            'joint_dtnet', 'joint_skullengine', 'joint_hardshare', 'joint_swinmt']
NAMES = {'main': 'DescentNet', 'abl_A4': 'A4', 'joint_dann': 'DANN', 'joint_dtnet': 'DTNet-style',
         'joint_skullengine': 'SkullEngine-style', 'joint_hardshare': 'Hard-sharing MT', 'joint_swinmt': 'Swin MT',
         'lmk_hrnet_w32': 'HRNet-style', 'lmk_simcc': 'SimCC-style', 'lmk_tokenpose': 'TokenPose-style', 'lmk_vitpose': 'ViTPose-style',
         'lmk_phdnet': 'PHD-Net-style', 'lmk_lunet_lmk': 'Separable U-Net + prior', 'lmk_unet_hm': 'U-Net heatmap',
         'seg_unet': 'U-Net', 'seg_attn_unet': 'Attention U-Net', 'seg_nnunet': 'nnU-Net-style', 'seg_transunet': 'TransUNet-style',
         'seg_swinunet': 'Swin-Unet-style', 'seg_swinunetr': 'Swin UNETR-style', 'seg_segformer': 'SegFormer-B0',
         'seg_uctransnet': 'UCTransNet-style', 'seg_vmunet': 'VM-UNet-style', 'seg_hvmunet': 'H-vmunet-style', 'seg_mcssm': 'MC-SSM-style',
         'seg_psfhsnet': 'SegFormer-B2 + boundary'}


def wilcoxon_p(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    d = d[d != 0]
    return float(wilcoxon(d).pvalue) if len(d) > 10 else float('nan')


def boot_ci(x, stat=np.mean, n=5000, level=95):
    x = np.asarray(x, float)
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    s = stat(x[idx], axis=1)
    lo = (100 - level) / 2
    return float(np.percentile(s, lo)), float(np.percentile(s, 100 - lo))


def icc_a1(y1, y2):
    """ICC(A,1): two-way, absolute agreement, single measurement (McGraw and Wong 1996)"""
    Y = np.column_stack([y1, y2]).astype(float)
    n, k = Y.shape
    gm = Y.mean()
    msr = k * ((Y.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((Y.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def aop(p1, p2, fh):
    v1, v2 = p1 - p2, fh - p2
    c = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


# ------------------------------------------------------------------ AoP (four models, held out)
a = pd.read_csv(os.path.join(PD, 'aop_per_image.csv'))
a = a[a.set.str.startswith('IUGC')].copy()
rows, by_range, thr_rows, attr_rows = [], [], [], []
fails = {}
for m, g in a.groupby('model'):
    g = g.sort_values('id')
    t, p = g.aop_true_deg.to_numpy(), g.aop_pred_deg.to_numpy()
    d = p - t
    sd = d.std(ddof=1)
    slope, intercept = np.polyfit((p + t) / 2, d, 1)
    bs = [np.polyfit(((p + t) / 2)[i], d[i], 1)[0] for i in RNG.integers(0, len(d), size=(2000, len(d)))]
    lo, hi = boot_ci(np.abs(d))
    rows.append(dict(model=m, name=NAMES.get(m, m), n=len(d), mae=np.abs(d).mean(), mae_ci_low=lo, mae_ci_high=hi,
                     median_ae=np.median(np.abs(d)), bias=d.mean(), sd_diff=sd, loa_low=d.mean() - Z975 * sd,
                     loa_high=d.mean() + Z975 * sd, icc_a1=icc_a1(t, p), pearson_r=np.corrcoef(t, p)[0, 1],
                     within_5=np.mean(np.abs(d) <= 5), within_10=np.mean(np.abs(d) <= 10),
                     n_over_10=int((np.abs(d) > 10).sum()), n_over_20=int((np.abs(d) > 20).sum()),
                     prop_bias_slope=slope, prop_bias_slope_ci_low=np.percentile(bs, 2.5),
                     prop_bias_slope_ci_high=np.percentile(bs, 97.5)))
    q = np.quantile(t, [1 / 3, 2 / 3])
    for name, sel in (('low third', t < q[0]), ('middle third', (t >= q[0]) & (t < q[1])), ('high third', t >= q[1])):
        by_range.append(dict(model=m, name=NAMES.get(m, m), range=name, aop_from=t[sel].min(), aop_to=t[sel].max(),
                             n=int(sel.sum()), mae=np.abs(d[sel]).mean(), bias=d[sel].mean()))
    for T in (110, 120, 130):
        tt, pp = t >= T, p >= T
        thr_rows.append(dict(model=m, name=NAMES.get(m, m), threshold=T, n_true_above=int(tt.sum()),
                             n_flipped=int((tt != pp).sum()), share_flipped=float((tt != pp).mean()),
                             sensitivity=float((pp & tt).sum() / max(tt.sum(), 1)),
                             specificity=float((~pp & ~tt).sum() / max((~tt).sum(), 1)),
                             n_true_within_5_of_T=int((np.abs(t - T) <= 5).sum())))
    P = {k: g[[f'{k}_true_x', f'{k}_true_y']].to_numpy(float) for k in ('PS1', 'PS2', 'FH2')}
    Q = {k: g[[f'{k}_pred_x', f'{k}_pred_y']].to_numpy(float) for k in ('PS1', 'PS2', 'FH2')}
    base = np.abs(aop(Q['PS1'], Q['PS2'], Q['FH2']) - t).mean()
    for label, use in (('all three predicted', ('PS1', 'PS2', 'FH2')), ('only FH2 predicted', ('FH2',)),
                       ('only PS1 predicted', ('PS1',)), ('only PS2 predicted', ('PS2',)),
                       ('PS1 and PS2 predicted, FH2 true', ('PS1', 'PS2'))):
        pts = {k: (Q[k] if k in use else P[k]) for k in P}
        e = np.abs(aop(pts['PS1'], pts['PS2'], pts['FH2']) - t)
        attr_rows.append(dict(model=m, name=NAMES.get(m, m), setting=label, mae=e.mean(), n_over_10=int((e > 10).sum()),
                              n_over_20=int((e > 20).sum())))
    for k in ('PS1', 'PS2', 'FH2'):
        attr_rows.append(dict(model=m, name=NAMES.get(m, m), setting=f'{k} point error (px)',
                              mae=np.linalg.norm(Q[k] - P[k], axis=1).mean(), n_over_10='', n_over_20=''))
    fails[m] = pd.Series(np.abs(d), index=g.id.to_numpy())
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'aop_agreement.csv'), index=False, float_format='%.4f')
pd.DataFrame(by_range).to_csv(os.path.join(OUT, 'aop_by_range.csv'), index=False, float_format='%.4f')
pd.DataFrame(thr_rows).to_csv(os.path.join(OUT, 'aop_threshold.csv'), index=False, float_format='%.4f')
pd.DataFrame(attr_rows).to_csv(os.path.join(OUT, 'aop_attribution.csv'), index=False, float_format='%.4f')
F = pd.DataFrame(fails)
sf = []
for lim in (10, 20):
    c = (F > lim).sum(1)
    sf.append(dict(limit=lim, **{f'n_images_failing_{k}_models': int((c == k).sum()) for k in range(1, 5)},
                   main_failures=int((F['main'] > lim).sum()),
                   main_failures_shared_with_any_other=int(((F['main'] > lim) & ((F.drop(columns='main') > lim).any(axis=1))).sum())))
pd.DataFrame(sf).to_csv(os.path.join(OUT, 'aop_shared_failures.csv'), index=False)

# ------------------------------------------------------------------ equivalence on held-out landmark error
h = pd.read_csv(os.path.join(PD, 'heldout_per_image.csv'))
h['px'] = h.mre_mm / h.pixel_size
W = h.pivot_table(index='id', columns='model', values='px')
eq = []
for m in [c for c in W.columns if c != 'main']:
    d = (W[m] - W['main']).dropna().to_numpy()
    n, sd = len(d), d.std(ddof=1)
    lo95, hi95 = boot_ci(d)
    lo90, hi90 = boot_ci(d, level=90)
    eq.append(dict(model=m, name=NAMES.get(m, m), n=n, mean_diff_px=d.mean(), ci95_low=lo95, ci95_high=hi95,
                   ci90_low=lo90, ci90_high=hi90, wilcoxon_p=wilcoxon_p(d), sd_diff=sd,
                   mdd80_px=(Z975 + Z80) * sd / math.sqrt(n),
                   equivalent_at_0p5px=bool(lo90 > -0.5 and hi90 < 0.5),
                   equivalent_at_0p35px=bool(lo90 > -0.35 and hi90 < 0.35)))
pd.DataFrame(eq).to_csv(os.path.join(OUT, 'equivalence.csv'), index=False, float_format='%.4f')
A = a.pivot_table(index='id', columns='model', values='aop_error_deg').abs()
eqa = []
for m in [c for c in A.columns if c != 'main']:
    d = (A[m] - A['main']).dropna().to_numpy()
    n, sd = len(d), d.std(ddof=1)
    lo95, hi95 = boot_ci(d)
    lo90, hi90 = boot_ci(d, level=90)
    eqa.append(dict(model=m, name=NAMES.get(m, m), n=n, mean_diff_deg=d.mean(), ci95_low=lo95, ci95_high=hi95,
                    ci90_low=lo90, ci90_high=hi90, wilcoxon_p=wilcoxon_p(d), mdd80_deg=(Z975 + Z80) * sd / math.sqrt(n),
                    equivalent_at_1deg=bool(lo90 > -1 and hi90 < 1)))
pd.DataFrame(eqa).to_csv(os.path.join(OUT, 'equivalence_aop.csv'), index=False, float_format='%.4f')

# ------------------------------------------------------------------ bootstrap ranks
e = pd.read_csv(os.path.join(PD, 'eval_per_image.csv'))
tw = pd.read_csv(os.path.join(PD, 'twins_exact.csv'))
tw = tw[tw.set == 'in-split test']
clean_ids = set(tw[(tw.best_corr < 0.99) & (tw.has_seg == 1)].id)
D = e[(e.has_seg == 1)].pivot_table(index='id', columns='model', values='dice')
Dc = D.loc[sorted(clean_ids & set(D.index)), [m for m in MAIN_SEG if m in D.columns]].dropna()
L = W[[m for m in MAIN_LMK if m in W.columns]].dropna()
rk = []
for label, M, higher_better in (('held-out landmark error (px)', L, False), ('clean in-split Dice', Dc, True)):
    X = M.to_numpy()
    obs = pd.Series(X.mean(0), index=M.columns).rank(ascending=not higher_better)
    B = 2000
    ranks = np.zeros((B, X.shape[1]))
    for b in range(B):
        mu = X[RNG.integers(0, X.shape[0], X.shape[0])].mean(0)
        ranks[b] = pd.Series(mu).rank(ascending=not higher_better, method='min').to_numpy()
    for j, m in enumerate(M.columns):
        r = ranks[:, j]
        rk.append(dict(measure=label, n_images=X.shape[0], model=m, name=NAMES.get(m, m), observed_rank=int(obs[m]),
                       mean_value=X[:, j].mean(), median_rank=np.median(r), rank_ci_low=np.percentile(r, 2.5),
                       rank_ci_high=np.percentile(r, 97.5), p_rank1=float((r == 1).mean()),
                       p_top3=float((r <= 3).mean())))
pd.DataFrame(rk).to_csv(os.path.join(OUT, 'rank_bootstrap.csv'), index=False, float_format='%.4f')

# ------------------------------------------------------------------ twin threshold sensitivity
seg39 = [m for m in D.columns if '@' not in m]
Dm = D[seg39]
r = tw.set_index('id').best_corr
ids = [i for i in Dm.index if i in r.index]
Dm, r = Dm.loc[ids], r.loc[ids]
tt = []
for T in (0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.999):
    twin = r >= T
    gains = (Dm[twin.to_numpy()].mean() - Dm[(~twin).to_numpy()].mean()).dropna()
    tt.append(dict(threshold=T, n_images=len(r), share_with_twin=float(twin.mean()), n_models=len(gains),
                   median_gain=float(gains.median()), min_gain=float(gains.min()), max_gain=float(gains.max()),
                   models_with_positive_gain=int((gains > 0).sum()),
                   dn_gain=float(gains.get('main', float('nan')))))
pd.DataFrame(tt).to_csv(os.path.join(OUT, 'twin_threshold.csv'), index=False, float_format='%.4f')
print('written to', OUT)
