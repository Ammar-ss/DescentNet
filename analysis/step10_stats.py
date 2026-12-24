import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
D = sys.argv[1]; O = sys.argv[2]
rng = np.random.default_rng(0)
def bci(x, n=5000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)
NM = {'main': 'DescentNet', 'abl_A4': 'A4', 'joint_dtnet': 'DTNet-style', 'lmk_phdnet': 'PHD-Net-style'}
# ---------------- A: decoders
a = pd.read_csv(D + '/A_decoders_per_image.csv')
rows = []
for m in NM:
    base = a[(a.model == m) & (a.decoder == 'soft-argmax (trained)')].set_index('id')
    for dec in a.decoder.unique():
        s = a[(a.model == m) & (a.decoder == dec)].set_index('id').loc[base.index]
        mu, lo, hi = bci(s.aop_err.abs())
        d = s.aop_err.abs() - base.aop_err.abs()
        dm, dlo, dhi = bci(d)
        p = wilcoxon(s.aop_err.abs(), base.aop_err.abs()).pvalue if dec != 'soft-argmax (trained)' else np.nan
        rows.append(dict(model=NM[m], decoder=dec, aop_mae=mu, lo=lo, hi=hi, d_vs_trained=dm, dlo=dlo, dhi=dhi, p=p,
                         gt20=int((s.aop_err.abs() > 20).sum()), gt10=int((s.aop_err.abs() > 10).sum()),
                         mre_px=s.mre_px.mean(), fh2_px=s.err_FH2_px.mean(), ps1_px=s.err_PS1_px.mean(), ps2_px=s.err_PS2_px.mean(),
                         bias=s.aop_err.mean()))
A = pd.DataFrame(rows); A.to_csv(O + '/step10_decoders.csv', index=False)
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 30)
print(A.round(3).to_string())
# ---------------- heatmap spread as failure flag
h = pd.read_csv(D + '/A_heatmap_stats.csv')
print(h.groupby(['model', 'landmark']).spread_px.median().unstack().round(1))
fr = []
for m in NM:
    e = a[(a.model == m) & (a.decoder == 'soft-argmax (trained)')].set_index('id').aop_err.abs()
    hs = h[h.model == m].pivot(index='id', columns='landmark', values='spread_px').loc[e.index]
    fh = hs['FH2']
    for q in (0.05, 0.10, 0.20):
        k = int(round(q * len(e)))
        flag = fh.sort_values(ascending=False).index[:k]
        keep = e.drop(flag)
        fr.append(dict(model=NM[m], flagged=q, n_flag=k, mae_kept=keep.mean(), mae_all=e.mean(),
                       gt20_caught=int((e.loc[flag] > 20).sum()), gt20_all=int((e > 20).sum()),
                       gt10_caught=int((e.loc[flag] > 10).sum()), gt10_all=int((e > 10).sum()),
                       mae_flagged=e.loc[flag].mean()))
    # spearman spread vs error
    from scipy.stats import spearmanr
    print(NM[m], 'spearman FH2 spread vs |AoP err|', round(spearmanr(fh, e).correlation, 3))
F = pd.DataFrame(fr); F.to_csv(O + '/step10_flag.csv', index=False); print(F.round(2).to_string())
# random flagging expectation for comparison: q * gt20
# ---------------- B: robustness
b = pd.read_csv(D + '/B_robustness_per_image.csv')
b['mk'] = np.where(b.note.notna(), b.model + '*', b.model)
print(b[b.note.notna()].note.unique()[:3])
clean = b[b.condition == 'clean']
rb = []
for mk in b.mk.unique():
    c0 = clean[clean.model == mk.rstrip('*')].set_index('id')
    for (cond, lev), g in b[b.mk == mk].groupby(['condition', 'level']):
        g = g.set_index('id'); idx = g.index.intersection(c0.index)
        d_aop = g.loc[idx].aop_abs_err - c0.loc[idx].aop_abs_err
        d_px = g.loc[idx].mre_px - c0.loc[idx].mre_px
        m1, l1, h1 = bci(d_aop); m2, l2, h2 = bci(d_px)
        rb.append(dict(model=mk, condition=cond, level=lev, n=len(idx), aop=g.loc[idx].aop_abs_err.mean(), px=g.loc[idx].mre_px.mean(),
                       d_aop=m1, d_aop_lo=l1, d_aop_hi=h1, d_px=m2, d_px_lo=l2, d_px_hi=h2))
R = pd.DataFrame(rb); R.to_csv(O + '/step10_robustness.csv', index=False)
print(R.round(2).to_string())
# DescentNet vs A4 degradation difference, paired
for (cond, lev), g in b[b.condition != 'clean'].groupby(['condition', 'level']):
    def deg(m):
        c0 = clean[clean.model == m].set_index('id'); gg = g[(g.model == m) & g.note.isna()].set_index('id')
        i = gg.index.intersection(c0.index); return (gg.loc[i].aop_abs_err - c0.loc[i].aop_abs_err), (gg.loc[i].mre_px - c0.loc[i].mre_px)
    fa, fp = deg('main'); aa, ap = deg('abl_A4'); i = fa.index.intersection(aa.index)
    dd = bci(fa.loc[i] - aa.loc[i]); dp = bci(fp.loc[i] - ap.loc[i])
    print(f'{cond:9s}{lev:5}  DescentNet-A4 degradation AoP {dd[0]:+.2f} [{dd[1]:+.2f},{dd[2]:+.2f}]  px {dp[0]:+.2f} [{dp[1]:+.2f},{dp[2]:+.2f}]')
# ---------------- C: thresholds
c = pd.read_csv(D + '/C_mask_thresholds_per_image.csv')
ps = c[c.ps_pixels > 0]
CT = c.groupby(['model', 'threshold']).dice.mean().unstack(0)
MS = ps.assign(miss=ps.ps_coverage < 0.5).groupby(['model', 'threshold']).miss.sum().unstack(0)
OS = c.groupby(['model', 'threshold']).outside_share.mean().unstack(0)
print('n images with PS:', ps[(ps.model=='main')&(ps.threshold==0.5)].shape[0])
print('Dice\n', CT.round(4)); print('misses\n', MS); print('outside share\n', OS.round(4))
pd.concat({'dice': CT, 'misses': MS, 'outside': OS}, axis=1).to_csv(O + '/step10_thresholds.csv')
# DescentNet misses at 0.5: their p_max distribution
m5 = ps[(ps.model == 'main') & (ps.threshold == 0.5) & (ps.ps_coverage < 0.5)]
print('DescentNet misses at 0.5:', len(m5), 'p_max on PS median', m5.p_max_on_ps.median().round(3), 'quantiles', m5.p_max_on_ps.quantile([.1, .25, .75, .9]).round(3).tolist(),
      'share with p_max<0.2', (m5.p_max_on_ps < 0.2).mean().round(3))
a5 = ps[(ps.model == 'abl_A4') & (ps.threshold == 0.5) & (ps.ps_coverage < 0.5)]
print('A4 misses at 0.5:', len(a5), 'p_max median', a5.p_max_on_ps.median().round(3))
print(pd.read_csv(D + '/E_cpu_timing.csv').to_string())
