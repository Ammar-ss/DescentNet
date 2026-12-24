"""Re-score all models on the in-split test images that have no near-copy in their training split. No new inference.

Usage: python3 -I clean_subset.py PER_IMAGE_CSV TWINS_EXACT_CSV OUT_DIR
Subsets: all in-split test images; no twin (closest training image r < 0.99); no near-copy (r < 0.95).
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

PI, TW, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
pi = pd.read_csv(PI)
tw = pd.read_csv(TW)
tw = tw[tw.set == 'in-split test'][['id', 'best_corr']]
pi = pi.merge(tw, on='id', how='left')
pi['mre_px'] = pi.mre_mm / pi.pixel_size
SUBSETS = [('all', lambda d: d), ('no twin (r < 0.99)', lambda d: d[d.best_corr < 0.99]),
           ('no near-copy (r < 0.95)', lambda d: d[d.best_corr < 0.95])]


def boot(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    m = x[rng.integers(0, len(x), (5000, len(x)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def holm(ps):
    idx = [i for i, p in enumerate(ps) if p == p]
    out, run = [np.nan] * len(ps), 0.0
    for r, i in enumerate(sorted(idx, key=lambda i: ps[i])):
        run = max(run, min(1.0, (len(idx) - r) * ps[i])); out[i] = run
    return out


seg = pi[(pi.has_seg == 1) & pi.dice.notna()]
rows = []
for sname, fn in SUBSETS:
    s = fn(seg)
    for ds in ['ALL', 'JNU-IFM', 'PSFHS', 'MF-Video']:
        g = s if ds == 'ALL' else s[s.dataset == ds]
        ref = g[g.model == 'main'].set_index('id').dice
        part = []
        for m, gm in g.groupby('model'):
            lo, hi = boot(gm.dice)
            x = gm.set_index('id').dice
            common = x.index.intersection(ref.index)
            p = np.nan
            if m != 'main' and len(common) >= 6 and not np.allclose(x[common], ref[common]):
                p = wilcoxon(x[common], ref[common]).pvalue
            part.append(dict(subset=sname, dataset=ds, model=m, n=len(gm), dice=gm.dice.mean(), dice_lo=lo, dice_hi=hi,
                             iou=gm.iou.mean(), bf1=gm.bf1.mean(), p_raw=p))
        ph = holm([r['p_raw'] for r in part])
        for r, p in zip(part, ph):
            r['p_vs_dn_holm'] = p
        dfp = pd.DataFrame(part)
        dfp['rank'] = dfp.dice.rank(ascending=False, method='min')
        rows += dfp.to_dict('records')
R = pd.DataFrame(rows)
R.to_csv(f'{OUT}/seg_clean_subsets.csv', index=False)

lm = pi[(pi.has_lmk == 1) & pi.mre_px.notna()]
L = []
for sname, fn in SUBSETS:
    s = fn(lm)
    for ds in ['IUGC2024', 'MF-Video']:
        g = s[s.dataset == ds]
        for m, gm in g.groupby('model'):
            L.append(dict(subset=sname, dataset=ds, model=m, n=len(gm), mre_px=gm.mre_px.mean()))
L = pd.DataFrame(L)
L.to_csv(f'{OUT}/lmk_clean_subsets.csv', index=False)

# rank stability: does the ranking on clean images match the ranking on all images?
md = ['# Scores on the in-split test images that have no copy in training', '',
      'Same stored predictions, fewer images: "no twin" drops test images whose closest training image has r >= 0.99, '
      '"no near-copy" drops r >= 0.95. Dice mean; p: paired Wilcoxon against DescentNet (seed 42), Holm within each table. '
      'Ranks among all runs that predict masks (seeds included).', '']
md += ['## Images left in each subset', '', '| subset | JNU-IFM | PSFHS | MF-Video | IUGC (landmarks) |', '|---|---|---|---|---|']
for sname, fn in SUBSETS:
    s = fn(pi[pi.model == 'main'])
    c = s[s.has_seg == 1].dataset.value_counts()
    li = s[(s.has_lmk == 1) & (s.dataset == 'IUGC2024')]
    md.append(f'| {sname} | {c.get("JNU-IFM", 0)} | {c.get("PSFHS", 0)} | {c.get("MF-Video", 0)} | {len(li)} |')
md += ['', '## Does the ranking hold?', '', '| dataset | subset | Spearman with ranking on all images | DescentNet rank (all -> subset) | best model on subset |',
       '|---|---|---|---|---|']
for ds in ['ALL', 'JNU-IFM', 'PSFHS', 'MF-Video']:
    a = R[(R.subset == 'all') & (R.dataset == ds)].set_index('model')
    for sname, _ in SUBSETS[1:]:
        b = R[(R.subset == sname) & (R.dataset == ds)].set_index('model')
        common = a.index.intersection(b.index)
        rho = spearmanr(a.loc[common, 'dice'], b.loc[common, 'dice']).correlation if len(common) > 3 else np.nan
        best = b.dice.idxmax() if len(b) else ''
        md.append(f'| {ds} | {sname} | {rho:.2f} | {int(a.loc["main", "rank"])} -> {int(b.loc["main", "rank"]) if "main" in b.index else ""} | '
                  f'{best} ({b.dice.max():.4f}, n={int(b.loc[best, "n"]) if best else 0}) |')
for sname, _ in SUBSETS:
    sub = R[(R.subset == sname) & (R.dataset == 'ALL')].sort_values('dice', ascending=False)
    md += ['', f'## All datasets pooled, {sname} (n = {int(sub.n.max())})', '',
           '| rank | model | Dice [95% CI] | IoU | BF1 | p vs DescentNet |', '|---|---|---|---|---|---|']
    for _, r in sub.iterrows():
        p = '' if r.p_vs_dn_holm != r.p_vs_dn_holm else ('<0.001' if r.p_vs_dn_holm < 0.001 else f'{r.p_vs_dn_holm:.3f}')
        md.append(f'| {int(r["rank"])} | {r.model} | {r.dice:.4f} [{r.dice_lo:.4f}, {r.dice_hi:.4f}] | {r.iou:.4f} | {r.bf1:.4f} | {p} |')
md += ['', '## In-split landmark error on clean images (px)', '', '| model | IUGC all | IUGC no twin | MF-Video all | MF-Video no twin |',
       '|---|---|---|---|---|']
for m in sorted(L.model.unique()):
    def v(ds, s):
        x = L[(L.model == m) & (L.dataset == ds) & (L.subset == s)]
        return f'{x.mre_px.iloc[0]:.2f} ({int(x.n.iloc[0])})' if len(x) else ''
    md.append(f'| {m} | {v("IUGC2024", "all")} | {v("IUGC2024", "no twin (r < 0.99)")} | {v("MF-Video", "all")} | {v("MF-Video", "no twin (r < 0.99)")} |')
open(f'{OUT}/CLEAN_SUBSETS.md', 'w').write('\n'.join(md) + '\n')
print('\n'.join(md[:40]))
