"""agreement_deduplicated.py - agreement of the AoP with the reference for the networks trained on the de-duplicated split.

    python3 -I analysis/agreement_deduplicated.py RETRAINING_ZIPS HELD_OUT.csv OUT.csv

RETRAINING_ZIPS is release/retraining, HELD_OUT.csv is release/outline_reading/per_image.csv (it lists the 501 held-out
images). One row per run: Bland-Altman bias and limits, slope against the mean, ICC(A,1), share within 5 and 10 degrees,
agreement at 120 degrees with Wilson intervals, Deming regression with its bootstrap interval, and the straight-line
correction fitted on one IUGC 2025 session and applied to the other. The seed-42 rows are the lower half of the paper's
Table S25.
"""
import glob, io, os, sys, zipfile
import numpy as np, pandas as pd

ZIPS, HELD, OUT = sys.argv[1:4]


def deming(x, y):
    """line y = a + b x with equal error variances"""
    sx, sy, sxy = x.var(ddof=1), y.var(ddof=1), np.cov(x, y)[0, 1]
    b = (sy - sx + np.sqrt((sy - sx) ** 2 + 4 * sxy ** 2)) / (2 * sxy)
    return y.mean() - b * x.mean(), b


def icc(a, b):
    X = np.stack([a, b], 1); n, k = X.shape; g, r, c = X.mean(), X.mean(1), X.mean(0)
    msr = k * ((r - g) ** 2).sum() / (n - 1); msc = n * ((c - g) ** 2).sum() / (k - 1)
    mse = ((X - r[:, None] - c[None] + g) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


h = pd.read_csv(HELD); ids = set(h[h['set'] == 'held-out'].id.astype(str)); rows = []
for z in sorted(glob.glob(os.path.join(ZIPS, 'results_*.zip'))):
    with zipfile.ZipFile(z) as f:
        for name in f.namelist():
            if not (name.startswith('eval/benchmark__') and name.endswith('/per_image.csv')): continue
            x = pd.read_csv(io.BytesIO(f.read(name)))
            if 'aop_pred' not in x: continue
            x = x[x.release.astype(str).str.contains('IUGC') & x.image.astype(str).isin(ids) & x.aop_true.notna()]; assert len(x) == 501, (name, len(x))
            _, net, seed = name.split('/')[1].split('__'); t, q = x.aop_true.to_numpy(float), x.aop_pred.to_numpy(float); d = q - t; s = d.std(ddof=1)
            hi = t >= 120; k1, k0 = int((q[hi] >= 120).sum()), int((q[~hi] < 120).sum()); a, b = deming(t, q)
            rng = np.random.default_rng(0); B = [deming(t[i], q[i])[1] for i in rng.integers(0, len(t), (5000, len(t)))]
            r = dict(network=net, seed=int(seed[1:]), mean_error=np.abs(d).mean(), bias=d.mean(), sd=s, loa_low=d.mean() - 1.96 * s, loa_high=d.mean() + 1.96 * s, slope=np.polyfit((q + t) / 2, d, 1)[0], icc=icc(q, t),
                     within_5=(np.abs(d) <= 5).mean(), within_10=(np.abs(d) <= 10).mean(), above_20=int((np.abs(d) > 20).sum()), sensitivity=k1 / hi.sum(), specificity=k0 / (~hi).sum(), deming_slope=b, deming_intercept=a)
            r['deming_low'], r['deming_high'] = np.percentile(B, [2.5, 97.5]); r['sens_low'], r['sens_high'] = wilson(k1, hi.sum()); r['spec_low'], r['spec_high'] = wilson(k0, (~hi).sum())
            ses = x.image.astype(str).str.split('_').str[0].to_numpy(); o = np.empty_like(q)
            for k in np.unique(ses):
                a_, b_ = deming(q[ses != k], t[ses != k]); o[ses == k] = a_ + b_ * q[ses == k]; r[f'line_fitted_on_{(ses != k).sum()}_images'] = b_
            r.update(missed_of_83=int((q[hi] < 120).sum()), missed_after_correction=int((o[hi] < 120).sum())); rows.append(r)
R = pd.DataFrame(rows).sort_values(['network', 'seed']); R.to_csv(OUT, index=False, float_format='%.5f')
print(R.round(3).to_string(index=False)); print(len(R), 'runs, missed', R.missed_of_83.sum(), '->', R.missed_after_correction.sum(), '| Deming', R.deming_slope.min().round(3), R.deming_slope.max().round(3), 'highest upper limit', R.deming_high.max().round(3))
