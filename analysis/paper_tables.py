#!/usr/bin/env python3
"""Rebuild the numeric tables of the paper and its supplement from the per-image results, and compare them with the print.

    python3 -I analysis/paper_tables.py . release/retraining OUT

The first argument is a folder with release/, figures/plot_data/ and scripts/compare_protocols.py (this repository, or the
folder that reproduce.py fills with your own results). The second holds the result archives of the retrained runs.

release/paper_tables/table_<number>.csv holds every table as it is printed. This script computes each number again from the
stored per-image scores, writes the table with the computed numbers to OUT/table_<number>.csv, and counts how many of them
round to the printed value. OUT/COMPARISON.md and OUT/differences.csv list the result. With the stored results every number
must agree (tests/test_paper_tables.py). With networks that you trained yourself the tables hold your own numbers, and
differences.csv shows how far they lie from the paper.

A change (a column of differences) is the difference of the two printed values next to it, as in the paper. Bootstrap
intervals come from the analysis scripts, with fixed random seeds.

Not computed: Tables I and S9 (read from the papers), II (stated by the releases), VIII and IX (text), and the text columns.
"""
import csv
import importlib.util
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT, ZIPS, OUT = sys.argv[1:4]
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRINTED = os.path.join(HERE, 'release', 'paper_tables')
REL, PLOT = os.path.join(ROOT, 'release'), os.path.join(ROOT, 'figures', 'plot_data')
os.makedirs(OUT, exist_ok=True)
spec = importlib.util.spec_from_file_location('cp', os.path.join(ROOT, 'scripts', 'compare_protocols.py'))
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)


def rel(path, **kw):
    return pd.read_csv(os.path.join(REL, path), **kw)


# ------------------------------------------------------------------------------------------------- printed tables
NUMBER = re.compile(r'(?<![\d.])[-+]?\d[\d,]*\.?\d*')
RESULTS = []           # table, row, column, printed, computed, agrees


class Table:
    def __init__(self, number):
        self.number = number
        with open(os.path.join(PRINTED, f'table_{number}.csv'), newline='', encoding='utf-8') as fh:
            rows = list(csv.reader(fh))
        self.head, self.rows = rows[0], [r[:] for r in rows[1:]]
        self.printed = [r[:] for r in self.rows]

    def groups(self):
        """(row index, row, name of the group above it, first cell of the last row that has one)"""
        group = last = ''
        for i, r in enumerate(self.printed):
            if r[0].startswith('['):
                group, last = r[0].strip('[]'), ''
                continue
            last = r[0] or last
            yield i, r, group, last

    def put(self, i, col, values, tol=0.0):
        """fill the numbers of one printed cell, in order, with computed values"""
        values = [float(v) for v in (values if isinstance(values, (tuple, list, np.ndarray)) else [values])]
        cell = self.printed[i][col]
        found = list(NUMBER.finditer(cell.replace(', ', ' ;')))
        text = cell.replace(', ', ' ;')
        if len(found) != len(values):
            RESULTS.append((self.number, i + 1, self.head[col], cell, ' '.join(f'{v:.6g}' for v in values), False))
            return
        out, end = '', 0
        for m, v in zip(found, values):
            tok = m.group(0).rstrip(',')
            nd = len(tok.split('.')[1]) if '.' in tok else 0
            p = float(tok.replace(',', ''))
            ok = v == v and abs(p - v) <= 0.5 * 10 ** -nd + 1e-6 + tol
            new = tok if ok else self._format(tok, v, nd)
            RESULTS.append((self.number, i + 1, self.head[col], tok, 'nan' if v != v else f'{v:.{nd + 2}f}', ok))
            out += text[end:m.start()] + new
            end = m.start() + len(tok)
        self.rows[i][col] = (out + text[end:]).replace(' ;', ', ')

    @staticmethod
    def _format(tok, v, nd):
        if v != v:
            return '-'
        s = f'{abs(v):,.{nd}f}' if ',' in tok else f'{abs(v):.{nd}f}'
        sign = '-' if v < 0 and float(s.replace(',', '')) else '+' if tok[0] in '+-' else ''
        return sign + s

    def number_at(self, i, col):
        m = NUMBER.search(self.rows[i][col])
        return float(m.group(0).replace(',', '')) if m else float('nan')

    def change(self, i, col, new, old, extra=()):
        """col = the value in cell `new` minus the value in cell `old` (row, column), both as written in the table"""
        d = self.number_at(*new) - self.number_at(*old)
        self.put(i, col, [round(d, 6), *extra])

    def check_word(self, i, col, word):
        ok = self.printed[i][col] == word
        self.rows[i][col] = word
        RESULTS.append((self.number, i + 1, self.head[col], self.printed[i][col], word, ok))

    def save(self):
        with open(os.path.join(OUT, f'table_{self.number}.csv'), 'w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh)
            w.writerow(self.head)
            w.writerows(self.rows)


NAMES = {'DescentNet': 'main', 'U-Net': 'seg_unet', 'Attention U-Net': 'seg_attn_unet', 'nnU-Net-style U-Net': 'seg_nnunet',
         'nnU-Net-style': 'seg_nnunet', 'TransUNet-style': 'seg_transunet', 'Swin-Unet-style': 'seg_swinunet',
         'Swin UNETR-style': 'seg_swinunetr', 'SegFormer-B0': 'seg_segformer', 'UCTransNet-style': 'seg_uctransnet',
         'VM-UNet-style': 'seg_vmunet', 'H-vmunet-style': 'seg_hvmunet', 'MC-SSM-style': 'seg_mcssm',
         'SegFormer-B2 + boundary': 'seg_psfhsnet', 'DANN': 'joint_dann', 'DTNet-style': 'joint_dtnet',
         'SkullEngine-style': 'joint_skullengine', 'Hard-sharing multi-task': 'joint_hardshare',
         'Swin multi-task': 'joint_swinmt', 'HRNet-style': 'lmk_hrnet_w32', 'SimCC-style': 'lmk_simcc',
         'TokenPose-style': 'lmk_tokenpose', 'ViTPose-style': 'lmk_vitpose', 'PHD-Net-style': 'lmk_phdnet',
         'Separable U-Net + prior': 'lmk_lunet_lmk', 'U-Net heatmap regression': 'lmk_unet_hm',
         'A4 + scale aug.': 'abl_A4_scale'}


def key(name):
    name = name.replace(' (test network)', '')
    if name in NAMES:
        return NAMES[name]
    m = re.match(r'([ABCD]\d+b?)\b', name)
    return 'abl_' + m.group(1) if m else None


def ms(x):
    x = pd.Series(np.asarray(x, float)).dropna()
    return x.mean(), x.std(ddof=1)


def boot(d, level=95, n=5000):
    """percentile interval of the mean, resampling images"""
    d, g = np.asarray(d, float), np.random.default_rng(0)
    m = np.concatenate([d[g.integers(0, len(d), (500, len(d)))].mean(1) for _ in range(n // 500)])
    return np.percentile(m, [(100 - level) / 2, 100 - (100 - level) / 2])


def wilson(k, n, z=1.959964):
    p = k / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / (1 + z * z / n), (c + h) / (1 + z * z / n)


def deming(x, y):
    """slope and intercept of the line with equal error in both readings"""
    sx, sy, sxy = np.var(x, ddof=1), np.var(y, ddof=1), np.cov(x, y, ddof=1)[0, 1]
    b = (sy - sx + math.sqrt((sy - sx) ** 2 + 4 * sxy ** 2)) / (2 * sxy)
    return np.mean(y) - b * np.mean(x), b


def icc(a, b):
    """ICC(A,1), two-way random effects, absolute agreement, single reading"""
    X = np.stack([a, b], 1)
    n, k = X.shape
    m = X.mean()
    msr = k * ((X.mean(1) - m) ** 2).sum() / (n - 1)
    msc = n * ((X.mean(0) - m) ** 2).sum() / (k - 1)
    mse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + m) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


# --------------------------------------------------------------------------------------------- results shared by tables
ins, held = rel('runs/eval/per_image.csv'), rel('runs/eval_iugc_test/per_image.csv')
ins['px'], held['px'] = ins.mre_mm / ins.pixel_size, held.mre_mm / held.pixel_size
twins = rel('overlap/twins_exact.csv')
inside = twins[twins.set == 'in-split test']
r_of = dict(zip(inside.dataset + inside.id.astype(str), inside.best_corr))
ins['r'] = (ins.dataset + ins.id.astype(str)).map(r_of)
ins['dup'] = ins.r >= 0.99
hd = rel('tables_out/hd95_by_model.csv').set_index('model')
cost = pd.read_csv(os.path.join(PLOT, 'cost.csv')).set_index('model')
dec = pd.read_csv(os.path.join(PLOT, 'A_decoders_per_image.csv'))
whole = dec[dec.decoder == 'soft-argmax (trained)']
found = cp.read_results(ZIPS)
RUNS = {(('paper' if p == 'paperscore' else p), n, s): cp.run_frame(v) for (p, n, s), v in found.items()}
LOGS = {(p, n, s): cp.log_info(v.get('log')) for (p, n, s), v in found.items()}
for k_, v_ in cp.stored_paper_runs(REL).items():
    RUNS.setdefault(k_, v_)
SETS = cp.common_sets(REL)
every = rel('single_run/every_run.csv')
SPLIT_KEY = {'Earlier split': 'paper', 'De-duplicated split': 'benchmark', 'Trained on the earlier split': 'paper',
             'Trained on the de-duplicated split': 'benchmark'}


def split_of(group):
    return SPLIT_KEY.get(group, 'papersmall')


def on(run, images):
    """one run on a set of images, indexed by (release, image)"""
    df = RUNS[run]
    df = df[pd.MultiIndex.from_frame(df[['release', 'image']]).isin(list(SETS[images]))]
    return df.drop_duplicates(['release', 'image']).set_index(['release', 'image'])


def angles(split, model, seed):
    """true AoP, predicted AoP and recording session of the 501 held-out images"""
    if split == 'paper' and seed == 42 and model in set(whole.model):
        w = whole[whole.model == model]
        return w.aop_true.to_numpy(float), w.aop_pred.to_numpy(float), w.id.astype(str).str.split('_').str[0].to_numpy()
    x = on((split, model, seed), 'landmarks_heldout')
    return x.aop_true.to_numpy(float), x.aop_pred.to_numpy(float), np.array([i[1].split('_')[0] for i in x.index])


def other_session(t, q, session):
    """each session corrected with the line fitted on the other one"""
    out = np.empty_like(q)
    for s in np.unique(session):
        a, b = deming(q[session != s], t[session != s])
        out[session == s] = a + b * q[session == s]
    return out


# ------------------------------------------------------------------------------------------------------- main paper
def table_III():
    T, b = Table('III'), rel('split/benchmark_split.csv')
    sub = {'PSFHS': 'PSFHS', 'JNU-IFM': 'JNU-IFM', 'MF-Video, train folder': 'MFV-train', 'MF-Video, validation folder': 'MFV-val',
           'MF-Video, test folder': 'MFV-test', 'IUGC 2025, labelled training': 'IUGC25-train-labelled',
           'IUGC 2025, validation': 'IUGC25-val', 'IUGC 2025, test': 'IUGC25-test'}
    for i, r, _, _ in T.groups():
        w = b if r[0] == 'Total' else b[b.subset == sub[r[0]]]
        for c, v in enumerate((len(w), *[(w.split == s).sum() for s in ('train', 'val', 'test')]), 1):
            T.put(i, c, v)
    return T


def table_IV():
    T = Table('IV')
    p, b = rel('split/paper_split.csv'), rel('split/benchmark_split.csv')
    labelled = (inside.has_seg == 1) | (inside.has_lmk == 1)
    n = {'In-split': (p.split == 'test').sum(), 'Clean in-split': ((inside.best_corr < 0.99) & labelled).sum(),
         'Held-out': held.id.nunique(), 'Common masks': len(SETS['masks_independent']), 'De-duplicated': (b.split == 'test').sum()}
    for i, r, _, _ in T.groups():
        T.put(i, 1, n[r[0]])
    return T


def table_V():
    T, points = Table('V'), rel('runs/eval_iugc_test/per_landmark.csv')
    cov = rel('audit_out/step4/coverage_per_image.csv')
    cov = cov[cov.ps_pixels > 0]
    for i, r, _, _ in T.groups():
        k = key(r[0])
        x, y = ins[ins.model == k], held[held.model == k]
        clean = x[~x.dup]
        if r[1] != '-':
            T.put(i, 1, ms(clean[clean.dataset == 'JNU-IFM'].dice))
            T.put(i, 2, ms(clean[clean.dataset == 'PSFHS'].dice))
            T.put(i, 3, ms(x[x.dataset == 'MF-Video'].dice))
            T.put(i, 4, (hd.hd95_px[k], hd.hd95_px_sd[k]))
        if r[5] != '-':
            T.put(i, 5, (cov[cov.model == k].ps_covered < 0.5).sum())
        if r[6] != '-':
            T.put(i, 6, ms(y.px))
            T.put(i, 7, (points[points.model == k].err_mm / 0.5 <= 4).mean())
        if r[8] != '-':
            T.put(i, 8, ms(whole[whole.model == k].aop_err.abs()))
        for c, v in ((9, 'params_M'), (10, 'gmacs'), (11, 'cpu_ms_bs1')):
            T.put(i, c, cost[v][k])
    return T


def table_VI():
    T, C = Table('VI'), rel('single_run/split_comparison.csv')
    for i, r, _, _ in T.groups():
        k = key(r[0])
        for a, metric, images in ((1, 'dice', 'masks_independent'), (4, 'landmark_error_px', 'landmarks_heldout'),
                                  (7, 'aop', 'landmarks_heldout')):
            for c, s in ((a, 'paper'), (a + 1, 'benchmark')):
                if r[c] == '-':
                    continue
                if metric == 'aop':
                    t, q, _s = angles(s, k, 42)
                    T.put(i, c, ms(np.abs(q - t)))
                else:
                    T.put(i, c, ms(on((s, k, 42), images)[metric]))
            if r[a + 2] != '-':
                c = C[(C.network == r[0]) & (C.metric == metric) & (C.test == images)].iloc[0]
                T.change(i, a + 2, (i, a + 1), (i, a), (c.lo, c.hi))
    return T


def ablation_scores(k):
    x, y = ins[(ins.model == k) & ~ins.dup].dice, held[held.model == k].px
    return ms(x), ms(y)


def table_VII():
    T = Table('VII')
    for i, r, _, _ in T.groups():
        dice, px = ablation_scores(key(r[0]) or 'main')
        T.put(i, 2, dice)
        T.put(i, 4, px)
        if r[0]:
            T.change(i, 3, (i, 2), (0, 2))
            T.change(i, 5, (i, 4), (0, 4))
    return T


# ------------------------------------------------------------------------------------------------------- supplement
def table_S1():
    T, W, share = Table('S1'), rel('overlap/within_matches.csv'), rel('overlap/duplicate_share_percent.csv', index_col=0)
    names = ['PSFHS', 'JNU-IFM', 'MFV-train', 'MFV-val', 'MFV-test', 'IUGC25-train-labelled', 'IUGC25-train-unlabelled',
             'IUGC25-val', 'IUGC25-test']
    for (i, r, _, _), a in zip(T.groups(), names):
        T.put(i, 0, [float(x.replace(',', '')) for x in NUMBER.findall(r[0].split('(')[0])] + [(W.dataset == a).sum()])
        for c, b in enumerate(names, 1):
            T.put(i, c, share.loc[a, b])
    return T


def table_S2():
    T, o = Table('S2'), rel('left_out_release/overlap.csv')
    run = {'MF-Video': 'MF-Video', 'JNU-IFM': 'JNU-IFM', 'PSFHS': 'PSFHS', "IUGC'25, labelled": 'IUGC2024', "IUGC'25, test": 'IUGC2024'}
    for i, r, _, _ in T.groups():
        d = run[r[0]]
        q = o[o.left_out == ('IUGC 2025' if d == 'IUGC2024' else d)]
        q = q[q.images.str.contains('label')] if 'labelled' in r[0] else q[q.images.str.contains('test')] if 'test' in r[0] else q
        q = q.iloc[0]
        T.put(i, 1, q.n)
        T.put(i, 2, q.training_images)
        T.put(i, 3, (q.duplicate_pct, q.near_copy_pct))
        with open(os.path.join(REL, 'runs', 'seed42', f'lodo_{d}', 'metrics.json')) as fh:
            j = json.load(fh)
        if 'test_dice_std' not in j:                 # the first runs wrote the spread only to their logs
            with open(os.path.join(REL, 'runs', 'logs', f'lodo_{d}_seed42.log'), encoding='utf-8') as fh:
                m = re.findall(r'FINAL Dice=\S*?\u00b1(\S+)\s+MRE=\S*?\u00b1([\d.]+|nan)mm', fh.read())[-1]
            j['test_dice_std'], j['test_mre_std'] = float(m[0]), float(m[1])
        if r[4] != '-':
            T.put(i, 4, (j['test_dice_mean'], j['test_dice_std']))
        if r[5] != '-':
            x = held[held.model == 'abl_D2'].px
            T.put(i, 5, ms(x) if 'test' in r[0] else (j['test_mre_mean'] / 0.5, j['test_mre_std'] / 0.5))
    return T


def table_S3():
    T, t = Table('S3'), pd.read_csv(os.path.join(EXTRA, 'twin_threshold.csv'))
    for i, r, _, _ in T.groups():
        w = t[np.isclose(t.threshold, float(r[0]))].iloc[0]
        T.put(i, 1, 100 * w.share_with_twin)
        T.put(i, 2, w.median_gain)
        T.put(i, 3, (w.min_gain, w.max_gain))
        T.put(i, 4, (w.models_with_positive_gain, w.n_models))
    return T


def table_S4():
    T, p = Table('S4'), rel('audit_out/leak_check/known_pairs.csv')
    order = ['different patients', 'adjacent', 'jpeg', 'resized_half', 'resized_512', 'brighter', 'gamma', 'marks', '_2pct', '_5pct',
             'mix']
    for (i, r, _, _), name in zip(T.groups(), order):
        w = p[p.kind.str.contains(name)].iloc[0]
        w = next(p[p.kind == w.kind].itertuples(index=False))
        T.put(i, 1, w[1])
        for c in range(4):
            T.put(i, 2 + c, 100 * w[2 + c])
        T.put(i, 6, w.min)
        T.put(i, 7, w.median)
    return T


def table_S5():
    T, s = Table('S5'), rel('altered_copies/summary.csv')
    for (i, r, _, _), w in zip(T.groups(), s.itertuples(index=False)):
        for c, v in enumerate((w.n, w.duplicate_as_is, w.duplicate_any, w.near_copy_as_is, w.near_copy_any, w.highest_any), 1):
            T.put(i, c, v)
    return T


def table_S6():
    T = Table('S6')
    s, e = rel('second_measure/summary.csv').set_index('measure'), rel('second_measure/effect.csv').set_index('measure')
    a, times = rel('second_measure/insplit_test.csv'), rel('review_checks/times.csv')
    for (i, r, _, _), m in zip(T.groups(), ('corr', 'phash', 'embed')):
        dup = a['corr'] >= 0.99 if m == 'corr' else a[m] >= s.twin_threshold[m] - (6e-5 if m == 'phash' else 1e-6)   # 0.96875 is stored as 0.9688
        T.put(i, 2, (dup.sum(), 100 * dup.mean()))
        T.put(i, 3, (dup & (a['corr'] >= 0.95)).sum())
        T.put(i, 4, times.jnu_pairs[0] if m == 'corr' else s.time_twin_matches[m])
        T.put(i, 5, 100 * s.time_twin_same[m])
        T.put(i, 6, (s.dedup_test_twin[m], len(rel('split/test_closest_train.csv'))))
        T.put(i, 7, (e['median'][m], e.low[m], e.high[m]))
        T.put(i, 8, (e.higher_on_twins[m], e.models[m]))
    return T


def table_S7():
    T, t = Table('S7'), rel('review_checks/times.csv')
    for (i, r, _, _), w in zip(T.groups(), t.itertuples(index=False)):
        T.put(i, 1, w.jnu_pairs)
        T.put(i, 2, 100 * w.jnu_same_time)
        T.put(i, 3, w.jnu_other_within_94s)
        T.put(i, 4, w.jnu_over_1h)
    return T


def table_S8():
    T, g = Table('S8'), rel('review_checks/groups.csv')
    for i, r, _, _ in T.groups():
        w = g[np.isclose(g.r, float(r[0]))].iloc[0]
        for c, v in enumerate((w.groups, w.largest, w.cross_release_groups, w.images_in_cross_release_groups), 1):
            T.put(i, c, v)
    return T


def table_S10():
    T = Table('S10')
    for i, r, _, _ in T.groups():
        if key(r[0]) in cost.index and r[3] != '-':
            T.put(i, 3, cost.params_M[key(r[0])])
    return T


def table_S11():
    T = Table('S11')
    for i, r, _, _ in T.groups():
        c = cost.loc[key(r[0])]
        T.put(i, 1, c.params_M)
        T.put(i, 2, c.gmacs)
        T.put(i, 3, c.cpu_ms_bs1)
    return T


def table_S12():
    T, q = Table('S12'), twins[twins.set != 'in-split test']
    loaded = held.id.astype(str).isin(set(q[q.self_in_training == 1].id.astype(str)))
    for i, r, _, _ in T.groups():
        for name, a in ((0, 2), (6, 7)):
            x = held.model == key(r[name])
            T.put(i, a, ms(held[x & ~loaded].px))
            T.put(i, a + 1, ms(held[x & loaded].px))
            T.change(i, a + 2, (i, a + 1), (i, a))
    return T


def run_row(split, network, seed):
    name = {'paper': 'earlier', 'papersmall': 'earlier, cut', 'benchmark': 'de-duplicated'}[split]
    return every[(every.network == network) & (every.seed == seed) & (every.split == name)].iloc[0]


def table_S13():
    T = Table('S13')
    for i, r, g, last in T.groups():
        s, e = split_of(g), int(r[1])
        w = run_row(s, last, e)
        if r[2] != '-':
            T.put(i, 2, w.epochs)
            T.put(i, 3, w.best_val)
        T.put(i, 4, w.dice_own)
        T.put(i, 5, on((s, key(last), e), 'masks_independent').dice.mean())
    return T


def table_S13b():
    T = Table('S13b')
    for i, r, g, last in T.groups():
        s, e = split_of(g), int(r[1])
        w, k = run_row(s, last, e), (s, key(last), e)
        if r[2] != '-':
            T.put(i, 2, w.epochs)                    # PHD-Net-style and HRNet-style log 0.5 per pixel
            T.put(i, 3, w.best_val / (0.5 if k[1].startswith('lmk_') else 1))
        if r[4] != '-':
            T.put(i, 4, w.px_own)
        T.put(i, 5, on(k, 'landmarks_heldout').landmark_error_px.mean())
        T.put(i, 6, on(k, 'landmarks_never_seen').landmark_error_px.mean())
        if r[7] != '-':
            T.put(i, 7, w.aop_heldout)
    return T


def table_S14():
    T = Table('S14')
    models = [key(r[0]) for _, r, _, _ in T.groups()]
    masks = [m for m in models if ins[ins.model == m].dice.notna().any()]
    new, old = hd.hd95_px[masks].rank(method='min'), hd.hd95_px_old[masks].rank(method='min')
    for i, r, _, _ in T.groups():
        k = key(r[0])
        x = ins[ins.model == k]
        if r[2] != '-':
            T.put(i, 2, ms(x.dice))
            T.put(i, 3, ms(x[~x.dup].dice))
            T.put(i, 4, ms(x.hd95_px))
            T.put(i, 5, old[k])
            T.put(i, 6, (hd.hd95_px[k], hd.hd95_px_sd[k]))
            T.put(i, 7, new[k])
        if r[8] != '-':
            T.put(i, 8, ms(x[x.dataset == 'IUGC2024'].px))
            T.put(i, 9, ms(held[held.model == k].px))
    return T


def table_S15():
    T = Table('S15')
    e, a = pd.read_csv(os.path.join(EXTRA, 'equivalence.csv')).set_index('model'), pd.read_csv(os.path.join(PLOT, 'ablations.csv')).set_index('model')
    for i, r, _, _ in T.groups():
        k = key(r[0]) or 'main'
        dice, px = ablation_scores(k)
        T.put(i, 2, dice)
        T.put(i, 4, (hd.hd95_px[k], hd.hd95_px_sd[k]))
        T.put(i, 5, px)
        T.put(i, 8, cost.params_M[k] if k in cost.index else cost.params_M['main'])
        if r[0]:
            T.change(i, 3, (i, 2), (0, 2))
            T.change(i, 6, (i, 5), (0, 5), (e.ci95_low[k], e.ci95_high[k]))
            p = a.p_holm[k]
            if r[7].startswith('<'):
                T.check_word(i, 7, r[7] if p < float(NUMBER.search(r[7]).group(0)) else f'{p:.3g}')
            else:
                T.put(i, 7, p)
    return T


def table_S16():
    T, e, main = Table('S16'), pd.read_csv(os.path.join(EXTRA, 'equivalence.csv')).set_index('model'), table_VII()
    delta = {r[0]: main.number_at(i, 5) for i, r, _, _ in main.groups()}
    for i, r, _, _ in T.groups():
        k = key(r[0])
        T.put(i, 1, delta[r[0]])
        T.put(i, 2, (e.ci90_low[k], e.ci90_high[k]))
        T.put(i, 3, e.mdd80_px[k])
        T.check_word(i, 4, 'yes' if e.ci90_low[k] > -0.5 and e.ci90_high[k] < 0.5 else 'no')
    return T


def table_S17():
    T, d = Table('S17'), rel('single_run/dice_gap.csv')
    for (i, r, _, _), w in zip(T.groups(), d.itertuples(index=False)):
        T.put(i, 1, w.n)
        T.put(i, 2, w.recordings)
        T.put(i, 3, (w.gap, w.lo, w.hi) if '(' in r[3] else w.gap)
    return T


def table_S18():
    T, p = Table('S18'), rel('audit_out/step5/probes_per_image.csv')
    p['dup'] = (p.dataset + p.id.astype(str)).map(r_of) >= 0.99
    order = ['reference', 'no_label', 'cdfr_gate_off', 'dras_off', 'dras_gates_off', 'dras_affine_off', 'dras_content_off',
             'spacing_05_all', 'enc_mamba_off_12', 'enc_mamba_off_34', 'dec_mamba_off', 'dpaf_attention_off']
    for (i, r, _, _), o in zip(T.groups(), order):
        z = p[p.probe == o]
        out, m = z[z.set == 'held-out'], z[z.dice.notna()]
        for c, x in ((1, out.aop_error_deg.abs()), (3, out.mre_px), (5, m.dice), (7, m[~m.dup].dice), (9, m.hd95_outline_px)):
            T.put(i, c, ms(x))
            if o != 'reference':
                T.change(i, c + 1, (i, c), (0, c))
    return T


def table_S19():
    T, b = Table('S19'), pd.read_csv(os.path.join(PLOT, 'B_robustness_per_image.csv'))
    order = [('noise', .06, 0), ('noise', .12, 0), ('speckle', .2, 0), ('speckle', .4, 0), ('blur', 1.5, 0), ('blur', 3, 0),
             ('lowres', 2, 0), ('lowres', 4, 0), ('contrast', .6, 0), ('contrast', .3, 0), ('zoom', .8, 0), ('zoom', 1.25, 0),
             ('zoom', .8, 1), ('zoom', 1.25, 1)]
    for (i, r, _, _), (what, level, spacing) in zip(T.groups(), order):
        for j, m in enumerate(('main', 'abl_A4', 'joint_dtnet', 'lmk_phdnet')):
            if not NUMBER.search(r[2 + 2 * j]):
                continue
            z = b[(b.model == m) & (b.condition == what) & np.isclose(b.level, level) & (b.note.notna() == bool(spacing))].set_index('id')
            w = b[(b.model == m) & (b.condition == 'clean')].set_index('id').reindex(z.index)
            T.put(i, 2 + 2 * j, ms(z.aop_abs_err - w.aop_abs_err))
            T.put(i, 3 + 2 * j, ms(z.mre_px - w.mre_px))
    return T


def zoom_table(number, blocks):
    T, z = Table(number), rel('single_run/zoom_every_run.csv')
    for i, r, _, last in T.groups():
        for metric, first in blocks:
            for c, s in enumerate((0.6, 0.7, 0.8, 1.25, 1.35, 1.5), first):
                if r[c] == '-':
                    continue
                if last == 'Held-out images':
                    T.put(i, c, z[(z.metric == metric) & np.isclose(z.zoom, s)]['size'].iloc[0])
                    continue
                w = z[(z.metric == metric) & (z.network == last) & (z.seed == int(r[1])) & np.isclose(z.zoom, s)]
                T.put(i, c, w['mean'].iloc[0])
    return T


def table_S20():
    return zoom_table('S20', (('aop_error', 2), ('landmark_error_px', 9)))


def table_S21():
    return zoom_table('S21', (('dice', 2),))


def table_S22():
    T, c = Table('S22'), rel('patients_and_cutoff/causes.csv')
    c['model'] = c.network.map(key)
    for j, m in enumerate(('main', 'abl_A4', 'joint_dtnet', 'lmk_phdnet'), 1):
        w, g = whole[whole.model == m], c[c.model == m]
        a, wide = w.aop_err.abs(), w.aop_true >= 120
        values = [a.mean(), a.median(), (a.quantile(.25), a.quantile(.75)), a.quantile(.95), a.max(), a[wide].median(),
                  a[~wide].median(), (a > 20).sum(), (g.error_with_true_head_point.abs() <= 20).sum(),
                  (g.error_with_true_symphysis.abs() <= 20).sum(), g.ends_swapped.sum()]
        for (i, r, _, _), v in zip(T.groups(), values):
            T.put(i, j, v)
    return T


def table_S23():
    T = Table('S23')
    name = {'whole map': 'soft-argmax (trained)', 'peak': 'argmax', 'local 8 px': 'local soft-argmax 8 px',
            'local 16 px': 'local soft-argmax 16 px', 'local 24 px': 'local soft-argmax 24 px'}
    for i, r, _, last in T.groups():
        w = dec[(dec.model == key(last)) & (dec.decoder == name[r[1]])]
        T.put(i, 2, ms(w.aop_err.abs()))
        T.put(i, 3, (w.aop_err.abs() > 20).sum())
        T.put(i, 4, ms(w.aop_err))
        for c, p in enumerate(('PS1', 'PS2', 'FH2'), 5):
            T.put(i, c, ms(w[f'err_{p}_px']))
    return T


def table_S24():
    T, o = Table('S24'), rel('outline_reading/per_image.csv')
    readings, first = ('heatmap', 'snap', 'far-side', 'near', 'ellipse-far-side'), 0
    for i, r, _, last in T.groups():
        first = i if r[0] else first
        v, w = readings[i - first], o[o.model == key(last)]
        h, val = w[w.set == 'held-out'], w[w.set == 'validation']
        e = h[v + '_aop_err']
        a, wide = e.abs(), h.aop_true >= 120
        T.put(i, 2, val[v + '_aop_err'].abs().mean())
        T.put(i, 3, ms(a))
        if v != 'heatmap':
            T.change(i, 4, (i, 3), (first, 3), boot(a - h.heatmap_aop_err.abs()))
        T.put(i, 5, a.max())
        T.put(i, 6, (a > 20).sum())
        T.put(i, 7, e[h.aop_true >= h.aop_true.quantile(2 / 3)].mean())
        T.put(i, 8, ((h.aop_true + e)[wide] >= 120).mean())
    return T


def table_S25():
    T = Table('S25')
    for i, r, g, _ in T.groups():
        if key(r[0]) is None:                            # the two clinicians, from the literature
            continue
        t, q, _s = angles(split_of(g), key(r[0]), 42)
        d, wide = q - t, t >= 120
        s, k1, k0, n1, n0 = d.std(ddof=1), (q[wide] >= 120).sum(), (q[~wide] < 120).sum(), wide.sum(), (~wide).sum()
        a, b = deming(t, q)
        rng = np.random.default_rng(0)
        slopes = [deming(t[j], q[j])[1] for j in rng.integers(0, len(t), (5000, len(t)))]
        for c, v in enumerate(((d.mean(), s), (d.mean() - 1.96 * s, d.mean() + 1.96 * s), np.polyfit((q + t) / 2, d, 1)[0], icc(q, t),
                               100 * (np.abs(d) <= 5).mean(), 100 * (np.abs(d) <= 10).mean(), (np.abs(d) > 20).sum(),
                               (k1 / n1, *wilson(k1, n1)), (k0 / n0, *wilson(k0, n0)), (b, *np.percentile(slopes, [2.5, 97.5])), a), 1):
            T.put(i, c, v)
    return T


def table_S26():
    T = Table('S26')
    for i, r, _, _ in T.groups():
        t, q, session = angles('paper', key(r[0]), 42)
        o = other_session(t, q, session)
        before, after, top, wide = np.abs(q - t), np.abs(o - t), t >= np.quantile(t, 2 / 3), t >= 120
        T.put(i, 1, ms(before))
        T.put(i, 2, ms(after))
        T.change(i, 3, (i, 2), (i, 1), boot(after - before))
        T.put(i, 4, (q - t)[top].mean())
        T.put(i, 5, (o - t)[top].mean())
        for c, y in ((6, q), (7, o)):
            k = (y[wide] >= 120).sum()
            T.put(i, c, (k / wide.sum(), *wilson(k, wide.sum())))
        for c, y in ((8, q), (9, o)):
            k = (y[~wide] < 120).sum()
            T.put(i, c, (k / (~wide).sum(), *wilson(k, (~wide).sum())))
    return T


def table_S27():
    T, maps, D = Table('S27'), pd.read_csv(os.path.join(PLOT, 'A_heatmap_stats.csv')), table_S23()
    local, last = {}, ''
    for i, r in enumerate(D.rows):                       # the change with the local decoder, as Table S23 prints it
        last = r[0] or last
        local[last, r[1]] = D.number_at(i, 2)
    for i, r, g, last in T.groups():
        s, k, e = split_of(g), key(last), int(r[1])
        t, q, session = angles(s, k, e)
        o, d = other_session(t, q, session), q - t
        top, wide = t >= np.quantile(t, 2 / 3), t >= 120
        if s == 'paper' and e == 42 and k in set(whole.model):
            m = maps[(maps.model == k) & (maps.landmark == 'FH2')].set_index('id').spread_px
            spread = m.reindex(whole[whole.model == k].id).to_numpy()
            change = local[last, 'local 24 px'] - local[last, 'whole map']
        else:
            x = on((s, k, e), 'landmarks_heldout')
            spread = x.FH2_spread_px.to_numpy(float)
            change = (x.aop_pred_local24 - x.aop_true).abs().mean() - np.abs(d).mean()
        flagged = (np.abs(d)[np.argsort(-spread)[:25]] > 20).sum()
        for c, v in enumerate((np.abs(d).mean(), -d[top].mean(), (q[wide] >= 120).mean(), (q[~wide] < 120).mean(),
                               (o[wide] >= 120).mean(), (o[~wide] < 120).mean(), (np.abs(d) > 20).sum(), flagged, change), 2):
            T.put(i, c, v)
    return T


def table_S28():
    T, own, VI = Table('S28'), rel('single_run/own_test.csv'), table_VI()
    common = {r[0]: i for i, r, _, _ in VI.groups()}
    for i, r, _, _ in T.groups():
        for a, metric, c in ((0, 'dice', 1), (6, 'landmark_error_px', 4)):
            if not r[a]:
                continue
            k, w = key(r[a]), own[(own.network == r[a]) & (own.metric == metric)].iloc[0]
            if r[a + 1] != '-':
                x = ins[ins.model == k]
                T.put(i, a + 1, ms(x.dice if metric == 'dice' else x[x.dataset == 'IUGC2024'].px))
                T.put(i, a + 2, round(T.number_at(i, a + 1) - VI.number_at(common[r[a]], c), 6))
            T.put(i, a + 3, ms(on(('benchmark', k, 42), 'benchmark_test')[metric]))
            T.put(i, a + 4, round(T.number_at(i, a + 3) - VI.number_at(common[r[a]], c + 1), 6))
            T.put(i, a + 5, w.strict)
    return T


def table_S29():
    T, x = Table('S29'), rel('review_checks/release_removed.csv')
    columns = [c for _, c in x.groupby(['release', 'measure', 'images'], sort=False)]
    for i, r, _, _ in T.groups():
        for c, w in zip((2, 3, 4, 5), columns):
            if r[c] != '-':
                w = w[w.model == key(r[0])].iloc[0]
                T.put(i, c, (w['mean'], w.sd))
        if r[6] != '-':
            T.put(i, 6, ms(held[held.model == key(r[0])].px))
    return T


# ------------------------------------------------------------------------------------------------------------ all of them
def main():
    global EXTRA
    import subprocess
    EXTRA = os.path.join(OUT, 'extra_analyses')
    subprocess.run([sys.executable, '-I', '-W', 'ignore', os.path.join(HERE, 'analysis', 'extra_analyses.py'), PLOT, EXTRA],
                   check=True, stdout=subprocess.DEVNULL)
    order = ['III', 'IV', 'V', 'VI', 'VII'] + [f'S{i}' for i in range(1, 30) if i != 9] + ['S13b']
    lines = ['# The tables of the paper, computed again', '', f'Results read from `{ROOT}`.', '',
             '| Table | Numbers | Round to the printed value | Differ |', '|---|---:|---:|---:|']
    failed = []
    for n in order:
        before = len(RESULTS)
        try:
            globals()[f'table_{n}']().save()
        except Exception as e:                          # a missing input leaves out one table, not all of them
            failed.append(f'{n}: {type(e).__name__}: {e}')
            print(f'Table {n}: NOT BUILT ({type(e).__name__}: {e})')
            del RESULTS[before:]
            continue
        mine = [x for x in RESULTS[before:] if x[0] == n]
        RESULTS[before:] = mine                         # a table built inside another one is counted once
        good = sum(x[5] for x in mine)
        lines.append(f'| {n} | {len(mine)} | {good} | {len(mine) - good} |')
        print(f'Table {n:4s} {len(mine):5d} numbers, {good} as printed, {len(mine) - good} differ')
    total, good = len(RESULTS), sum(x[5] for x in RESULTS)
    lines += [f'| all | {total} | {good} | {total - good} |', '']
    lines += ['Not built:', ''] + [f'- {x}' for x in failed] if failed else []
    with open(os.path.join(OUT, 'COMPARISON.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines) + '\n')
    with open(os.path.join(OUT, 'differences.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['table', 'row', 'column', 'printed', 'computed'])
        w.writerows(x[:5] for x in RESULTS if not x[5])
    print(f'\n{good} of {total} numbers round to the printed value; {OUT}/COMPARISON.md, differences.csv')
    return total - good + len(failed)


if __name__ == '__main__':
    main()
