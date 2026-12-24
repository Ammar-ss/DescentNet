"""altered_copies_common.py - are the 156 mask images that compare the two splits free of altered copies?

    python3 -I altered_copies_common.py BUILD RETRAINING_ZIPS OUT.csv

Reads the search of audit/altered_copies.py (crops, shifts and mirroring undone) for the 156 images and gives the Dice
gap between the splits, the mean of six networks (seed 42), without the images that reach a correlation of 0.90.
"""
import importlib.util, os, sys
import numpy as np, pandas as pd

BUILD, ZIPS, OUT = sys.argv[1:4]
spec = importlib.util.spec_from_file_location('cp', BUILD + '/scripts/compare_protocols.py'); cp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cp)
REL = BUILD + '/release'; MASK = ['main', 'abl_A4', 'seg_unet', 'seg_nnunet', 'seg_transunet', 'seg_vmunet']
F = {(('paper' if p == 'paperscore' else p), n, s): cp.run_frame(v) for (p, n, s), v in cp.read_results(ZIPS).items()}
for k, v in cp.stored_paper_runs(REL).items(): F.setdefault(k, v)
I = cp.common_sets(REL)['masks_independent']; key = ['release', 'image']


def dice(k):
    x = F[k]; return x[pd.MultiIndex.from_frame(x[key]).isin(list(I))].drop_duplicates(key).set_index(key).dice


D = pd.DataFrame({n: dice(('benchmark', n, 42)) - dice(('paper', n, 42)) for n in MASK}).dropna()
d = pd.read_csv(REL + '/altered_copies/deduplicated_split_test.csv'); d['image'] = d.image.map(cp.stem)
d['release'] = d.subset.map(lambda s: 'MF-Video' if s.startswith('MFV') else 'IUGC 2025' if s.startswith('IUGC') else s)
r = d.drop_duplicates(key).set_index(key).r_highest.reindex(D.index); rows = []
for lab, m in (('all common mask images', r > -2), ('below 0.95 with changes undone', r < .95), ('below 0.90 with changes undone', r < .90)):
    rows.append([lab, int(m.sum()), D[m].mean(axis=1).mean(), r[m].max()])
pd.DataFrame(rows, columns=['images', 'n', 'mean_dice_gap', 'highest_r']).round(5).to_csv(OUT, index=False); print(open(OUT).read())
